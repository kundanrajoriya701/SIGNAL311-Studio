import json
from pathlib import Path
from typing import Any, Callable

import config

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]

try:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload

    YOUTUBE_LIBS_AVAILABLE = True
except ImportError:
    YOUTUBE_LIBS_AVAILABLE = False


def find_client_secret_file() -> Path | None:
    if config.YOUTUBE_CLIENT_SECRET_FILE.exists():
        return config.YOUTUBE_CLIENT_SECRET_FILE
    for p in config.DATABASE_DIR.glob("client_secret*.json"):
        return p
    return None


def save_client_secret_bytes(raw_bytes: bytes) -> tuple[bool, str]:
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(data, dict) or not ({"installed", "web"} & set(data.keys())):
            return False, "Invalid OAuth JSON. Download a 'Desktop app' OAuth client JSON from Google Cloud."
        config.init_workspace()
        config.YOUTUBE_CLIENT_SECRET_FILE.write_bytes(raw_bytes)
        return True, f"Saved OAuth credentials to {config.YOUTUBE_CLIENT_SECRET_FILE.name}"
    except Exception as exc:
        return False, f"Could not parse JSON file: {exc}"


def get_credentials(allow_refresh: bool = True) -> tuple[Any, str]:
    if not YOUTUBE_LIBS_AVAILABLE:
        return None, "Google API libraries not installed."
    if not config.YOUTUBE_TOKEN_FILE.exists():
        return None, "Not connected yet."

    try:
        creds = Credentials.from_authorized_user_file(str(config.YOUTUBE_TOKEN_FILE), SCOPES)
        if creds and creds.expired and creds.refresh_token and allow_refresh:
            creds.refresh(Request())
            config.YOUTUBE_TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
        if creds and creds.valid:
            return creds, "Connected"
        return None, "Session expired. Please reconnect."
    except Exception as exc:
        return None, f"Auth error: {exc}"


def get_channel_info(creds: Any = None) -> dict[str, str] | None:
    if not YOUTUBE_LIBS_AVAILABLE:
        return None
    if creds is None:
        creds, _ = get_credentials(allow_refresh=True)
    if creds is None:
        return None
    try:
        youtube = build("youtube", "v3", credentials=creds)
        resp = youtube.channels().list(part="snippet", mine=True).execute()
        items = resp.get("items", [])
        if not items:
            return None
        ch = items[0]
        return {
            "channel_id": ch.get("id", ""),
            "title": ch.get("snippet", {}).get("title", "YouTube Channel"),
        }
    except Exception:
        return None


def connect_channel() -> tuple[bool, str, dict[str, str] | None]:
    if not YOUTUBE_LIBS_AVAILABLE:
        return False, "Install google-api-python-client google-auth-oauthlib google-auth-httplib2 first.", None

    secret_path = find_client_secret_file()
    if not secret_path:
        return False, "Upload client_secret.json first.", None

    try:
        flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), SCOPES)
        creds = flow.run_local_server(host="127.0.0.1", port=0, timeout_seconds=180, prompt="consent")
        config.YOUTUBE_TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
        ch = get_channel_info(creds=creds)
        ch_name = ch["title"] if ch else "YouTube Account"
        return True, f"Connected to {ch_name}!", ch
    except Exception as exc:
        return False, f"OAuth login failed: {exc}", None


def disconnect_channel() -> None:
    config.YOUTUBE_TOKEN_FILE.unlink(missing_ok=True)


def upload_video(
    video_path: str | Path,
    title: str,
    description: str,
    tags: list[str] | None = None,
    category_id: str = "24",
    privacy_status: str = "unlisted",
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    if not YOUTUBE_LIBS_AVAILABLE:
        return {"success": False, "status": "Failed", "error": "Google API libraries not installed."}

    video_path = Path(video_path)
    if not video_path.exists():
        return {"success": False, "status": "Failed", "error": f"Video file not found: {video_path.name}"}

    creds, msg = get_credentials(allow_refresh=True)
    if creds is None:
        return {"success": False, "status": "Not Connected", "error": msg}

    clean_tags = [t.strip() for t in (tags or []) if t and t.strip()][:25]
    body = {
        "snippet": {
            "title": (title or "SIGNAL311 Short")[:100],
            "description": (description or "")[:5000],
            "tags": clean_tags,
            "categoryId": str(category_id or "24"),
        },
        "status": {
            "privacyStatus": privacy_status if privacy_status in {"unlisted", "private", "public"} else "unlisted",
            "selfDeclaredMadeForKids": False,
        },
    }

    try:
        youtube = build("youtube", "v3", credentials=creds)
        media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
        request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

        response = None
        while response is None:
            status, response = request.next_chunk()
            if status and progress_callback:
                pct = float(status.progress())
                progress_callback(pct, f"Uploading {int(pct * 100)}%...")

        video_id = response.get("id", "")
        return {
            "success": True,
            "status": "Uploaded to YouTube",
            "video_id": video_id,
            "youtube_url": f"https://youtube.com/shorts/{video_id}",
            "studio_url": f"https://studio.youtube.com/video/{video_id}/edit",
            "privacy_status": body["status"]["privacyStatus"],
            "error": "",
            "quota_exceeded": False,
        }
    except HttpError as exc:
        err_text = str(exc)
        quota_hit = "quotaExceeded" in err_text or "uploadLimitExceeded" in err_text
        return {
            "success": False,
            "status": "Quota Reached" if quota_hit else "Upload Failed",
            "error": "YouTube daily API upload quota reached. Try again tomorrow." if quota_hit else err_text[:300],
            "quota_exceeded": quota_hit,
        }
    except Exception as exc:
        return {
            "success": False,
            "status": "Upload Failed",
            "error": str(exc)[:300],
            "quota_exceeded": False,
        }