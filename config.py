import json
import re
from pathlib import Path
from typing import Any

APP_NAME = "SIGNAL311 STUDIO"
BRAND_TAGLINE = "SIGNAL311 — VIRAL • ENTERTAINMENT • TRENDING"
APP_VERSION = "v4.2 • Thumbnails + Batch Queue + Watermark + Gemini Hybrid"

BASE_DIR = Path(__file__).resolve().parent

FOLDERS = [
    "uploads",
    "clips",
    "subtitles",
    "thumbnails",
    "exports",
    "database",
    "approved",
    "rejected",
    "logs",
    "assets",
]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

DATABASE_DIR = BASE_DIR / "database"
SEO_DIR = DATABASE_DIR / "seo"
SETTINGS_FILE = DATABASE_DIR / "settings.json"
JOBS_FILE = DATABASE_DIR / "jobs.json"

YOUTUBE_CLIENT_SECRET_FILE = DATABASE_DIR / "client_secret.json"
YOUTUBE_TOKEN_FILE = DATABASE_DIR / "youtube_token.json"
YOUTUBE_UPLOADS_LEDGER_FILE = DATABASE_DIR / "youtube_uploads.json"

YOUTUBE_PRIVACY_OPTIONS = ["unlisted", "private", "public"]

YOUTUBE_CATEGORIES: dict[str, str] = {
    "24": "Entertainment (Default)",
    "23": "Comedy",
    "22": "People & Blogs",
    "20": "Gaming",
    "27": "Education",
    "28": "Science & Technology",
    "17": "Sports",
    "10": "Music",
    "26": "Howto & Style",
}

LANGUAGE_MODES: dict[str, str] = {
    "auto": "Auto (Hindi & English)",
    "hi": "Hindi (हिन्दी)",
    "en": "English",
}

WHISPER_MODELS: list[str] = ["tiny", "base", "small", "medium", "large-v3-turbo"]

GEMINI_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]

# Permanent application defaults
DEFAULT_SETTINGS: dict[str, Any] = {
    "subtitle_style": "Viral Yellow Pop",
    "subtitle_size": "Medium",
    "language_mode": "auto",
    "max_clips": 0,  # 0 = As many quality clips as possible
    "min_clip_duration": 30.0,
    "max_clip_duration": 50.0,
    "video_width": 1080,
    "video_height": 1920,
    "youtube_privacy": "unlisted",
    "youtube_category": "24",
    "auto_subtitles": True,
    "auto_seo": True,
    "auto_upload": True,
    "whisper_model": "large-v3-turbo",
    "ffmpeg_preset": "ultrafast",
    "use_gemini_api": True,
    "gemini_api_key": "",
    "gemini_model": "gemini-3.5-flash-lite",
    "gemini_proofread_subtitles": True,
    "watermark_enabled": True,
    "watermark_text": "signal311",
}

# Font sizes calibrated for PlayRes 1080x1920
SUBTITLE_SIZES: dict[str, int] = {
    "Small": 56,
    "Medium": 72,
    "Large": 88,
}

# ASS colors use &HAABBGGRR format (Alpha-Blue-Green-Red)
SUBTITLE_STYLES: dict[str, dict[str, Any]] = {
    "Viral Yellow Pop": {
        "font_name": "Arial",
        "bold": -1,
        "primary_color": "&H00FFFFFF",
        "highlight_color": "&H0000FFFF",
        "outline_color": "&H00000000",
        "back_color": "&H80000000",
        "border_style": 1,
        "outline": 5,
        "shadow": 2,
        "margin_v": 350,
        "uppercase": True,
        "word_pop": True,
        "max_words_per_line": 3,
    },
    "Clean White Bold": {
        "font_name": "Arial",
        "bold": -1,
        "primary_color": "&H00FFFFFF",
        "highlight_color": "&H00FFFFFF",
        "outline_color": "&H00000000",
        "back_color": "&H80000000",
        "border_style": 1,
        "outline": 4,
        "shadow": 2,
        "margin_v": 340,
        "uppercase": False,
        "word_pop": False,
        "max_words_per_line": 4,
    },
    "Electric Cyan Glow": {
        "font_name": "Arial",
        "bold": -1,
        "primary_color": "&H00FFFFFF",
        "highlight_color": "&H00FFCF36",
        "outline_color": "&H00261408",
        "back_color": "&H80000000",
        "border_style": 1,
        "outline": 5,
        "shadow": 2,
        "margin_v": 350,
        "uppercase": True,
        "word_pop": True,
        "max_words_per_line": 3,
    },
    "Classic Subtitle": {
        "font_name": "Arial",
        "bold": 0,
        "primary_color": "&H00FFFFFF",
        "highlight_color": "&H00FFFFFF",
        "outline_color": "&H00000000",
        "back_color": "&H99000000",
        "border_style": 3,
        "outline": 8,
        "shadow": 0,
        "margin_v": 260,
        "uppercase": False,
        "word_pop": False,
        "max_words_per_line": 5,
    },
    "Minimal Modern": {
        "font_name": "Segoe UI",
        "bold": -1,
        "primary_color": "&H00F8FAFC",
        "highlight_color": "&H00F8FAFC",
        "outline_color": "&H00141414",
        "back_color": "&H66000000",
        "border_style": 1,
        "outline": 3,
        "shadow": 1,
        "margin_v": 330,
        "uppercase": False,
        "word_pop": False,
        "max_words_per_line": 4,
    },
    "Cinematic Caption": {
        "font_name": "Georgia",
        "bold": 0,
        "primary_color": "&H00E8F1F8",
        "highlight_color": "&H00B5E5FF",
        "outline_color": "&H00000000",
        "back_color": "&H77000000",
        "border_style": 1,
        "outline": 2,
        "shadow": 3,
        "margin_v": 280,
        "uppercase": False,
        "word_pop": False,
        "max_words_per_line": 5,
    },
}


def init_workspace() -> None:
    """Ensure all required SIGNAL311 STUDIO directories exist."""
    for folder in FOLDERS:
        (BASE_DIR / folder).mkdir(parents=True, exist_ok=True)
    SEO_DIR.mkdir(parents=True, exist_ok=True)


def sanitize_filename(name: str, max_len: int = 48) -> str:
    """Produce a Windows- and FFmpeg-safe stem containing only [A-Za-z0-9_-]."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    return (cleaned or "clip")[:max_len]


def load_settings() -> dict[str, Any]:
    init_workspace()
    merged = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                merged.update(saved)
        except Exception:
            pass
    if merged.get("youtube_privacy") not in YOUTUBE_PRIVACY_OPTIONS:
        merged["youtube_privacy"] = "unlisted"
    if merged.get("language_mode") not in LANGUAGE_MODES:
        merged["language_mode"] = "auto"
    if merged.get("gemini_model") not in GEMINI_MODELS:
        merged["gemini_model"] = GEMINI_MODELS[0]
    return merged


def save_settings(new_settings: dict[str, Any]) -> None:
    init_workspace()
    merged = dict(DEFAULT_SETTINGS)
    merged.update(new_settings)
    if merged.get("youtube_privacy") not in YOUTUBE_PRIVACY_OPTIONS:
        merged["youtube_privacy"] = "unlisted"
    if merged.get("language_mode") not in LANGUAGE_MODES:
        merged["language_mode"] = "auto"
    SETTINGS_FILE.write_text(json.dumps(merged, indent=2), encoding="utf-8")


def load_jobs() -> list[dict[str, Any]]:
    init_workspace()
    if not JOBS_FILE.exists():
        return []
    try:
        data = json.loads(JOBS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_job(job_record: dict[str, Any]) -> None:
    """Insert or update a job record in database/jobs.json (newest first)."""
    init_workspace()
    jobs = load_jobs()
    jobs = [j for j in jobs if j.get("job_id") != job_record.get("job_id")]
    jobs.insert(0, job_record)
    JOBS_FILE.write_text(json.dumps(jobs[:50], indent=2, ensure_ascii=False), encoding="utf-8")


def _is_inside_workspace(path: Path) -> bool:
    """Safety guard: only allow deleting files inside C:\\SIGNAL311-Studio."""
    try:
        resolved = path.resolve()
        return resolved.is_relative_to(BASE_DIR.resolve())
    except Exception:
        return False


def _collect_job_local_files(job: dict[str, Any], include_source: bool = True) -> list[Path]:
    """Return unique local artifact file paths created by a job."""
    candidates: list[Path] = []

    if include_source and job.get("source_video"):
        candidates.append(Path(job["source_video"]))

    for clip in job.get("clips", []):
        for key in ("raw_clip_path", "final_video_path", "srt_path", "seo_path", "thumbnail_path"):
            val = clip.get(key)
            if val:
                p = Path(val)
                candidates.append(p)
                if key == "srt_path":
                    candidates.append(p.with_suffix(".ass"))

        raw_val = clip.get("raw_clip_path")
        if raw_val:
            raw_stem = Path(raw_val).stem
            candidates.append(BASE_DIR / "subtitles" / f"{raw_stem}.srt")
            candidates.append(BASE_DIR / "subtitles" / f"{raw_stem}.ass")

    unique: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def calculate_job_disk_mb(job: dict[str, Any], include_source: bool = True) -> float:
    """Estimate local PC disk space (MB) occupied by a project's files."""
    total_bytes = 0
    for p in _collect_job_local_files(job, include_source=include_source):
        if p.exists() and p.is_file() and _is_inside_workspace(p):
            try:
                total_bytes += p.stat().st_size
            except OSError:
                pass
    return round(total_bytes / (1024 * 1024), 1)


def delete_local_project(job_id: str, delete_source: bool = True) -> dict[str, Any]:
    """Delete local PC files for one past project. NEVER deletes videos on YouTube."""
    jobs = load_jobs()
    target = next((j for j in jobs if j.get("job_id") == job_id), None)
    remaining = [j for j in jobs if j.get("job_id") != job_id]

    if target is None:
        return {"deleted_files": 0, "freed_mb": 0.0, "locked_files": [], "source_kept_shared": False}

    source_path_str = target.get("source_video", "")
    source_shared = bool(
        source_path_str
        and any(j.get("source_video", "").lower() == source_path_str.lower() for j in remaining)
    )
    should_delete_source = delete_source and not source_shared

    deleted_count = 0
    freed_bytes = 0
    locked_files: list[str] = []

    for path in _collect_job_local_files(target, include_source=should_delete_source):
        if not path.exists() or not path.is_file() or not _is_inside_workspace(path):
            continue
        try:
            size = path.stat().st_size
            path.unlink()
            deleted_count += 1
            freed_bytes += size
        except OSError:
            locked_files.append(path.name)

    JOBS_FILE.write_text(json.dumps(remaining, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "deleted_files": deleted_count,
        "freed_mb": round(freed_bytes / (1024 * 1024), 1),
        "locked_files": locked_files,
        "source_kept_shared": delete_source and source_shared,
    }


def delete_all_local_projects(delete_sources: bool = True) -> dict[str, Any]:
    """Delete all past projects and their local PC artifacts. Preserves YouTube videos & OAuth."""
    jobs = load_jobs()
    deleted_count = 0
    freed_bytes = 0
    locked_files: list[str] = []

    seen_paths: set[str] = set()
    for job in jobs:
        for path in _collect_job_local_files(job, include_source=delete_sources):
            key = str(path).lower()
            if key in seen_paths:
                continue
            seen_paths.add(key)
            if path.exists() and path.is_file() and _is_inside_workspace(path):
                try:
                    size = path.stat().st_size
                    path.unlink()
                    deleted_count += 1
                    freed_bytes += size
                except OSError:
                    locked_files.append(path.name)

    cleanup_dirs = [
        BASE_DIR / "clips",
        BASE_DIR / "exports",
        BASE_DIR / "subtitles",
        BASE_DIR / "thumbnails",
        SEO_DIR,
    ]
    if delete_sources:
        cleanup_dirs.append(BASE_DIR / "uploads")

    for folder in cleanup_dirs:
        if not folder.exists():
            continue
        for item in folder.iterdir():
            if item.is_file() and _is_inside_workspace(item):
                try:
                    size = item.stat().st_size
                    item.unlink()
                    deleted_count += 1
                    freed_bytes += size
                except OSError:
                    locked_files.append(item.name)

    JOBS_FILE.write_text("[]", encoding="utf-8")

    return {
        "deleted_projects": len(jobs),
        "deleted_files": deleted_count,
        "freed_mb": round(freed_bytes / (1024 * 1024), 1),
        "locked_files": locked_files,
    }