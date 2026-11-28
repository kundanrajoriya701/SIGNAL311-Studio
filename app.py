import base64
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

import ai_engine
import clip_detector
import config
import seo_engine
import subtitle_engine
import video_engine

try:
    import gemini_engine
    GEMINI_MODULE_AVAILABLE = True
except ImportError:
    gemini_engine = None
    GEMINI_MODULE_AVAILABLE = False

try:
    import youtube_uploader
    YT_MODULE_AVAILABLE = True
except ImportError:
    youtube_uploader = None
    YT_MODULE_AVAILABLE = False

# ---------------------------------------
# PAGE CONFIGURATION (MUST BE FIRST)
# ---------------------------------------

st.set_page_config(
    page_title="SIGNAL311 STUDIO",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------
# HIGH-SPEED CACHED LOADERS
# ---------------------------------------

@st.cache_resource
def bootstrap_studio() -> dict[str, Any]:
    config.init_workspace()
    ffmpeg_ok = video_engine.check_ffmpeg()
    best_encoder = video_engine.detect_best_video_encoder() if ffmpeg_ok else "libx264"
    device, compute_type = ai_engine.detect_compute_backend()
    yt_libs_ok = bool(YT_MODULE_AVAILABLE and youtube_uploader.YOUTUBE_LIBS_AVAILABLE)
    gemini_sdk_ok = bool(GEMINI_MODULE_AVAILABLE and gemini_engine.GEMINI_SDK_AVAILABLE)
    hindi_fonts = subtitle_engine.ensure_hindi_fonts()
    return {
        "ffmpeg_ok": ffmpeg_ok,
        "encoder": best_encoder,
        "opencv_ok": video_engine.OPENCV_AVAILABLE,
        "device": device,
        "compute_type": compute_type,
        "yt_libs_ok": yt_libs_ok,
        "gemini_sdk_ok": gemini_sdk_ok,
        "hindi_fonts": hindi_fonts,
        "hindi_font": f"AI AUTO ({len(hindi_fonts)} FONTS)" if hindi_fonts else subtitle_engine._pick_devanagari_font(),
    }


@st.cache_resource
def load_header_banner_b64() -> tuple[str | None, str]:
    candidates = [
        config.BASE_DIR / "assets" / "header_banner.png",
        config.BASE_DIR / "assets" / "header_banner.jpg",
        config.BASE_DIR / "assets" / "header_banner.jpeg",
        config.BASE_DIR / "assets" / "Signal311 Studio_ Cinematic Brand Banner.png",
        config.BASE_DIR / "assets" / "banner.png",
        config.BASE_DIR / "Signal311 Studio_ Cinematic Brand Banner.png",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            return b64, mime
    return None, "image/png"


@st.cache_data(ttl=15, show_spinner=False)
def get_cached_settings() -> dict[str, Any]:
    return config.load_settings()


@st.cache_data(ttl=10, show_spinner=False)
def get_cached_jobs() -> list[dict[str, Any]]:
    return config.load_jobs()


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_youtube_status() -> dict[str, Any]:
    if not YT_MODULE_AVAILABLE or not youtube_uploader.YOUTUBE_LIBS_AVAILABLE:
        return {"connected": False, "channel": None, "message": "Install Google API packages"}
    creds, msg = youtube_uploader.get_credentials(allow_refresh=True)
    if creds is None:
        return {"connected": False, "channel": None, "message": msg}
    channel = youtube_uploader.get_channel_info(creds=creds)
    return {
        "connected": True,
        "channel": channel,
        "message": f"Connected: {channel['title']}" if channel else "Connected",
    }


@st.cache_data(ttl=3, show_spinner=False)
def list_videos(folder_str: str) -> list[Path]:
    folder = Path(folder_str)
    if not folder.exists():
        return []
    files = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in config.VIDEO_EXTENSIONS
    ]
    return sorted(files, key=lambda f: f.stat().st_mtime, reverse=True)


def invalidate_data_caches() -> None:
    get_cached_jobs.clear()
    list_videos.clear()


def open_folder_in_explorer(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(folder.resolve()))
    else:
        subprocess.Popen(["xdg-open", str(folder.resolve())])


def build_job_clips_zip(job: dict[str, Any]) -> Path | None:
    """Bundle all completed Shorts and cover thumbnails into a fast ZIP (ZIP_STORED)."""
    valid_videos: list[Path] = []
    valid_thumbs: list[Path] = []
    for clip in job.get("clips", []):
        p = Path(clip.get("final_video_path") or clip.get("raw_clip_path", ""))
        if p.exists() and p.is_file():
            valid_videos.append(p)
        tp = Path(clip.get("thumbnail_path", ""))
        if tp.exists() and tp.is_file():
            valid_thumbs.append(tp)

    if not valid_videos:
        return None

    safe_src = config.sanitize_filename(Path(job.get("source_name", "shorts")).stem, max_len=28)
    zip_path = config.BASE_DIR / "exports" / f"SIGNAL311_{safe_src}_{job['job_id']}_ALL_CLIPS.zip"
    expected_count = len(valid_videos) + len(valid_thumbs)

    if zip_path.exists() and zip_path.stat().st_size > 1024:
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                if len(zf.namelist()) >= expected_count:
                    return zip_path
        except Exception:
            pass

    temp_zip = zip_path.with_suffix(".tmp.zip")
    with zipfile.ZipFile(temp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for vid in valid_videos:
            zf.write(vid, arcname=vid.name)
        for tp in valid_thumbs:
            zf.write(tp, arcname=f"thumbnails/{tp.name}")
    temp_zip.replace(zip_path)
    return zip_path


def fmt_mb(path: Path) -> str:
    try:
        return f"{path.stat().st_size / (1024 * 1024):.1f} MB"
    except OSError:
        return "0.0 MB"


def fmt_mmss(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    m, s = divmod(secs, 60)
    return f"{m:02d}:{s:02d}"


SYS_INFO = bootstrap_studio()
SETTINGS = get_cached_settings()
YT_STATUS = get_cached_youtube_status()
BANNER_B64, BANNER_MIME = load_header_banner_b64()

# ---------------------------------------
# GPU-LIGHT PRO-CINEMA OBSIDIAN & GOLD THEME
# ---------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@500;700&display=swap');

:root {
    --bg-void: #030407;
    --gold-hi: #ffe382;
    --gold-mid: #e6b422;
    --crimson: #e50914;
    --cyan: #38bdf8;
    --border-soft: rgba(255, 255, 255, 0.08);
    --border-gold: rgba(230, 180, 34, 0.34);
    --text-main: #f8fafc;
    --text-muted: #8e98ad;
}

html, body, [class*="css"] {
    font-family: 'Outfit', 'Nirmala UI', sans-serif;
    color: var(--text-main);
}

.stApp {
    background:
        radial-gradient(ellipse 60% 28% at 15% 0%, rgba(56, 189, 248, 0.07) 0%, transparent 65%),
        radial-gradient(ellipse 60% 30% at 85% 0%, rgba(229, 9, 20, 0.09) 0%, transparent 65%),
        #030407;
    color: var(--text-main);
}

.block-container {
    padding-top: 0.9rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1420px;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.banner-frame {
    width: 100%;
    border-radius: 18px;
    overflow: hidden;
    border: 1px solid var(--border-gold);
    box-shadow: 0 20px 52px rgba(0, 0, 0, 0.85), 0 0 36px rgba(230, 180, 34, 0.12);
    margin-bottom: 14px;
    background: #030407;
}

.banner-frame img {
    width: 100%;
    height: auto;
    display: block;
    object-fit: cover;
}

.status-ribbon {
    background: linear-gradient(90deg, #0a0c13 0%, #10131f 50%, #0a0c13 100%);
    border: 1px solid var(--border-soft);
    border-radius: 12px;
    padding: 9px 16px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}

.ribbon-group {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.pill-gold, .pill-ok, .pill-red, .pill-blue {
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.7px;
    font-family: 'JetBrains Mono', monospace;
    display: inline-block;
}

.pill-gold { background: rgba(230, 180, 34, 0.13); border: 1px solid rgba(255, 227, 130, 0.40); color: #ffe382; }
.pill-ok   { background: rgba(16, 185, 129, 0.13); border: 1px solid rgba(16, 185, 129, 0.42); color: #34d399; }
.pill-red  { background: rgba(229, 9, 20, 0.14);   border: 1px solid rgba(229, 9, 20, 0.45);   color: #ff6b73; }
.pill-blue { background: rgba(56, 189, 248, 0.13); border: 1px solid rgba(56, 189, 248, 0.40); color: #38bdf8; }

[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(180deg, #0d1019 0%, #080a10 100%);
    border: 1px solid rgba(255, 255, 255, 0.085) !important;
    border-radius: 16px !important;
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.58);
}

.stat-tile {
    background: linear-gradient(160deg, #111420 0%, #090b11 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-top: 2px solid rgba(230, 180, 34, 0.55);
    border-radius: 14px;
    padding: 13px 16px;
}

.stat-label {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    color: var(--text-muted);
    font-family: 'JetBrains Mono', monospace;
}

.stat-value {
    font-size: 25px;
    font-weight: 800;
    color: #ffffff;
    margin-top: 3px;
    font-family: 'JetBrains Mono', monospace;
}

.stat-sub {
    font-size: 11.5px;
    color: var(--gold-hi);
    margin-top: 2px;
}

.step-label {
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2.2px;
    text-transform: uppercase;
    color: var(--gold-hi);
    margin-bottom: 10px;
    font-family: 'JetBrains Mono', monospace;
}

[data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(135deg, #07090e 0%, #121523 100%);
    border: 1.5px dashed rgba(230, 180, 34, 0.48);
    border-radius: 14px;
    padding: 22px 16px;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #ffe382;
    box-shadow: 0 0 24px rgba(230, 180, 34, 0.18);
}

.active-video-pill {
    background: linear-gradient(135deg, rgba(230, 180, 34, 0.11) 0%, rgba(16, 185, 129, 0.08) 100%);
    border: 1px solid rgba(230, 180, 34, 0.36);
    border-radius: 12px;
    padding: 11px 14px;
    margin-top: 10px;
    font-size: 13px;
    line-height: 1.5;
}

.stButton button[kind="primary"],
.stDownloadButton button[kind="primary"] {
    background: linear-gradient(180deg, #ffe787 0%, #eab308 55%, #b88200 100%);
    border: 1px solid rgba(255, 245, 185, 0.65);
    color: #050608;
    font-weight: 900;
    font-size: 14px;
    letter-spacing: 0.6px;
    border-radius: 12px;
    padding: 0.68rem 1.15rem;
    box-shadow: 0 8px 24px rgba(234, 179, 8, 0.30);
}

.stButton button[kind="primary"]:hover,
.stDownloadButton button[kind="primary"]:hover {
    filter: brightness(1.07);
    transform: translateY(-1px);
}

.stButton button[kind="secondary"],
.stDownloadButton button[kind="secondary"] {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.14);
    color: #f8fafc;
    border-radius: 11px;
    font-weight: 700;
}

.stLinkButton a {
    background: linear-gradient(135deg, #e50914 0%, #b91c1c 100%);
    border: 1px solid rgba(255, 130, 130, 0.35);
    color: #ffffff !important;
    border-radius: 11px;
    font-weight: 700;
}

.clip-header-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 11.5px;
    color: var(--text-muted);
    font-family: 'JetBrains Mono', monospace;
    margin-bottom: 6px;
}

.clip-title-banner {
    font-size: 16.5px;
    font-weight: 800;
    color: #ffe382;
    margin: 4px 0 10px 0;
    line-height: 1.4;
}

.clip-meta {
    background: #06070b;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 11px;
    padding: 11px 13px;
    margin-top: 10px;
    font-size: 12.5px;
    line-height: 1.72;
    color: #cbd5e1;
}

.hashtag-bar {
    color: #38bdf8;
    font-size: 12.5px;
    margin: 6px 0;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
}

.live-log-box {
    background: #06070b;
    border: 1px solid rgba(230, 180, 34, 0.28);
    border-radius: 12px;
    padding: 12px 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: #cbd5e1;
    line-height: 1.7;
    max-height: 220px;
    overflow-y: auto;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #0b0d14;
    padding: 5px;
    border-radius: 13px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    margin-bottom: 14px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    padding: 8px 18px;
    font-weight: 700;
    color: #8e98ad;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(230, 180, 34, 0.20) 0%, rgba(229, 9, 20, 0.14) 100%) !important;
    color: #ffe382 !important;
    border: 1px solid rgba(230, 180, 34, 0.36);
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------
# YOUTUBE UPLOAD HELPER
# ---------------------------------------

def upload_single_clip_record(
    clip: dict[str, Any],
    settings: dict[str, Any],
    progress_callback=None,
) -> dict[str, Any]:
    if not YT_MODULE_AVAILABLE:
        return {"success": False, "error": "youtube_uploader.py is not installed yet."}

    vid_path = Path(clip.get("final_video_path") or clip.get("raw_clip_path", ""))
    seo = clip.get("seo") or {}
    title = seo.get("title") or f"SIGNAL311 Short #{clip.get('clip_index', 1)}"
    description = seo.get("description") or "SIGNAL311 — VIRAL • ENTERTAINMENT • TRENDING\n\n#Shorts #SIGNAL311"
    tags = seo.get("tags") or ["shorts", "SIGNAL311"]

    res = youtube_uploader.upload_video(
        video_path=vid_path,
        title=title,
        description=description,
        tags=tags,
        category_id=settings.get("youtube_category", "24"),
        privacy_status=settings.get("youtube_privacy", "unlisted"),
        progress_callback=progress_callback,
    )

    clip["upload_status"] = res["status"]
    if res["success"]:
        clip["youtube_video_id"] = res["video_id"]
        clip["youtube_url"] = res["youtube_url"]
        clip["youtube_studio_url"] = res["studio_url"]
        clip["privacy_status"] = res["privacy_status"]
        clip["upload_error"] = ""
    else:
        clip["upload_error"] = res.get("error", "Unknown upload error")

    return res


# ---------------------------------------
# BACKGROUND BATCH WORKER (MULTI-VIDEO QUEUE + WATERMARK + THUMBNAILS + GEMINI HYBRID)
# ---------------------------------------

def _background_batch_worker(
    runner: dict[str, Any],
    source_videos: list[Path],
    subtitle_style: str,
    subtitle_size: str,
    language_mode: str,
    settings: dict[str, Any],
    yt_connected: bool,
    best_encoder: str,
) -> None:
    cancel_event: threading.Event = runner["cancel_event"]
    state_lock = threading.Lock()
    total_videos = len(source_videos)

    def set_progress(v_idx: int, local_pct: float, status_text: str | None = None) -> None:
        overall = ((v_idx - 1) + min(1.0, max(0.0, local_pct))) / max(1, total_videos)
        with state_lock:
            runner["progress"] = float(min(1.0, max(0.0, overall)))
            if status_text is not None:
                prefix = f"[Video {v_idx}/{total_videos}] " if total_videos > 1 else ""
                runner["status_text"] = f"{prefix}{status_text}"

    def log(msg: str, v_idx: int | None = None, local_pct: float | None = None, status_text: str | None = None) -> None:
        with state_lock:
            runner["logs"].append(msg)
        if v_idx is not None and local_pct is not None:
            set_progress(v_idx, local_pct, status_text)

    used_titles = seo_engine.collect_existing_titles(config.load_jobs())
    auto_upload_active = bool(settings.get("auto_upload", True)) and yt_connected and YT_MODULE_AVAILABLE
    fast_preset = settings.get("ffmpeg_preset", "ultrafast")
    if fast_preset == "veryfast":
        fast_preset = "ultrafast"

    wm_text = (settings.get("watermark_text") or "signal311").strip() if settings.get("watermark_enabled", True) else ""

    gemini_key = (settings.get("gemini_api_key") or "").strip()
    gemini_model = settings.get("gemini_model", "gemini-3.5-flash-lite")
    use_gemini = bool(
        settings.get("use_gemini_api", True)
        and gemini_key
        and GEMINI_MODULE_AVAILABLE
        and gemini_engine.GEMINI_SDK_AVAILABLE
    )

    completed_jobs: list[dict[str, Any]] = []
    quota_exhausted = False

    try:
        for v_idx, source_video in enumerate(source_videos, start=1):
            if cancel_event.is_set():
                raise InterruptedError("Cancelled by user.")

            job_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{v_idx:02d}"
            safe_stem = config.sanitize_filename(source_video.stem, max_len=36)
            temp_wav = config.BASE_DIR / "logs" / f"__audio_{job_id}_{safe_stem}.wav"

            job_record: dict[str, Any] = {
                "job_id": job_id,
                "created_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                "source_video": str(source_video),
                "source_name": source_video.name,
                "subtitle_style": subtitle_style,
                "subtitle_size": subtitle_size,
                "language_mode": language_mode,
                "detected_language": "unknown",
                "status": "running",
                "clips": [],
            }

            try:
                log(
                    f"🎬 ━━ Video {v_idx}/{total_videos}: {source_video.name} ━━",
                    v_idx, 0.03, f"Inspecting {source_video.name}...",
                )
                info = video_engine.probe_video(source_video)
                total_duration = info["duration"]
                has_audio = info["has_audio"]
                source_fps = float(info.get("fps", 30.0))
                wm_info = f" • Watermark: '{wm_text}' (bottom-right)" if wm_text else ""
                log(
                    f"   ↳ Ready: {fmt_mmss(total_duration)} • {info['width']}×{info['height']} • {best_encoder.upper()}{wm_info}",
                    v_idx, 0.07,
                )

                if cancel_event.is_set():
                    raise InterruptedError("Cancelled by user.")

                # STAGE 2: Fast Audio Extraction + Local Whisper
                audio_energy: dict[str, Any] = {"window_sec": 0.5, "rms": [], "silence_mask": []}
                transcription: dict[str, Any] = {
                    "language": "none",
                    "language_probability": 0.0,
                    "duration": total_duration,
                    "segments": [],
                    "words": [],
                }

                if has_audio:
                    whisper_model = settings.get("whisper_model", "small")
                    log(
                        f"🎙️ Transcribing audio ({whisper_model} • word-sync)...",
                        v_idx, 0.09, "Transcribing audio with Faster-Whisper...",
                    )
                    wav_ok = ai_engine.extract_audio_wav(source_video, temp_wav, cancel_event=cancel_event)
                    if cancel_event.is_set():
                        raise InterruptedError("Cancelled by user.")

                    if wav_ok:
                        audio_energy = ai_engine.compute_audio_energy(temp_wav, window_sec=0.5)

                        def _whisper_cb(pct: float, msg: str) -> None:
                            set_progress(v_idx, 0.10 + 0.30 * pct, f"Transcribing: {msg}")

                        transcription = ai_engine.transcribe_video(
                            temp_wav,
                            model_size=whisper_model,
                            language_mode=language_mode,
                            progress_callback=_whisper_cb,
                            cancel_event=cancel_event,
                        )
                        if cancel_event.is_set():
                            raise InterruptedError("Cancelled by user.")

                        detected_lang = transcription.get("language", "unknown")
                        job_record["detected_language"] = detected_lang
                        lang_display = "HINDI (हिन्दी)" if detected_lang == "hi" else detected_lang.upper()
                        log(
                            f"   ↳ Language: {lang_display} ({transcription['language_probability'] * 100:.0f}%) • "
                            f"{len(transcription['segments'])} segments",
                            v_idx, 0.42,
                        )
                else:
                    log("⚠️ No audio stream — using visual highlight detection.", v_idx, 0.42)

                # STAGE 3: Viral Moment Detection (Gemini Hybrid + Local Fallback)
                def _scene_cb(pct: float, msg: str) -> None:
                    set_progress(v_idx, 0.44 + 0.10 * pct, msg)

                moments = None
                if use_gemini and transcription.get("segments"):
                    log(
                        f"✨ Analyzing transcript with Gemini ({gemini_model})...",
                        v_idx, 0.44, "Gemini AI selecting viral Shorts moments...",
                    )
                    moments = gemini_engine.detect_viral_moments_gemini(
                        transcription=transcription,
                        total_duration=total_duration,
                        min_duration=float(settings.get("min_clip_duration", 30.0)),
                        max_duration=float(settings.get("max_clip_duration", 50.0)),
                        max_clips=int(settings.get("max_clips", 0)),
                        api_key=gemini_key,
                        model_name=gemini_model,
                    )

                if not moments:
                    if use_gemini:
                        log("   ↳ Gemini fallback → using local highlight detector...", v_idx, 0.46)
                    else:
                        log("🧠 Scanning scenes & local highlight scoring...", v_idx, 0.44, "Finding best Shorts moments...")
                    moments = clip_detector.detect_best_moments(
                        video_path=source_video,
                        transcription=transcription,
                        audio_energy=audio_energy,
                        total_duration=total_duration,
                        min_duration=float(settings.get("min_clip_duration", 30.0)),
                        max_duration=float(settings.get("max_clip_duration", 50.0)),
                        max_clips=int(settings.get("max_clips", 0)),
                        progress_callback=_scene_cb,
                        cancel_event=cancel_event,
                    )

                if cancel_event.is_set():
                    raise InterruptedError("Cancelled by user.")

                n_clips = max(1, len(moments))
                detected_lang = transcription.get("language", "auto")
                log(
                    f"   ↳ Selected {len(moments)} moment(s). Rendering 2x parallel ({best_encoder.upper()})...",
                    v_idx, 0.55, f"Rendering {len(moments)} Shorts in parallel...",
                )

                # STAGE 4: Parallel 1-Pass Render + Subtitles + Watermark + Thumbnail + SEO
                completed_renders = 0

                def _process_one_clip(idx: int, moment: dict[str, Any]) -> dict[str, Any]:
                    clip_stem = f"{safe_stem}_{job_id}_short_{idx:02d}"
                    final_export_path = config.BASE_DIR / "exports" / f"{clip_stem}.mp4"
                    subtitles_dir = config.BASE_DIR / "subtitles"

                    clip_result: dict[str, Any] = {
                        "clip_index": idx,
                        "clip_stem": clip_stem,
                        "language": detected_lang,
                        "start": moment["start"],
                        "end": moment["end"],
                        "duration": moment["duration"],
                        "opening_hook": moment["opening_hook"],
                        "ending_point": moment["ending_point"],
                        "reason": moment["reason"],
                        "engagement_potential": moment["engagement_potential"],
                        "transcript": moment["transcript"],
                        "raw_clip_path": str(final_export_path),
                        "final_video_path": "",
                        "srt_path": "",
                        "seo_path": "",
                        "thumbnail_path": "",
                        "seo": {},
                        "crop_mode": "",
                        "render_status": "Pending",
                        "subtitle_status": "Pending",
                        "seo_status": "Pending",
                        "upload_status": "Saved Locally (Ready for YouTube)",
                        "youtube_video_id": "",
                        "youtube_url": "",
                        "youtube_studio_url": "",
                        "privacy_status": settings.get("youtube_privacy", "unlisted"),
                        "error": "",
                        "upload_error": "",
                    }

                    if cancel_event.is_set():
                        return clip_result

                    crop_info = video_engine.detect_smart_crop(
                        video_path=source_video,
                        start_sec=moment["start"],
                        end_sec=moment["end"],
                        src_w=info["width"],
                        src_h=info["height"],
                    )
                    clip_result["crop_mode"] = crop_info["mode"]

                    clip_slice = ai_engine.slice_transcript(transcription, moment["start"], moment["end"])
                    proofread_ok = False
                    if use_gemini and settings.get("gemini_proofread_subtitles", True):
                        clip_slice, proofread_ok = gemini_engine.proofread_clip_subtitles_gemini(
                            clip_slice=clip_slice,
                            api_key=gemini_key,
                            model_name=gemini_model,
                        )
                        if proofread_ok and clip_slice.get("text"):
                            clip_result["transcript"] = clip_slice["text"]

                    ass_path: Path | None = None
                    srt_path = subtitles_dir / f"{clip_stem}.srt"

                    if settings.get("auto_subtitles", True):
                        if clip_slice.get("segments") or clip_slice.get("words"):
                            subtitle_engine.save_srt_file(clip_slice.get("segments", []), srt_path)
                            ass_path = subtitles_dir / f"{clip_stem}.ass"
                            used_font = subtitle_engine.generate_ass_file(
                                clip_transcript=clip_slice,
                                ass_path=ass_path,
                                style_name=subtitle_style,
                                size_name=subtitle_size,
                                face_low=crop_info.get("face_low", False),
                                reason=moment.get("reason", ""),
                            )
                            clip_result["srt_path"] = str(srt_path)
                            proof_tag = " • Gemini Proofread" if proofread_ok else ""
                            clip_result["subtitle_status"] = f"Burned ({subtitle_style} • {subtitle_size} • {used_font}{proof_tag})"
                        else:
                            clip_result["subtitle_status"] = "No speech detected (exported clean)"
                    else:
                        clip_result["subtitle_status"] = "Disabled in Settings"

                    ok_render, was_cancelled, enc_or_err = video_engine.render_vertical_short_fast(
                        source_video=source_video,
                        output_path=final_export_path,
                        start_sec=moment["start"],
                        end_sec=moment["end"],
                        crop_info=crop_info,
                        has_audio=has_audio,
                        ass_file_path=ass_path,
                        target_w=int(settings.get("video_width", 1080)),
                        target_h=int(settings.get("video_height", 1920)),
                        preset=fast_preset,
                        encoder=best_encoder,
                        source_fps=source_fps,
                        watermark_text=wm_text,
                        cancel_event=cancel_event,
                    )

                    if was_cancelled or cancel_event.is_set():
                        return clip_result

                    if not ok_render:
                        clip_result["render_status"] = "Failed"
                        clip_result["error"] = enc_or_err
                        return clip_result

                    wm_badge = f" • WM:{wm_text}" if wm_text else ""
                    clip_result["render_status"] = f"Turbo {enc_or_err.upper()} 1080×1920 ({crop_info['mode']}{wm_badge})"
                    clip_result["final_video_path"] = str(final_export_path)

                    # Extract sharpest cover frame thumbnail
                    thumb_path = config.BASE_DIR / "thumbnails" / f"{clip_stem}_thumb.jpg"
                    if hasattr(video_engine, "extract_best_thumbnail"):
                        if video_engine.extract_best_thumbnail(final_export_path, thumb_path):
                            clip_result["thumbnail_path"] = str(thumb_path)

                    if settings.get("auto_seo", True):
                        seo_pkg = None
                        if use_gemini:
                            with state_lock:
                                seo_pkg = gemini_engine.generate_seo_gemini(
                                    clip_transcript=clip_slice.get("text") or moment.get("transcript", ""),
                                    opening_hook=moment.get("opening_hook", ""),
                                    reason=moment.get("reason", ""),
                                    source_name=source_video.name,
                                    clip_index=idx,
                                    duration=moment["duration"],
                                    used_titles=used_titles,
                                    language=detected_lang,
                                    api_key=gemini_key,
                                    model_name=gemini_model,
                                )
                        if seo_pkg is None:
                            with state_lock:
                                seo_pkg = seo_engine.generate_seo_package(
                                    clip_transcript=clip_slice.get("text") or moment.get("transcript", ""),
                                    opening_hook=moment.get("opening_hook", ""),
                                    reason=moment.get("reason", ""),
                                    source_name=source_video.name,
                                    clip_index=idx,
                                    duration=moment["duration"],
                                    used_titles=used_titles,
                                    language=detected_lang,
                                )
                        seo_file = seo_engine.save_clip_seo(seo_pkg, config.SEO_DIR, clip_stem)
                        clip_result["seo"] = seo_pkg
                        clip_result["seo_path"] = str(seo_file)
                        seo_lang_tag = "Hindi" if seo_pkg.get("language") == "hi" else "English"
                        seo_src = "Gemini AI" if "Gemini" in seo_pkg.get("source", "") else "Local"
                        clip_result["seo_status"] = f"Generated ({seo_lang_tag} • {seo_src})"
                    else:
                        clip_result["seo_status"] = "Disabled in Settings"

                    return clip_result

                max_workers = min(2, len(moments)) if moments else 1
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = {
                        pool.submit(_process_one_clip, idx, moment): idx
                        for idx, moment in enumerate(moments, start=1)
                    }
                    for fut in as_completed(futures):
                        if cancel_event.is_set():
                            break
                        c_res = fut.result()
                        if cancel_event.is_set():
                            break

                        completed_renders += 1
                        local_pct = 0.56 + 0.30 * (completed_renders / n_clips)
                        with state_lock:
                            job_record["clips"].append(c_res)
                            job_record["clips"].sort(key=lambda x: x["clip_index"])
                            config.save_job(job_record)

                        title_preview = (c_res.get("seo") or {}).get("title", f"Short #{c_res['clip_index']}")
                        if c_res.get("final_video_path"):
                            log(
                                f"⚡ Short #{c_res['clip_index']}/{len(moments)} • {title_preview}",
                                v_idx, local_pct, f"Rendered {completed_renders}/{len(moments)} Shorts...",
                            )
                        else:
                            log(f"⚠️ Short #{c_res['clip_index']} failed: {c_res.get('error', '')}", v_idx, local_pct)

                if cancel_event.is_set():
                    raise InterruptedError("Cancelled by user.")

                # STAGE 5: YouTube Auto-Upload
                if auto_upload_active and job_record["clips"]:
                    log("☁️ Uploading finished Shorts to YouTube...", v_idx, 0.88, "Uploading Shorts to YouTube...")
                    ready_clips = [c for c in job_record["clips"] if c.get("final_video_path")]
                    for u_idx, clip_item in enumerate(ready_clips, start=1):
                        if cancel_event.is_set():
                            raise InterruptedError("Cancelled by user.")
                        if quota_exhausted:
                            clip_item["upload_status"] = "Queued (YouTube quota reached)"
                            continue

                        def _upload_cb(u_pct: float, u_msg: str) -> None:
                            set_progress(
                                v_idx,
                                0.88 + 0.10 * ((u_idx - 1 + u_pct) / max(1, len(ready_clips))),
                                f"Upload {u_idx}/{len(ready_clips)}: {u_msg}",
                            )

                        u_res = upload_single_clip_record(clip_item, settings, progress_callback=_upload_cb)
                        config.save_job(job_record)
                        if u_res["success"]:
                            log(f"   ↳ ✅ YouTube #{clip_item['clip_index']}: {u_res['youtube_url']}")
                        else:
                            if u_res.get("quota_exceeded"):
                                quota_exhausted = True
                            log(f"   ↳ ⚠️ Upload #{clip_item['clip_index']} failed: {u_res.get('error', '')}")

                build_job_clips_zip(job_record)
                job_record["status"] = "completed"
                config.save_job(job_record)
                completed_jobs.append(job_record)
                runner["job"] = job_record
                log(f"✅ Finished {source_video.name} ({len(job_record['clips'])} Shorts + Thumbnails + ZIP ready).", v_idx, 1.0)
            finally:
                temp_wav.unlink(missing_ok=True)

        runner["completed_jobs"] = completed_jobs
        runner["state"] = "completed"
        total_clips_all = sum(len(j.get("clips", [])) for j in completed_jobs)
        log(
            f"🎉 Batch Complete! {len(completed_jobs)} video(s) → {total_clips_all} Short(s) ready.",
            total_videos, 1.0, "✅ Batch Automation Complete!",
        )
    except InterruptedError:
        if completed_jobs:
            runner["job"] = completed_jobs[-1]
        runner["completed_jobs"] = completed_jobs
        runner["state"] = "cancelled"
        log(
            f"🛑 Automation cancelled. {len(completed_jobs)} finished project(s) were preserved.",
            None, None, "🛑 Automation Cancelled",
        )
    except Exception as exc:
        runner["completed_jobs"] = completed_jobs
        runner["state"] = "failed"
        log(f"❌ Error: {exc}", None, None, f"❌ Failed: {exc}")
    finally:
        runner["running"] = False


def start_background_automation(
    source_videos: list[Path],
    subtitle_style: str,
    subtitle_size: str,
    language_mode: str,
    settings: dict[str, Any],
    yt_connected: bool,
    best_encoder: str,
) -> None:
    runner: dict[str, Any] = {
        "running": True,
        "state": "running",
        "progress": 0.01,
        "status_text": f"Starting Batch Queue ({len(source_videos)} video(s) • {best_encoder.upper()})...",
        "logs": [f"🚀 Batch started: {len(source_videos)} video(s) queued ({best_encoder.upper()} • 2x parallel)..."],
        "cancel_event": threading.Event(),
        "job": None,
        "completed_jobs": [],
    }
    t = threading.Thread(
        target=_background_batch_worker,
        args=(runner, source_videos, subtitle_style, subtitle_size, language_mode, settings, yt_connected, best_encoder),
        daemon=True,
    )
    runner["thread"] = t
    st.session_state["pipeline_runner"] = runner
    t.start()


# ---------------------------------------
# LIVE PROGRESS POLLING FRAGMENT
# ---------------------------------------

@st.fragment(run_every=0.8)
def render_live_pipeline_monitor() -> None:
    runner = st.session_state.get("pipeline_runner")
    if not runner:
        return

    st.progress(runner.get("progress", 0.0), text=runner.get("status_text", "Running..."))
    logs_html = "<br>".join(runner.get("logs", [])[-16:])
    st.markdown(f'<div class="live-log-box">{logs_html}</div>', unsafe_allow_html=True)

    if not runner.get("running", False):
        state = runner.get("state")
        if runner.get("job"):
            st.session_state["latest_job"] = runner["job"]
        invalidate_data_caches()

        done_jobs = runner.get("completed_jobs") or []
        total_clips = sum(len(j.get("clips", [])) for j in done_jobs)

        if state == "cancelled":
            st.session_state["cleanup_notice"] = "🛑 Automation cancelled cleanly. Any already-finished Shorts were kept."
        elif state == "completed":
            st.session_state["cleanup_notice"] = (
                f"✅ Batch complete! {len(done_jobs)} video(s) processed → {total_clips} Short(s) generated & ZIP ready. "
                "Switch projects in Past Projects to view all runs."
            )
        elif state == "failed":
            st.session_state["cleanup_notice"] = f"❌ Automation stopped with error: {runner.get('status_text', '')}"

        st.session_state["pipeline_runner"] = None
        st.rerun()


# ---------------------------------------
# ISOLATED FRAGMENT FOR INSTANT CARD INTERACTION + ZIP DOWNLOAD + THUMBNAILS
# ---------------------------------------

@st.fragment
def render_results_cards(job: dict[str, Any], key_prefix: str = "main") -> None:
    clips = job.get("clips", [])
    if not clips:
        st.info("No clips generated in this run.")
        return

    job_id = job["job_id"]
    uploaded_n = sum(1 for c in clips if c.get("youtube_video_id"))
    disk_mb = config.calculate_job_disk_mb(job, include_source=True)
    lazy_mode = len(clips) > 4
    zip_path = build_job_clips_zip(job)

    h1, h_zip, h2, h3, h4 = st.columns([2.0, 1.25, 0.85, 0.95, 1.1], vertical_alignment="center")
    h1.markdown(
        f"### 🎬 Shorts ({len(clips)}) "
        f"<span style='font-size:12.5px; color:#ffe382; font-family:JetBrains Mono,monospace;'>"
        f"• {uploaded_n}/{len(clips)} YT</span>",
        unsafe_allow_html=True,
    )

    if zip_path and zip_path.exists():
        with open(zip_path, "rb") as zf:
            h_zip.download_button(
                f"📦 Download All ZIP ({fmt_mb(zip_path)})",
                data=zf,
                file_name=zip_path.name,
                mime="application/zip",
                type="primary",
                width="stretch",
                key=f"{key_prefix}_zip_{job_id}",
            )
    else:
        h_zip.button("📦 No Clips to Zip", disabled=True, width="stretch", key=f"{key_prefix}_nozip_{job_id}")

    if h2.button("📁 Exports", width="stretch", key=f"{key_prefix}_exp_{job_id}"):
        open_folder_in_explorer(config.BASE_DIR / "exports")

    if YT_STATUS["connected"] and uploaded_n < len(clips):
        if h3.button("☁️ Upload All", width="stretch", key=f"{key_prefix}_upall_{job_id}"):
            bar = st.progress(0.0, text="Uploading pending Shorts to YouTube...")
            pending_clips = [
                c for c in clips
                if not c.get("youtube_video_id") and Path(c.get("final_video_path", "")).exists()
            ]
            for p_idx, p_clip in enumerate(pending_clips, start=1):
                res = upload_single_clip_record(p_clip, SETTINGS)
                config.save_job(job)
                bar.progress(p_idx / max(1, len(pending_clips)), text=f"Processed {p_idx}/{len(pending_clips)}")
                if res.get("quota_exceeded"):
                    st.warning(res["error"])
                    break
            invalidate_data_caches()
            st.session_state["latest_job"] = job
            st.rerun(scope="fragment")
    else:
        if h3.button("📁 SEO Files", width="stretch", key=f"{key_prefix}_seo_{job_id}"):
            open_folder_in_explorer(config.SEO_DIR)

    with h4.popover("🗑️ Delete Local", width="stretch"):
        st.markdown("**Delete Local PC Files Only**")
        st.caption(
            f"Frees ~**{disk_mb} MB** from your PC (`clips/`, `exports/`, `subtitles/`, `thumbnails/`, `seo/`). "
            "**Videos uploaded to YouTube will NOT be deleted.**"
        )
        del_src = st.checkbox(
            "Also delete source video from `/uploads`",
            value=True,
            key=f"{key_prefix}_delsrc_{job_id}",
        )
        if st.button(
            "Confirm Local Delete",
            type="primary",
            width="stretch",
            key=f"{key_prefix}_confdel_{job_id}",
        ):
            if zip_path and zip_path.exists():
                zip_path.unlink(missing_ok=True)
            summary = config.delete_local_project(job_id, delete_source=del_src)
            if st.session_state.get("latest_job", {}).get("job_id") == job_id:
                st.session_state["latest_job"] = None
            invalidate_data_caches()
            st.session_state["cleanup_notice"] = (
                f"Deleted {summary['deleted_files']} local file(s) ({summary['freed_mb']} MB freed). "
                "Your YouTube videos were not touched."
            )
            st.rerun()

    cols = st.columns(2, gap="large")
    for idx, clip in enumerate(clips):
        seo = clip.get("seo") or {}
        yt_id = clip.get("youtube_video_id", "")
        yt_url = clip.get("youtube_url", "")
        studio_url = clip.get("youtube_studio_url") or (
            f"https://studio.youtube.com/video/{yt_id}/edit" if yt_id else ""
        )

        with cols[idx % 2]:
            with st.container(border=True):
                lang_tag = "🇮🇳 हिन्दी" if (clip.get("language") == "hi" or seo.get("language") == "hi") else "🇬🇧 EN"
                st.markdown(
                    f"""
                    <div class="clip-header-row">
                        <span>SHORT #{clip['clip_index']:02d} • {lang_tag} • {fmt_mmss(clip['start'])} → {fmt_mmss(clip['end'])} ({clip['duration']}s)</span>
                        <span style="color:#ffe382;">{clip.get('engagement_potential', 'Estimated')}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if seo.get("title"):
                    st.markdown(f'<div class="clip-title-banner">{seo["title"]}</div>', unsafe_allow_html=True)

                vid_path = Path(clip.get("final_video_path") or clip.get("raw_clip_path", ""))
                if vid_path.exists():
                    if lazy_mode and idx >= 2:
                        show_vid = st.toggle(
                            f"▶ Load Video Preview ({fmt_mb(vid_path)})",
                            value=False,
                            key=f"{key_prefix}_vid_{job_id}_{clip['clip_index']}",
                        )
                        if show_vid:
                            st.video(str(vid_path))
                    else:
                        st.video(str(vid_path))
                else:
                    st.warning("Local video file was removed or not found on disk.")

                privacy_label = clip.get("privacy_status", "unlisted").upper()
                if yt_id:
                    yt_status_html = (
                        f'<span style="color:#34d399; font-weight:700;">● {clip.get("upload_status", "Uploaded")}</span> '
                        f'• <code>{yt_id}</code> ({privacy_label})'
                    )
                else:
                    yt_status_html = f'<span style="color:#ffe382;">● {clip.get("upload_status", "Saved Locally")}</span>'

                st.markdown(
                    f"""
                    <div class="clip-meta">
                        <div><strong style="color:#ffffff;">Subtitles:</strong> {clip.get('subtitle_status', '—')}</div>
                        <div><strong style="color:#ffffff;">Render:</strong> {clip.get('render_status', '—')}</div>
                        <div><strong style="color:#ffffff;">SEO:</strong> {clip.get('seo_status', 'Pending')}</div>
                        <div><strong style="color:#ffffff;">YouTube:</strong> {yt_status_html}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.write("")
                act_c1, act_c2 = st.columns(2)
                if vid_path.exists():
                    with open(vid_path, "rb") as vf:
                        act_c1.download_button(
                            f"⬇️ Download MP4 ({fmt_mb(vid_path)})",
                            data=vf,
                            file_name=vid_path.name,
                            mime="video/mp4",
                            width="stretch",
                            key=f"{key_prefix}_dl_{job_id}_{clip['clip_index']}",
                        )

                if yt_url:
                    act_c2.link_button("▶️ Open on YouTube", yt_url, width="stretch")
                elif YT_STATUS["connected"] and vid_path.exists():
                    btn_label = (
                        "🔄 Retry Upload"
                        if clip.get("upload_error")
                        else f"☁️ Upload ({SETTINGS.get('youtube_privacy', 'unlisted').title()})"
                    )
                    if act_c2.button(
                        btn_label,
                        key=f"{key_prefix}_up_{job_id}_{clip['clip_index']}",
                        width="stretch",
                    ):
                        p_bar = st.progress(0.0, text="Starting YouTube upload...")

                        def _card_cb(pct: float, msg: str) -> None:
                            p_bar.progress(min(1.0, pct), text=msg)

                        u_res = upload_single_clip_record(clip, SETTINGS, progress_callback=_card_cb)
                        config.save_job(job)
                        invalidate_data_caches()
                        st.session_state["latest_job"] = job
                        if u_res["success"]:
                            st.success(f"Uploaded! {u_res['youtube_url']}")
                            st.rerun(scope="fragment")
                        else:
                            st.error(u_res.get("error", "Upload failed."))
                elif studio_url:
                    act_c2.link_button("🛠️ YouTube Studio", studio_url, width="stretch")

                if clip.get("error"):
                    st.error(clip["error"])
                if clip.get("upload_error") and not yt_id:
                    st.warning(f"Upload issue: {clip['upload_error']}")

                tab_seo, tab_copy, tab_thumb, tab_info = st.tabs([
                    "🔥 SEO Package",
                    "📋 Copy SEO",
                    "🖼️ Thumbnail",
                    "📄 Transcript & Hook",
                ])

                with tab_seo:
                    if seo:
                        st.markdown(f"**Title:** {seo.get('title', '—')}")
                        st.markdown(
                            f'<div class="hashtag-bar">{seo.get("hashtags_text", "")}</div>',
                            unsafe_allow_html=True,
                        )
                        st.caption("Description")
                        st.write(seo.get("description", ""))
                        st.caption("Search Tags")
                        st.write(seo.get("tags_text", ""))
                    else:
                        st.info("No SEO generated for this clip.")

                with tab_copy:
                    if seo:
                        st.caption("Copy Title")
                        st.code(seo.get("title", ""), language=None)
                        st.caption("Copy Description")
                        st.code(seo.get("description", ""), language=None)
                        st.caption("Copy Search Tags")
                        st.code(seo.get("tags_text", ""), language=None)

                with tab_thumb:
                    thumb_p = Path(clip.get("thumbnail_path", ""))
                    if thumb_p.exists() and thumb_p.is_file():
                        st.image(str(thumb_p), width="stretch")
                        with open(thumb_p, "rb") as tf:
                            st.download_button(
                                f"⬇️ Download Cover JPG ({fmt_mb(thumb_p)})",
                                data=tf,
                                file_name=thumb_p.name,
                                mime="image/jpeg",
                                width="stretch",
                                key=f"{key_prefix}_thumb_{job_id}_{clip['clip_index']}",
                            )
                    else:
                        st.info("No cover thumbnail generated for this clip.")

                with tab_info:
                    st.markdown(f"**🎯 Opening Hook:** {clip.get('opening_hook', '—')}")
                    st.markdown(f"**🧠 Why Selected:** {clip.get('reason', '—')}")
                    if clip.get("transcript"):
                        st.caption("Transcript")
                        st.write(clip["transcript"])


# ---------------------------------------
# FULL-WIDTH CINEMATIC HEADER BANNER
# ---------------------------------------

if BANNER_B64:
    st.markdown(
        f"""
        <div class="banner-frame">
            <img src="data:{BANNER_MIME};base64,{BANNER_B64}" alt="SIGNAL311 STUDIO Banner" />
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.warning("Place your banner image at `C:\\SIGNAL311-Studio\\assets\\header_banner.png` and restart.")

enc_name = SYS_INFO["encoder"].upper()
ffmpeg_pill = f'<span class="pill-ok">● TURBO: {enc_name} (2X)</span>' if SYS_INFO["ffmpeg_ok"] else '<span class="pill-red">● FFMPEG OFFLINE</span>'
gemini_active = bool(SETTINGS.get("use_gemini_api", True) and (SETTINGS.get("gemini_api_key") or "").strip() and SYS_INFO["gemini_sdk_ok"])
gemini_pill = (
    '<span class="pill-gold">● GEMINI HYBRID: ON</span>'
    if gemini_active
    else '<span class="pill-blue">● AI MODE: LOCAL OFFLINE</span>'
)
wm_active_text = (SETTINGS.get("watermark_text") or "signal311").strip() if SETTINGS.get("watermark_enabled", True) else "OFF"
wm_pill = f'<span class="pill-blue">● WATERMARK: {wm_active_text} (BOTTOM-RIGHT)</span>'
if YT_STATUS["connected"]:
    ch_title = YT_STATUS["channel"]["title"] if YT_STATUS["channel"] else "Connected"
    yt_pill = f'<span class="pill-ok">● YOUTUBE: {ch_title} ({SETTINGS.get("youtube_privacy", "unlisted").upper()})</span>'
else:
    yt_pill = '<span class="pill-red">● YOUTUBE: NOT CONNECTED</span>'

st.markdown(
    f"""
    <div class="status-ribbon">
        <div class="ribbon-group">
            {ffmpeg_pill}
            {gemini_pill}
            {wm_pill}
        </div>
        <div class="ribbon-group">
            {yt_pill}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.get("cleanup_notice"):
    st.info(st.session_state.pop("cleanup_notice"))

# ---------------------------------------
# MAIN WORKSPACE TABS DIRECTLY UNDER HEADER
# ---------------------------------------

tab_studio, tab_past, tab_settings = st.tabs([
    "⚡ Automation Dashboard",
    "📂 Past Projects & Local Cleanup",
    "⚙️ Settings & YouTube Channel",
])

# ---------------------------------------
# TAB 1: MAIN AUTOMATION DASHBOARD (MULTI-VIDEO BATCH QUEUE)
# ---------------------------------------

with tab_studio:
    runner = st.session_state.get("pipeline_runner")
    is_running = bool(runner and runner.get("running", False))

    uploads_all = list_videos(str(config.BASE_DIR / "uploads"))
    past_jobs_all = get_cached_jobs()
    total_shorts_made = sum(len(j.get("clips", [])) for j in past_jobs_all)
    total_yt_uploaded = sum(
        sum(1 for c in j.get("clips", []) if c.get("youtube_video_id"))
        for j in past_jobs_all
    )

    s1, s2, s3, s4 = st.columns(4)
    tiles = [
        (s1, "SOURCE VAULT", str(len(uploads_all)), "Videos ready in /uploads"),
        (s2, "SHORTS CREATED", str(total_shorts_made), f"Across {len(past_jobs_all)} project(s)"),
        (s3, "YOUTUBE UPLOADED", str(total_yt_uploaded), f"Privacy: {SETTINGS.get('youtube_privacy', 'unlisted').title()}"),
        (s4, "AI ENGINE", "GEMINI HYBRID" if gemini_active else "LOCAL AI", f"{enc_name} • Batch Queue Ready"),
    ]
    for col, lbl, val, sub in tiles:
        col.markdown(
            f"""
            <div class="stat-tile">
                <div class="stat-label">{lbl}</div>
                <div class="stat-value">{val}</div>
                <div class="stat-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    with st.container(border=True):
        st.markdown('<div class="step-label">01 // DROP OR SELECT VIDEOS (1 OR MULTIPLE BATCH QUEUE)</div>', unsafe_allow_html=True)

        col_drop, col_pick = st.columns([1.3, 1.05], gap="large")

        with col_drop:
            uploaded_files = st.file_uploader(
                "📥 Drag & drop 1 or multiple videos here (MP4, MOV, MKV, AVI, WEBM)",
                type=["mp4", "mov", "mkv", "avi", "webm"],
                accept_multiple_files=True,
                disabled=is_running,
                help="Drag 1, 3, 4, or more videos straight from Windows Explorer to batch-queue them.",
            )

            current_sigs = {(uf.name, uf.size) for uf in (uploaded_files or [])}
            processed_sigs: set[tuple[str, int]] = st.session_state.get("processed_uploads", set()) & current_sigs

            newly_saved: list[Path] = []
            for uf in (uploaded_files or []):
                sig = (uf.name, uf.size)
                if sig in processed_sigs:
                    continue
                dest = config.BASE_DIR / "uploads" / Path(uf.name).name
                with st.spinner(f"Saving `{dest.name}` to `/uploads`..."):
                    uf.seek(0)
                    with open(dest, "wb") as out:
                        shutil.copyfileobj(uf, out, length=1024 * 1024)
                processed_sigs.add(sig)
                newly_saved.append(dest)

            st.session_state["processed_uploads"] = processed_sigs
            if newly_saved:
                list_videos.clear()
                existing_q = list(st.session_state.get("source_video_queue", []))
                for p in newly_saved:
                    if p not in existing_q:
                        existing_q.append(p)
                st.session_state["source_video_queue"] = existing_q
                st.success(f"✅ Dropped & queued {len(newly_saved)} video(s)!")

        uploads = list_videos(str(config.BASE_DIR / "uploads"))

        with col_pick:
            selected_videos: list[Path] = []
            if uploads:
                if "source_video_queue" in st.session_state:
                    st.session_state["source_video_queue"] = [
                        p for p in st.session_state["source_video_queue"] if p in uploads
                    ]
                else:
                    st.session_state["source_video_queue"] = [uploads[0]]

                selected_videos = st.multiselect(
                    "📁 Select 1 or multiple videos to automate in order",
                    options=uploads,
                    format_func=lambda f: f"{f.name} ({fmt_mb(f)})",
                    key="source_video_queue",
                    disabled=is_running,
                )

                if selected_videos:
                    total_q_mb = round(sum(p.stat().st_size for p in selected_videos if p.exists()) / (1024 * 1024), 1)
                    st.markdown(
                        f"""
                        <div class="active-video-pill">
                            <span style="color:#ffe382; font-size:10.5px; letter-spacing:1.4px; font-weight:800;">
                                BATCH QUEUE READY ({len(selected_videos)} VIDEO{'S' if len(selected_videos) > 1 else ''})
                            </span><br>
                            <strong style="color:#ffffff;">{selected_videos[0].name}</strong>
                            {f' <span style="color:#ffe382;">+ {len(selected_videos) - 1} more</span>' if len(selected_videos) > 1 else ''}
                            <span style="color:#8e98ad;"> • Total {total_q_mb} MB</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning("Select at least 1 video above to start automation.")
            else:
                st.info("No videos saved yet. Drag & drop 1 or more videos into the box on the left.")

        st.divider()
        st.markdown('<div class="step-label">02 // SUBTITLES & ONE-CLICK LAUNCH</div>', unsafe_allow_html=True)

        c_style, c_size, c_lang, c_btn = st.columns([1.2, 0.9, 1.1, 1.3], vertical_alignment="bottom")

        style_names = list(config.SUBTITLE_STYLES.keys())
        default_style = SETTINGS.get("subtitle_style", "Viral Yellow Pop")
        style_idx = style_names.index(default_style) if default_style in style_names else 0
        chosen_style = c_style.selectbox("Subtitle Style", style_names, index=style_idx, disabled=is_running)

        size_names = list(config.SUBTITLE_SIZES.keys())
        default_size = SETTINGS.get("subtitle_size", "Medium")
        size_idx = size_names.index(default_size) if default_size in size_names else 1
        chosen_size = c_size.selectbox("Subtitle Size", size_names, index=size_idx, disabled=is_running)

        lang_keys = list(config.LANGUAGE_MODES.keys())
        default_lang = SETTINGS.get("language_mode", "auto")
        lang_idx = lang_keys.index(default_lang) if default_lang in lang_keys else 0
        chosen_lang = c_lang.selectbox(
            "Video Language",
            lang_keys,
            index=lang_idx,
            format_func=lambda k: config.LANGUAGE_MODES[k],
            disabled=is_running,
        )

        # EXACT SAME SPOT: START AUTOMATION swaps to CANCEL AUTOMATION while running
        if is_running:
            cancelling = runner["cancel_event"].is_set()
            if c_btn.button(
                "⏳ CANCELLING..." if cancelling else "🛑 CANCEL AUTOMATION",
                type="secondary",
                width="stretch",
                disabled=cancelling,
                key="cancel_automation_btn",
            ):
                runner["cancel_event"].set()
                runner["status_text"] = "🛑 Cancelling automation & stopping FFmpeg..."
                st.rerun()
        else:
            btn_text = (
                f"🚀 START BATCH ({len(selected_videos)} VIDEOS)"
                if len(selected_videos) > 1
                else "🚀 START AUTOMATION"
            )
            if c_btn.button(
                btn_text,
                type="primary",
                width="stretch",
                disabled=(len(selected_videos) == 0 or not SYS_INFO["ffmpeg_ok"]),
                key="start_automation_btn",
            ):
                if selected_videos:
                    start_background_automation(
                        source_videos=selected_videos,
                        subtitle_style=chosen_style,
                        subtitle_size=chosen_size,
                        language_mode=chosen_lang,
                        settings=SETTINGS,
                        yt_connected=YT_STATUS["connected"],
                        best_encoder=SYS_INFO["encoder"],
                    )
                    st.rerun()

    if st.session_state.get("pipeline_runner") is not None:
        st.write("")
        render_live_pipeline_monitor()

    active_job = st.session_state.get("latest_job")
    if active_job is None and past_jobs_all:
        active_job = past_jobs_all[0]

    if active_job and not is_running:
        st.divider()
        render_results_cards(active_job, key_prefix="studio")

# ---------------------------------------
# TAB 2: PAST PROJECTS & LOCAL CLEANUP
# ---------------------------------------

with tab_past:
    jobs = get_cached_jobs()
    total_mb = round(sum(config.calculate_job_disk_mb(j, include_source=True) for j in jobs), 1)

    top_c1, top_c2 = st.columns([2.4, 1.2], vertical_alignment="center")
    top_c1.markdown(
        f"### 📂 Past Projects ({len(jobs)}) "
        f"<span style='font-size:13px; color:#ffe382; font-family:JetBrains Mono,monospace;'>"
        f"• ~{total_mb} MB LOCAL</span>",
        unsafe_allow_html=True,
    )

    if jobs:
        with top_c2.popover("🧹 Delete All Past Projects (Local Only)", width="stretch"):
            st.markdown("**Clear All Local Project Files**")
            st.warning(
                "Removes all local source videos, raw clips, exported Shorts, subtitles, thumbnails, and SEO files from your PC.\n\n"
                "✅ **Videos already uploaded to YouTube will NOT be deleted.**\n"
                "✅ **Your YouTube login & Studio settings stay untouched.**"
            )
            del_all_sources = st.checkbox(
                "Also delete all source videos in `/uploads`",
                value=True,
                key="del_all_sources_chk",
            )
            if st.button("Confirm Delete All Local Projects", type="primary", width="stretch"):
                summary = config.delete_all_local_projects(delete_sources=del_all_sources)
                st.session_state["latest_job"] = None
                invalidate_data_caches()
                st.session_state["cleanup_notice"] = (
                    f"Cleared {summary['deleted_projects']} project(s) and {summary['deleted_files']} local file(s) "
                    f"({summary['freed_mb']} MB freed). Your YouTube channel videos are completely safe."
                )
                st.rerun()

    if not jobs:
        st.info("No past projects stored locally. Start a new run in **⚡ Automation Dashboard**.")
    else:
        selected_job = st.selectbox(
            "Select Past Project",
            jobs,
            format_func=lambda j: (
                f"{j.get('created_at', '')} — {j.get('source_name', '')} "
                f"({len(j.get('clips', []))} clips • ~{config.calculate_job_disk_mb(j)} MB local)"
            ),
        )
        render_results_cards(selected_job, key_prefix="past")

# ---------------------------------------
# TAB 3: SETTINGS, GEMINI API & YOUTUBE CHANNEL
# ---------------------------------------

with tab_settings:
    st.markdown('<div class="step-label">GEMINI API // HYBRID AI ENGINE</div>', unsafe_allow_html=True)
    with st.container(border=True):
        if not SYS_INFO["gemini_sdk_ok"]:
            st.info("Install the official Google Gen AI SDK: `python -m pip install --upgrade google-genai`")
        g_c1, g_c2 = st.columns([1.8, 1])
        g_key = g_c1.text_input(
            "Gemini API Key (from Google AI Studio — saved locally only)",
            value=SETTINGS.get("gemini_api_key", ""),
            type="password",
            placeholder="AIza...",
        )
        cur_g_model = SETTINGS.get("gemini_model", "gemini-3.5-flash-lite")
        g_idx = config.GEMINI_MODELS.index(cur_g_model) if cur_g_model in config.GEMINI_MODELS else 0
        g_model = g_c2.selectbox("Gemini Model", config.GEMINI_MODELS, index=g_idx)

        gt1, gt2, gt3, gt4 = st.columns([1.1, 1.2, 1, 1], vertical_alignment="center")
        g_enable = gt1.toggle("Enable Gemini Hybrid", value=bool(SETTINGS.get("use_gemini_api", True)))
        g_proof = gt2.toggle("Proofread Subtitles", value=bool(SETTINGS.get("gemini_proofread_subtitles", True)))

        if gt3.button("🔌 Test Key", width="stretch"):
            if GEMINI_MODULE_AVAILABLE:
                ok_g, msg_g = gemini_engine.test_connection(g_key, g_model)
                st.success(msg_g) if ok_g else st.error(msg_g)
            else:
                st.error("gemini_engine.py not found in C:\\SIGNAL311-Studio.")

        if gt4.button("💾 Save Gemini", type="primary", width="stretch"):
            config.save_settings({
                **SETTINGS,
                "gemini_api_key": g_key.strip(),
                "gemini_model": g_model,
                "use_gemini_api": g_enable,
                "gemini_proofread_subtitles": g_proof,
            })
            get_cached_settings.clear()
            st.success("Gemini Hybrid settings saved!")
            st.rerun()

    st.divider()

    if YT_MODULE_AVAILABLE:
        st.markdown('<div class="step-label">YOUTUBE DATA API v3 // OAUTH 2.0</div>', unsafe_allow_html=True)
        with st.container(border=True):
            if not SYS_INFO["yt_libs_ok"]:
                st.info(
                    "Install YouTube libraries when ready for Phase 3: "
                    "`python -m pip install google-api-python-client google-auth-oauthlib google-auth-httplib2`"
                )
            elif YT_STATUS["connected"]:
                ch = YT_STATUS.get("channel") or {}
                st.success(
                    f"✅ Connected to YouTube Channel: **{ch.get('title', 'Authenticated Account')}** "
                    f"(`{ch.get('channel_id', 'ID verified')}`)"
                )
                c_ref, c_disc = st.columns(2)
                if c_ref.button("🔄 Verify Connection", width="stretch"):
                    get_cached_youtube_status.clear()
                    st.rerun()
                if c_disc.button("🔌 Disconnect Channel", width="stretch"):
                    youtube_uploader.disconnect_channel()
                    get_cached_youtube_status.clear()
                    st.rerun()
            else:
                secret_path = youtube_uploader.find_client_secret_file()
                if secret_path:
                    st.success(f"✅ OAuth client file found: `{secret_path.name}`")
                else:
                    st.warning("Upload your Google OAuth `client_secret.json` file below.")

                secret_upload = st.file_uploader("Upload Google OAuth client_secret.json", type=["json"])
                if secret_upload is not None:
                    ok_s, msg_s = youtube_uploader.save_client_secret_bytes(secret_upload.getvalue())
                    if ok_s:
                        st.success(msg_s)
                        secret_path = youtube_uploader.find_client_secret_file()
                    else:
                        st.error(msg_s)
                if st.button(
                    "🔗 Connect YouTube Channel (Opens Google Login)",
                    type="primary",
                    width="stretch",
                    disabled=(secret_path is None),
                ):
                    with st.spinner("Waiting for Google OAuth sign-in in your browser..."):
                        ok_auth, auth_msg, _ = youtube_uploader.connect_channel()
                    get_cached_youtube_status.clear()
                    if ok_auth:
                        st.success(auth_msg)
                        st.rerun()
                    else:
                        st.error(auth_msg)
        st.divider()

    st.markdown('<div class="step-label">PERMANENT STUDIO DEFAULTS & WATERMARK</div>', unsafe_allow_html=True)

    with st.form("studio_settings_form"):
        c1, c2, c3 = st.columns(3)
        style_names = list(config.SUBTITLE_STYLES.keys())
        size_names = list(config.SUBTITLE_SIZES.keys())
        lang_keys = list(config.LANGUAGE_MODES.keys())

        def_style = c1.selectbox("Default Subtitle Style", style_names, index=style_names.index(SETTINGS["subtitle_style"]))
        def_size = c2.selectbox("Default Subtitle Size", size_names, index=size_names.index(SETTINGS["subtitle_size"]))
        def_lang = c3.selectbox(
            "Default Language Mode",
            lang_keys,
            index=lang_keys.index(SETTINGS.get("language_mode", "auto")),
            format_func=lambda k: config.LANGUAGE_MODES[k],
        )

        c4, c5, c6 = st.columns(3)
        min_dur = c4.number_input("Min Clip Duration (sec)", 15.0, 55.0, float(SETTINGS["min_clip_duration"]), 1.0)
        max_dur = c5.number_input("Max Clip Duration (sec)", 20.0, 60.0, float(SETTINGS["max_clip_duration"]), 1.0)
        max_clips = c6.number_input("Max Clips (0 = Auto Max Quality)", 0, 50, int(SETTINGS["max_clips"]), 1)

        w1, w2 = st.columns([1, 1.5], vertical_alignment="bottom")
        wm_enabled = w1.toggle("Bottom-Right Logo Watermark", value=bool(SETTINGS.get("watermark_enabled", True)))
        wm_text_val = w2.text_input("Watermark Text (Bottom-Right)", value=SETTINGS.get("watermark_text", "signal311"))

        y1, y2 = st.columns(2)
        priv_idx = config.YOUTUBE_PRIVACY_OPTIONS.index(SETTINGS.get("youtube_privacy", "unlisted"))
        yt_privacy = y1.selectbox(
            "Default YouTube Privacy (Unlisted Recommended)",
            config.YOUTUBE_PRIVACY_OPTIONS,
            index=priv_idx,
        )
        cat_keys = list(config.YOUTUBE_CATEGORIES.keys())
        cur_cat = str(SETTINGS.get("youtube_category", "24"))
        cat_idx = cat_keys.index(cur_cat) if cur_cat in cat_keys else 0
        yt_category = y2.selectbox(
            "Default YouTube Category",
            cat_keys,
            index=cat_idx,
            format_func=lambda k: f"{k} — {config.YOUTUBE_CATEGORIES[k]}",
        )

        c7, c8 = st.columns(2)
        whisper_models = getattr(config, "WHISPER_MODELS", ["tiny", "base", "small", "medium", "large-v3-turbo"])
        cur_model = SETTINGS.get("whisper_model", "small")
        w_model = c7.selectbox(
            "Faster-Whisper Model (large-v3-turbo = best Hindi & Hinglish)",
            whisper_models,
            index=whisper_models.index(cur_model) if cur_model in whisper_models else 2,
        )
        presets = ["ultrafast", "veryfast", "fast", "medium"]
        cur_preset = SETTINGS.get("ffmpeg_preset", "ultrafast")
        ff_preset = c8.selectbox(
            "FFmpeg Encoding Preset (ultrafast = fastest clipping)",
            presets,
            index=presets.index(cur_preset) if cur_preset in presets else 0,
        )

        t1, t2, t3 = st.columns(3)
        auto_sub = t1.toggle("Automatic Subtitles", value=bool(SETTINGS.get("auto_subtitles", True)))
        auto_seo = t2.toggle("Automatic SEO", value=bool(SETTINGS.get("auto_seo", True)))
        auto_up = t3.toggle("Automatic YouTube Upload", value=bool(SETTINGS.get("auto_upload", True)))

        if st.form_submit_button("💾 Save Permanent Defaults", type="primary"):
            if max_dur < min_dur:
                st.error("Max clip duration must be greater than or equal to min clip duration.")
            else:
                config.save_settings(
                    {
                        **SETTINGS,
                        "subtitle_style": def_style,
                        "subtitle_size": def_size,
                        "language_mode": def_lang,
                        "min_clip_duration": min_dur,
                        "max_clip_duration": max_dur,
                        "max_clips": int(max_clips),
                        "watermark_enabled": wm_enabled,
                        "watermark_text": wm_text_val.strip() or "signal311",
                        "youtube_privacy": yt_privacy,
                        "youtube_category": yt_category,
                        "whisper_model": w_model,
                        "ffmpeg_preset": ff_preset,
                        "auto_subtitles": auto_sub,
                        "auto_seo": auto_seo,
                        "auto_upload": auto_up,
                    }
                )
                get_cached_settings.clear()
                st.success("Permanent defaults saved!")
                st.rerun()

    st.divider()
    st.caption(
        f"Python `{sys.version.split()[0]}` • FFmpeg `{'Operational' if SYS_INFO['ffmpeg_ok'] else 'Missing'}` "
        f"• Turbo Encoder `{SYS_INFO['encoder'].upper()}` • Hindi Font `{SYS_INFO['hindi_font']}`"
    )