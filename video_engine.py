import json
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import av
import numpy as np

try:
    import cv2

    OPENCV_AVAILABLE = True
    _FACE_CASCADE = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
except Exception:
    cv2 = None
    OPENCV_AVAILABLE = False
    _FACE_CASCADE = None


def check_ffmpeg() -> bool:
    try:
        res = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=5)
        return res.returncode == 0
    except Exception:
        return False


def detect_best_video_encoder() -> str:
    """
    Auto-detect the fastest working H.264 encoder on this Windows PC.
    Tests NVIDIA NVENC, Intel QuickSync, and AMD AMF with a 0.1s dummy frame;
    falls back cleanly to CPU libx264 if none are supported.
    """
    for encoder in ("h264_nvenc", "h264_qsv", "h264_amf"):
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-f", "lavfi",
            "-i", "color=c=black:s=256x256:d=0.1:r=30",
            "-c:v", encoder,
            "-f", "null",
            "-",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            if res.returncode == 0:
                return encoder
        except Exception:
            continue
    return "libx264"


def _build_video_encoder_args(encoder: str, preset: str) -> list[str]:
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "24"]
    if encoder == "h264_qsv":
        return ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "24"]
    if encoder == "h264_amf":
        return ["-c:v", "h264_amf", "-quality", "speed", "-rc", "cqp", "-qp_i", "24", "-qp_p", "24"]
    return ["-c:v", "libx264", "-preset", preset, "-crf", "24", "-threads", "0"]


def probe_video(video_path: str | Path) -> dict[str, Any]:
    """UTF-8-safe ffprobe inspection with automatic PyAV fallback."""
    video_path = Path(video_path)
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )

    if res.returncode == 0 and res.stdout and res.stdout.strip():
        try:
            data = json.loads(res.stdout)
            streams = data.get("streams", [])
            v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
            a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

            if v_stream:
                width = int(v_stream.get("width", 1920))
                height = int(v_stream.get("height", 1080))
                duration = float(data.get("format", {}).get("duration") or v_stream.get("duration") or 0.0)

                fps = 30.0
                r_fps = v_stream.get("r_frame_rate", "30/1")
                if "/" in r_fps:
                    num, den = r_fps.split("/", 1)
                    if float(den) > 0:
                        fps = round(float(num) / float(den), 2)

                return {
                    "width": width,
                    "height": height,
                    "duration": round(duration, 2),
                    "fps": fps,
                    "has_audio": a_stream is not None,
                }
        except Exception:
            pass

    with av.open(str(video_path)) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        a_streams = [s for s in container.streams if s.type == "audio"]
        if not v_streams:
            raise RuntimeError(f"No video stream found in {video_path.name}")

        vs = v_streams[0]
        width = int(vs.width or 1920)
        height = int(vs.height or 1080)
        duration = float(container.duration / av.time_base) if container.duration else 0.0
        fps = round(float(vs.average_rate), 2) if vs.average_rate else 30.0

        return {
            "width": width,
            "height": height,
            "duration": round(duration, 2),
            "fps": fps,
            "has_audio": len(a_streams) > 0,
        }


def detect_smart_crop(
    video_path: str | Path,
    start_sec: float,
    end_sec: float,
    src_w: int,
    src_h: int,
) -> dict[str, Any]:
    """Fast 3-sample face/saliency 9:16 crop detector."""
    target_ratio = 9.0 / 16.0
    src_ratio = src_w / max(1, src_h)

    if src_ratio <= target_ratio + 0.04:
        return {
            "mode": "vertical_native",
            "crop_w": src_w - (src_w % 2),
            "crop_h": src_h - (src_h % 2),
            "crop_x": 0,
            "crop_y": 0,
            "face_low": False,
        }

    crop_h = src_h - (src_h % 2)
    crop_w = int(round(crop_h * target_ratio))
    crop_w = min(src_w, crop_w - (crop_w % 2))
    max_x = max(0, src_w - crop_w)
    default_x = max_x // 2

    sample_times = np.linspace(start_sec + 1.0, max(start_sec + 1.0, end_sec - 1.0), num=3)
    face_centers_x: list[float] = []
    face_centers_y: list[float] = []
    saliency_centers_x: list[float] = []

    try:
        with av.open(str(video_path)) as container:
            stream = next(s for s in container.streams if s.type == "video")
            stream.thread_type = "AUTO"
            time_base = float(stream.time_base)

            for ts in sample_times:
                try:
                    container.seek(int(ts / time_base), stream=stream, any_frame=False, backward=True)
                    frame = next(container.decode(video=0))
                    gray = frame.to_ndarray(format="gray")
                except Exception:
                    continue

                if OPENCV_AVAILABLE and _FACE_CASCADE is not None and not _FACE_CASCADE.empty():
                    scale = 360.0 / max(1, gray.shape[1]) if gray.shape[1] > 360 else 1.0
                    small = cv2.resize(gray, (0, 0), fx=scale, fy=scale) if scale < 1.0 else gray
                    faces = _FACE_CASCADE.detectMultiScale(
                        small,
                        scaleFactor=1.2,
                        minNeighbors=4,
                        minSize=(28, 28),
                    )
                    if len(faces) > 0:
                        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                        face_centers_x.append((fx + fw / 2.0) / scale)
                        face_centers_y.append(((fy + fh / 2.0) / scale) / max(1, src_h))
                        continue

                gx = np.abs(np.diff(gray[::4, ::4].astype(np.float32), axis=1))
                col_energy = np.mean(gx, axis=0)
                total_e = float(np.sum(col_energy))
                if total_e > 1e-3:
                    xs = np.arange(len(col_energy), dtype=np.float32) * 4.0
                    saliency_centers_x.append(float(np.sum(xs * col_energy) / total_e))
    except Exception:
        pass

    if face_centers_x:
        center_x = float(np.median(face_centers_x))
        face_low = float(np.median(face_centers_y)) > 0.62 if face_centers_y else False
        crop_x = int(np.clip(round(center_x - crop_w / 2.0), 0, max_x))
        mode = "face_tracked"
    elif saliency_centers_x:
        sal_x = float(np.median(saliency_centers_x))
        blended_x = 0.60 * sal_x + 0.40 * (src_w / 2.0)
        crop_x = int(np.clip(round(blended_x - crop_w / 2.0), 0, max_x))
        face_low = False
        mode = "subject_saliency"
    else:
        crop_x = default_x
        face_low = False
        mode = "center_crop"

    crop_x = crop_x - (crop_x % 2)
    return {
        "mode": mode,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "crop_x": crop_x,
        "crop_y": 0,
        "face_low": face_low,
    }


def _run_cancellable_ffmpeg(
    cmd: list[str],
    cwd: str | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[bool, bool, str]:
    """
    Run FFmpeg writing stderr to a temporary file instead of PIPE.
    Eliminates Windows pipe-buffer deadlocks while keeping instant cancel.
    """
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as err_file:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.DEVNULL,
            stderr=err_file,
        )

        while proc.poll() is None:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return False, True, "Cancelled by user."
            try:
                proc.wait(timeout=0.15)
            except subprocess.TimeoutExpired:
                pass

        err_file.seek(0)
        stderr_text = err_file.read()
        return proc.returncode == 0, False, stderr_text[-1500:]


def render_vertical_short_fast(
    source_video: str | Path,
    output_path: str | Path,
    start_sec: float,
    end_sec: float,
    crop_info: dict[str, Any],
    has_audio: bool = True,
    ass_file_path: Path | None = None,
    target_w: int = 1080,
    target_h: int = 1920,
    preset: str = "ultrafast",
    encoder: str = "libx264",
    source_fps: float = 30.0,
    watermark_text: str = "signal311",
    cancel_event: threading.Event | None = None,
) -> tuple[bool, bool, str]:
    """
    SINGLE-PASS HIGH-SPEED RENDER:
    - Zero pipe deadlock (stderr goes to temp file).
    - Uses hardware GPU/iGPU encoder when available (auto-falls back to libx264).
    - Caps 60fps sources to 30fps for 2x faster Shorts rendering.
    - Burns ASS subtitles + luxury bottom-right Cinema Gold & Obsidian watermark in ONE pass.
    """
    source_video = Path(source_video).resolve()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    base_dir = output_path.parent.parent
    subtitles_dir = base_dir / "subtitles"
    subtitles_dir.mkdir(parents=True, exist_ok=True)
    fonts_dir = base_dir / "assets" / "fonts"

    duration = max(1.0, round(end_sec - start_sec, 3))
    temp_out = output_path.parent / f"__tmp_{output_path.name}"

    if crop_info.get("mode") == "vertical_native":
        vf_parts = [
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=fast_bilinear",
            f"crop={target_w}:{target_h}",
        ]
    else:
        cw = crop_info["crop_w"]
        ch = crop_info["crop_h"]
        cx = crop_info["crop_x"]
        cy = crop_info["crop_y"]
        vf_parts = [
            f"crop={cw}:{ch}:{cx}:{cy}",
            f"scale={target_w}:{target_h}:flags=fast_bilinear",
        ]

    cwd = str(subtitles_dir.resolve())

    if ass_file_path is not None and ass_file_path.exists():
        if fonts_dir.exists():
            vf_parts.append(f"ass='{ass_file_path.name}':fontsdir='../assets/fonts'")
        else:
            vf_parts.append(f"ass='{ass_file_path.name}'")

    # Unique Broadcast-Style Cinema Gold & Obsidian Watermark (Bottom-Right)
    wm_clean = (watermark_text or "").strip()
    if wm_clean:
        wm_safe = wm_clean.upper().replace("\\", "").replace(":", "\\:").replace("'", "")
        bundled_font = fonts_dir / "Poppins-ExtraBold.ttf"
        if bundled_font.exists():
            font_arg = "fontfile='../assets/fonts/Poppins-ExtraBold.ttf':"
        else:
            font_arg = "font='Arial':"

        # Layer 1: Champagne Gold brand text inside frosted Obsidian pill
        vf_parts.append(
            f"drawtext={font_arg}text='  {wm_safe}  ':"
            f"fontcolor=0xFFE382@0.96:fontsize=36:"
            f"borderw=2:bordercolor=0x050608@0.92:"
            f"x=w-tw-38:y=h-th-108:"
            f"box=1:boxcolor=0x050608@0.72:boxborderw=14:"
            f"shadowcolor=0x000000@0.85:shadowx=3:shadowy=3"
        )
        # Layer 2: Sleek metallic gold accent bar flush under the right edge
        vf_parts.append(
            "drawbox=x=iw-134:y=ih-92:w=96:h=4:color=0xE6B422@0.94:t=fill"
        )
        # Layer 3: Spaced-out crisp white STUDIO micro-tag right-aligned underneath
        vf_parts.append(
            f"drawtext={font_arg}text='S T U D I O':"
            f"fontcolor=0xFFFFFF@0.82:fontsize=16:"
            f"x=w-tw-42:y=h-th-64:"
            f"shadowcolor=0x000000@0.90:shadowx=2:shadowy=2"
        )

    encoders_to_try = [encoder] if encoder == "libx264" else [encoder, "libx264"]
    last_err = ""

    for active_enc in encoders_to_try:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-ss", f"{start_sec:.3f}",
            "-i", str(source_video),
            "-t", f"{duration:.3f}",
            "-vf", ",".join(vf_parts),
        ]

        if source_fps > 35.0:
            cmd += ["-r", "30"]

        cmd += _build_video_encoder_args(active_enc, preset)
        cmd += ["-pix_fmt", "yuv420p"]

        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "128k", "-ar", "44100"]
        else:
            cmd += ["-an"]

        cmd += ["-movflags", "+faststart", str(temp_out)]

        ok, cancelled, err = _run_cancellable_ffmpeg(cmd, cwd=cwd, cancel_event=cancel_event)

        if cancelled:
            temp_out.unlink(missing_ok=True)
            return False, True, "Cancelled by user."

        if ok and temp_out.exists() and temp_out.stat().st_size >= 1024:
            temp_out.replace(output_path)
            return True, False, active_enc

        temp_out.unlink(missing_ok=True)
        last_err = err

    return False, False, last_err or "FFmpeg single-pass render failed."


def render_vertical_clip(
    source_video: str | Path,
    output_path: str | Path,
    start_sec: float,
    end_sec: float,
    crop_info: dict[str, Any],
    has_audio: bool = True,
    target_w: int = 1080,
    target_h: int = 1920,
    preset: str = "ultrafast",
    watermark_text: str = "signal311",
    cancel_event: threading.Event | None = None,
) -> tuple[bool, str]:
    ok, _, msg = render_vertical_short_fast(
        source_video=source_video,
        output_path=output_path,
        start_sec=start_sec,
        end_sec=end_sec,
        crop_info=crop_info,
        has_audio=has_audio,
        ass_file_path=None,
        target_w=target_w,
        target_h=target_h,
        preset=preset,
        watermark_text=watermark_text,
        cancel_event=cancel_event,
    )
    return ok, msg

def extract_best_thumbnail(
    video_path: str | Path,
    output_path: str | Path,
    num_samples: int = 6,
) -> bool:
    """
    Scan evenly spaced frames from a rendered Short, score them for sharpness,
    exposure, and face presence, and save the sharpest frame as a JPEG cover image.
    """
    from PIL import Image

    video_path = Path(video_path)
    output_path = Path(output_path)
    if not video_path.exists():
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_rgb: np.ndarray | None = None

    try:
        with av.open(str(video_path)) as container:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                return False

            stream = v_streams[0]
            stream.thread_type = "AUTO"
            time_base = float(stream.time_base)
            duration = float(container.duration / av.time_base) if container.duration else 10.0
            start_t = min(1.0, duration * 0.10)
            end_t = max(start_t + 0.5, duration * 0.85)
            sample_times = np.linspace(start_t, end_t, num=num_samples)

            for ts in sample_times:
                try:
                    container.seek(int(ts / time_base), stream=stream, any_frame=False, backward=True)
                    frame = next(container.decode(video=0))
                    rgb = frame.to_ndarray(format="rgb24")
                    gray = frame.to_ndarray(format="gray")
                except Exception:
                    continue

                # 1. Sharpness score (fast gradient energy on downsampled frame)
                small_g = gray[::4, ::4].astype(np.float32)
                gx = np.abs(np.diff(small_g, axis=1))
                gy = np.abs(np.diff(small_g, axis=0))
                sharpness = float(np.mean(gx) + np.mean(gy))

                # 2. Exposure score (penalize overly dark or blown-out frames)
                mean_luma = float(np.mean(small_g))
                exposure_bonus = 1.0 - min(1.0, abs(mean_luma - 128.0) / 128.0)

                # 3. Face presence bonus (if OpenCV is available)
                face_bonus = 0.0
                if OPENCV_AVAILABLE and _FACE_CASCADE is not None and not _FACE_CASCADE.empty():
                    scale = 320.0 / max(1, gray.shape[1]) if gray.shape[1] > 320 else 1.0
                    small_cv = cv2.resize(gray, (0, 0), fx=scale, fy=scale) if scale < 1.0 else gray
                    faces = _FACE_CASCADE.detectMultiScale(
                        small_cv,
                        scaleFactor=1.2,
                        minNeighbors=4,
                        minSize=(28, 28),
                    )
                    if len(faces) > 0:
                        face_bonus = 12.0

                score = sharpness + (exposure_bonus * 8.0) + face_bonus
                if score > best_score:
                    best_score = score
                    best_rgb = rgb

        if best_rgb is None:
            return False

        Image.fromarray(best_rgb).save(str(output_path), format="JPEG", quality=92, optimize=True)
        return output_path.exists() and output_path.stat().st_size > 1024
    except Exception:
        return False