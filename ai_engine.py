import os
import subprocess
import threading
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np
from faster_whisper import WhisperModel

_model_cache: dict[tuple[str, str, str], WhisperModel] = {}

HINDI_INITIAL_PROMPT = "यह एक हिंदी वीडियो है। कृपया साफ और सही देवनागरी हिंदी में लिखें।"


def detect_compute_backend() -> tuple[str, str]:
    """Use CPU int8 by default; auto-enable CUDA only when a compatible GPU is present."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def load_model(
    model_size: str = "small",
    device: str | None = None,
    compute_type: str | None = None,
) -> WhisperModel:
    """Load and cache WhisperModel keyed by (model_size, device, compute_type)."""
    if device is None or compute_type is None:
        auto_device, auto_compute = detect_compute_backend()
        device = device or auto_device
        compute_type = compute_type or auto_compute

    key = (model_size, device, compute_type)
    if key not in _model_cache:
        try:
            _model_cache[key] = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                cpu_threads=max(1, os.cpu_count() or 4),
            )
        except Exception:
            fallback_key = (model_size, "cpu", "int8")
            if fallback_key not in _model_cache:
                _model_cache[fallback_key] = WhisperModel(
                    model_size,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=max(1, os.cpu_count() or 4),
                )
            return _model_cache[fallback_key]

    return _model_cache[key]


def extract_audio_wav(
    video_path: str | Path,
    wav_path: str | Path,
    cancel_event: threading.Event | None = None,
) -> bool:
    """Extract 16kHz mono PCM WAV with zero pipe deadlock and instant cancel support."""
    video_path = Path(video_path)
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while proc.poll() is None:
        if cancel_event and cancel_event.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
            wav_path.unlink(missing_ok=True)
            return False
        try:
            proc.wait(timeout=0.15)
        except subprocess.TimeoutExpired:
            pass

    return proc.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 100


def compute_audio_energy(wav_path: str | Path, window_sec: float = 0.5) -> dict[str, Any]:
    """Compute normalized RMS audio energy and silence mask across the WAV track."""
    wav_path = Path(wav_path)
    if not wav_path.exists():
        return {"window_sec": window_sec, "rms": [], "silence_mask": []}

    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if not raw_bytes:
        return {"window_sec": window_sec, "rms": [], "silence_mask": []}

    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    step = max(1, int(sample_rate * window_sec))
    n_windows = max(1, len(samples) // step)
    trimmed = samples[: n_windows * step].reshape(n_windows, step)

    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    p95 = float(np.percentile(rms, 95)) if len(rms) > 0 else 0.0
    scale = p95 if p95 > 1e-6 else 1.0
    norm_rms = np.clip(rms / scale, 0.0, 1.5)

    silence_threshold = max(0.015, float(np.percentile(rms, 20)) * 0.85)
    silence_mask = (rms < silence_threshold).tolist()

    return {
        "window_sec": window_sec,
        "rms": norm_rms.tolist(),
        "silence_mask": silence_mask,
    }


def _collect_segments(
    segments_gen,
    total_duration: float,
    progress_callback: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Consume Whisper segments with matra merging and instant cancellation."""
    results: list[dict[str, Any]] = []
    all_words: list[dict[str, Any]] = []

    for segment in segments_gen:
        if cancel_event and cancel_event.is_set():
            break

        text = segment.text.strip()
        if not text:
            continue

        seg_words: list[dict[str, Any]] = []
        if getattr(segment, "words", None):
            for w in segment.words:
                raw_w = w.word or ""
                clean_w = raw_w.strip()
                if not clean_w:
                    continue

                w_start = round(float(w.start), 3)
                w_end = round(float(w.end), 3)
                starts_new_word = raw_w.startswith((" ", "\t", "\n"))

                if seg_words and not starts_new_word:
                    seg_words[-1]["word"] += clean_w
                    seg_words[-1]["end"] = max(seg_words[-1]["end"], w_end)
                else:
                    seg_words.append(
                        {
                            "start": w_start,
                            "end": max(w_end, round(w_start + 0.05, 3)),
                            "word": clean_w,
                            "probability": round(float(getattr(w, "probability", 1.0)), 3),
                        }
                    )

        all_words.extend(seg_words)
        results.append(
            {
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "text": text,
                "words": seg_words,
            }
        )

        if progress_callback and total_duration > 0:
            pct = min(1.0, float(segment.end) / total_duration)
            progress_callback(pct, f"Transcribed {int(segment.end)}s / {int(total_duration)}s")

    return results, all_words


def transcribe_video(
    video_or_audio_path: str | Path,
    model_size: str = "small",
    language_mode: str = "auto",
    progress_callback: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """
    Fast CPU-optimized transcription with beam_size=1, condition_on_previous_text=False,
    Hindi Devanagari enforcement, and instant cancellation support.
    """
    media_path = Path(video_or_audio_path)
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")

    model = load_model(model_size=model_size)

    forced_lang = None if language_mode == "auto" else language_mode
    prompt = HINDI_INITIAL_PROMPT if forced_lang == "hi" else None

    segments_gen, info = model.transcribe(
        str(media_path),
        language=forced_lang,
        task="transcribe",
        initial_prompt=prompt,
        beam_size=1,
        best_of=1,
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        word_timestamps=True,
    )

    detected_lang = (getattr(info, "language", "unknown") or "unknown").lower()
    lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
    total_duration = float(getattr(info, "duration", 0.0) or 0.0)

    if language_mode == "auto" and detected_lang in {"hi", "ur"}:
        detected_lang = "hi"
        segments_gen, info = model.transcribe(
            str(media_path),
            language="hi",
            task="transcribe",
            initial_prompt=HINDI_INITIAL_PROMPT,
            beam_size=1,
            best_of=1,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            word_timestamps=True,
        )
        total_duration = float(getattr(info, "duration", total_duration) or total_duration)

    results, all_words = _collect_segments(
        segments_gen, total_duration, progress_callback, cancel_event
    )

    if not results and total_duration > 2.0 and not (cancel_event and cancel_event.is_set()):
        retry_lang = "hi" if detected_lang == "hi" else forced_lang
        retry_prompt = HINDI_INITIAL_PROMPT if retry_lang == "hi" else None
        segments_gen, info = model.transcribe(
            str(media_path),
            language=retry_lang,
            task="transcribe",
            initial_prompt=retry_prompt,
            beam_size=1,
            best_of=1,
            condition_on_previous_text=False,
            vad_filter=False,
            word_timestamps=True,
        )
        if not retry_lang:
            detected_lang = (getattr(info, "language", detected_lang) or detected_lang).lower()
            if detected_lang == "ur":
                detected_lang = "hi"
                segments_gen, info = model.transcribe(
                    str(media_path),
                    language="hi",
                    task="transcribe",
                    initial_prompt=HINDI_INITIAL_PROMPT,
                    beam_size=1,
                    best_of=1,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    word_timestamps=True,
                )
        results, all_words = _collect_segments(
            segments_gen, total_duration, progress_callback, cancel_event
        )

    return {
        "language": detected_lang,
        "language_probability": round(lang_prob, 3),
        "duration": round(total_duration, 2),
        "segments": results,
        "words": all_words,
    }


def slice_transcript(
    transcription: dict[str, Any],
    start_sec: float,
    end_sec: float,
) -> dict[str, Any]:
    clip_duration = max(0.1, end_sec - start_sec)
    clip_segments: list[dict[str, Any]] = []
    clip_words: list[dict[str, Any]] = []

    for seg in transcription.get("segments", []):
        if seg["end"] <= start_sec + 0.05 or seg["start"] >= end_sec - 0.05:
            continue

        local_start = max(0.0, round(seg["start"] - start_sec, 3))
        local_end = min(clip_duration, round(seg["end"] - start_sec, 3))
        if local_end <= local_start:
            continue

        seg_local_words: list[dict[str, Any]] = []
        for w in seg.get("words", []):
            if w["end"] <= start_sec + 0.02 or w["start"] >= end_sec - 0.02:
                continue
            ws = max(0.0, round(w["start"] - start_sec, 3))
            we = min(clip_duration, round(w["end"] - start_sec, 3))
            if we <= ws:
                we = min(clip_duration, round(ws + 0.08, 3))
            w_item = {"start": ws, "end": we, "word": w["word"]}
            seg_local_words.append(w_item)
            clip_words.append(w_item)

        seg_text = " ".join(w["word"] for w in seg_local_words).strip() if seg_local_words else seg["text"]
        clip_segments.append(
            {
                "start": local_start,
                "end": local_end,
                "text": seg_text,
                "words": seg_local_words,
            }
        )

    return {
        "language": transcription.get("language", "unknown"),
        "text": " ".join(s["text"] for s in clip_segments).strip(),
        "segments": clip_segments,
        "words": clip_words,
    }


def save_srt(transcription: dict[str, Any], output_path: str | Path) -> None:
    def _ts(seconds: float) -> str:
        ms = max(0, round(seconds * 1000))
        hours, rem = divmod(ms, 3_600_000)
        minutes, rem = divmod(rem, 60_000)
        secs, millis = divmod(rem, 1000)
        return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"

    lines = [
        f"{idx}\n{_ts(seg['start'])} --> {_ts(seg['end'])}\n{seg['text']}\n"
        for idx, seg in enumerate(transcription.get("segments", []), start=1)
    ]
    Path(output_path).write_text("\n".join(lines), encoding="utf-8-sig")