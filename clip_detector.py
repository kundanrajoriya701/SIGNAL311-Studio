import re
import threading
from pathlib import Path
from typing import Any, Callable

import av
import numpy as np

MULTILINGUAL_WORD_RE = re.compile(r"[\u0900-\u0963\u0971-\u097F]+|[A-Za-z0-9']+")

HOOK_PHRASES = {
    "wait", "stop", "listen", "look at", "no way", "oh my god", "omg",
    "unbelievable", "crazy", "insane", "never", "secret", "truth",
    "actually", "literally", "mistake", "problem", "shocking", "wtf",
    "seriously", "guess what", "here is why", "heres why", "you wont believe",
    "you won't believe", "watch this", "biggest", "worst", "best part",
    "funny", "hilarious", "plot twist", "suddenly", "boom", "bro",
    "hold on", "what happened", "why", "how", "imagine", "remember",
    "finally", "warning", "real reason", "nobody", "everyone", "secretly",
    "रुको", "सुनो", "देखो", "अरे", "भाई", "दोस्तों", "सच", "कमाल",
    "खतरनाक", "हैरान", "गजब", "आखिर", "क्यों", "कैसे", "क्या हुआ",
    "असली", "सीक्रेट", "राज", "धोखा", "विश्वास", "मजा", "मजेदार",
    "अचानक", "ध्यान", "गलती", "सबसे बड़ा", "यकीन", "चौंक", "बवाल",
}

EMOTION_WORDS = {
    "laugh", "laughing", "crying", "screaming", "shocked", "scared",
    "amazing", "awesome", "terrible", "horrible", "insane", "wild",
    "genius", "stupid", "disaster", "epic", "brutal", "impossible",
    "favorite", "hate", "love", "obsessed", "terrifying", "hilarious",
    "mindblown", "surprised", "unexpected", "unfair", "legendary",
    "हँसी", "हंसी", "रोना", "डर", "प्यार", "गुस्सा", "शानदार", "जबरदस्त",
    "बेहतरीन", "खतरनाक", "पागल", "अजीब", "चमत्कार", "तबाही", "धमाका",
    "मुश्किल", "आसान", "जीत", "हार", "दिल", "जिंदगी", "ज़िंदगी",
}

WEAK_OPENERS = (
    "and ", "but ", "so ", "because ", "or ", "yeah ", "um ", "uh ",
    "like ", "also ", "anyway ", "well ",
    "और ", "लेकिन ", "तो ", "क्योंकि ", "मतलब ", "वैसे ",
)

SENTENCE_ENDINGS = (".", "!", "?", "।", "॥")


def detect_scene_changes(
    video_path: str | Path,
    total_duration: float,
    progress_callback: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """
    Ultra-fast keyframe-only visual scene-change detector using PyAV.
    Skips non-keyframes at the C decoder level (10x-20x faster on CPU).
    """
    video_path = Path(video_path)
    sample_interval = 1.5 if total_duration <= 900 else 2.5
    timestamps: list[float] = []
    diffs: list[float] = []

    try:
        with av.open(str(video_path)) as container:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                return {"interval": sample_interval, "timestamps": [], "scores": []}

            stream = v_streams[0]
            stream.thread_type = "AUTO"
            # Decode ONLY keyframes — skips ~95% of frames for huge speedup
            stream.codec_context.skip_frame = "NONKEY"
            time_base = float(stream.time_base)

            next_target = 0.0
            prev_small = None

            for frame in container.decode(video=0):
                if cancel_event and cancel_event.is_set():
                    break
                if frame.pts is None:
                    continue
                t = frame.pts * time_base
                if t < next_target:
                    continue

                img = frame.to_ndarray(format="gray")
                step_y = max(1, img.shape[0] // 32)
                step_x = max(1, img.shape[1] // 48)
                small = img[::step_y, ::step_x].astype(np.float32)

                if prev_small is not None and prev_small.shape == small.shape:
                    diff = float(np.mean(np.abs(small - prev_small)) / 255.0)
                    timestamps.append(round(t, 2))
                    diffs.append(diff)

                prev_small = small
                next_target = t + sample_interval

                if progress_callback and total_duration > 0:
                    progress_callback(
                        min(1.0, t / total_duration),
                        f"Scanning scenes: {int(t)}s / {int(total_duration)}s",
                    )
    except Exception:
        return {"interval": sample_interval, "timestamps": [], "scores": []}

    if not diffs:
        return {"interval": sample_interval, "timestamps": [], "scores": []}

    arr = np.array(diffs, dtype=np.float32)
    p95 = float(np.percentile(arr, 95))
    norm = np.clip(arr / (p95 if p95 > 1e-5 else 1.0), 0.0, 1.5)
    return {
        "interval": sample_interval,
        "timestamps": timestamps,
        "scores": norm.tolist(),
    }


def _window_slice_avg(values: list[float], step: float, start: float, end: float) -> tuple[float, float, float]:
    if not values or step <= 0:
        return 0.0, 0.0, 0.0
    i0 = max(0, int(start / step))
    i1 = min(len(values), max(i0 + 1, int(end / step)))
    chunk = np.array(values[i0:i1], dtype=np.float32)
    if len(chunk) == 0:
        return 0.0, 0.0, 0.0
    return float(np.mean(chunk)), float(np.max(chunk)), float(np.std(chunk))


def _scene_score_in_window(scene_data: dict[str, Any], start: float, end: float) -> float:
    ts = scene_data.get("timestamps", [])
    scores = scene_data.get("scores", [])
    if not ts:
        return 0.4
    in_win = [s for t, s in zip(ts, scores) if start <= t <= end]
    if not in_win:
        return 0.35
    arr = np.array(in_win, dtype=np.float32)
    cuts = float(np.sum(arr > 0.65))
    density = min(1.0, cuts / max(1.0, (end - start) / 6.0))
    return float(np.clip(0.5 * float(np.mean(arr)) + 0.5 * density, 0.0, 1.0))


def _score_text_signals(
    window_segments: list[dict[str, Any]],
    start: float,
    end: float,
) -> tuple[float, float, str, str, list[str]]:
    full_text = " ".join(s["text"] for s in window_segments).strip()
    opening_segs = [s["text"] for s in window_segments if s["start"] <= start + 6.5]
    opening_text = " ".join(opening_segs).strip() if opening_segs else (window_segments[0]["text"] if window_segments else "")
    ending_text = window_segments[-1]["text"].strip() if window_segments else ""

    lower_open = opening_text.lower()
    lower_full = full_text.lower()
    reasons: list[str] = []

    hook_score = 0.25
    hook_hits = sum(1 for phrase in HOOK_PHRASES if phrase in lower_open)
    if hook_hits > 0:
        hook_score += min(0.40, hook_hits * 0.20)
        reasons.append("strong opening hook")
    if "?" in opening_text or "!" in opening_text:
        hook_score += 0.20
        reasons.append("curiosity or exclamation opener")
    if not any(lower_open.startswith(w) for w in WEAK_OPENERS):
        hook_score += 0.15
    else:
        hook_score -= 0.12
    hook_score = float(np.clip(hook_score, 0.0, 1.0))

    words = MULTILINGUAL_WORD_RE.findall(lower_full)
    duration = max(1.0, end - start)
    wps = len(words) / duration

    content_score = 0.25
    emo_hits = sum(1 for w in words if w in EMOTION_WORDS)
    phrase_hits = sum(1 for p in HOOK_PHRASES if p in lower_full)
    exclamations = full_text.count("!") + full_text.count("?")

    if emo_hits + phrase_hits >= 2:
        content_score += min(0.35, (emo_hits + phrase_hits) * 0.08)
        reasons.append("engaging reactions & memorable phrasing")
    if exclamations >= 2:
        content_score += min(0.20, exclamations * 0.06)
    if 1.4 <= wps <= 4.5:
        content_score += 0.20
        reasons.append("natural conversational pacing")
    elif wps < 0.7:
        content_score -= 0.15

    if ending_text.endswith(SENTENCE_ENDINGS):
        content_score += 0.10
    else:
        content_score -= 0.06

    content_score = float(np.clip(content_score, 0.0, 1.0))
    return hook_score, content_score, opening_text[:140], ending_text[-140:], reasons


def _engagement_label(score_0_100: int) -> str:
    if score_0_100 >= 78:
        return f"High Estimate ({score_0_100}/100)"
    if score_0_100 >= 62:
        return f"Strong Estimate ({score_0_100}/100)"
    return f"Good Estimate ({score_0_100}/100)"


def detect_best_moments(
    video_path: str | Path,
    transcription: dict[str, Any],
    audio_energy: dict[str, Any],
    total_duration: float,
    min_duration: float = 30.0,
    max_duration: float = 50.0,
    max_clips: int = 0,
    progress_callback: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[dict[str, Any]]:
    scene_data = detect_scene_changes(
        video_path,
        total_duration=total_duration,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
    if cancel_event and cancel_event.is_set():
        return []

    segments = transcription.get("segments", [])
    rms_values = audio_energy.get("rms", [])
    silence_mask = audio_energy.get("silence_mask", [])
    energy_step = float(audio_energy.get("window_sec", 0.5))

    if total_duration <= min_duration + 2.0:
        full_text = " ".join(s["text"] for s in segments).strip()
        return [
            {
                "clip_index": 1,
                "start": 0.0,
                "end": round(total_duration, 2),
                "duration": round(total_duration, 2),
                "transcript": full_text,
                "opening_hook": segments[0]["text"][:140] if segments else "(Visual / non-speech clip)",
                "ending_point": segments[-1]["text"][-140:] if segments else "(End of video)",
                "reason": "Full source video fits within single YouTube Short length.",
                "score": 70,
                "engagement_potential": _engagement_label(70),
            }
        ]

    candidates: list[dict[str, Any]] = []

    if segments:
        n_segs = len(segments)
        for i in range(n_segs):
            if cancel_event and cancel_event.is_set():
                return []
            start_t = float(segments[i]["start"])
            if i > 0:
                prev_text = segments[i - 1]["text"].strip()
                gap = start_t - float(segments[i - 1]["end"])
                if gap < 0.25 and not prev_text.endswith(SENTENCE_ENDINGS):
                    continue

            best_local: dict[str, Any] | None = None
            for j in range(i, n_segs):
                end_t = float(segments[j]["end"])
                dur = end_t - start_t

                if dur < min_duration:
                    continue
                if dur > max_duration + 2.0:
                    break

                window_segs = segments[i : j + 1]
                hook_s, content_s, opening_hook, ending_point, text_reasons = _score_text_signals(
                    window_segs, start_t, end_t
                )

                mean_e, peak_e, std_e = _window_slice_avg(rms_values, energy_step, start_t, end_t)
                energy_s = float(np.clip(0.45 * mean_e + 0.35 * min(1.0, peak_e) + 0.20 * min(1.0, std_e * 2.5), 0.0, 1.0))

                sil_mean, _, _ = _window_slice_avg(
                    [1.0 if s else 0.0 for s in silence_mask], energy_step, start_t, end_t
                )
                pacing_s = float(np.clip(1.0 - sil_mean * 1.4, 0.0, 1.0))
                scene_s = _scene_score_in_window(scene_data, start_t, end_t)
                ideal_bonus = 0.05 if 34.0 <= dur <= 46.0 else 0.0

                combined = (
                    0.28 * hook_s
                    + 0.24 * content_s
                    + 0.22 * energy_s
                    + 0.14 * pacing_s
                    + 0.12 * scene_s
                    + ideal_bonus
                )
                score_100 = int(round(np.clip(combined * 100.0, 1.0, 99.0)))

                reasons = list(text_reasons)
                if energy_s >= 0.65:
                    reasons.append("high vocal/audio energy peak")
                if scene_s >= 0.58:
                    reasons.append("dynamic visual scene activity")
                if not reasons:
                    reasons.append("complete standalone segment with balanced pacing")

                padded_start = max(0.0, round(start_t - 0.15, 2))
                padded_end = min(total_duration, round(end_t + 0.20, 2))
                actual_dur = round(padded_end - padded_start, 2)

                item = {
                    "start": padded_start,
                    "end": padded_end,
                    "duration": actual_dur,
                    "transcript": " ".join(s["text"] for s in window_segs).strip(),
                    "opening_hook": opening_hook,
                    "ending_point": ending_point,
                    "reason": ", ".join(dict.fromkeys(reasons)).capitalize() + ".",
                    "score": score_100,
                    "engagement_potential": _engagement_label(score_100),
                }

                if best_local is None or item["score"] > best_local["score"]:
                    best_local = item

            if best_local is not None:
                candidates.append(best_local)
    else:
        target_dur = round((min_duration + max_duration) / 2.0, 1)
        cursor = 0.0
        while cursor + min_duration <= total_duration:
            end_t = min(total_duration, cursor + target_dur)
            mean_e, peak_e, _ = _window_slice_avg(rms_values, energy_step, cursor, end_t)
            energy_s = float(np.clip(0.5 * mean_e + 0.5 * min(1.0, peak_e), 0.0, 1.0))
            scene_s = _scene_score_in_window(scene_data, cursor, end_t)
            score_100 = int(round(np.clip((0.55 * scene_s + 0.45 * energy_s) * 100.0, 10.0, 95.0)))

            candidates.append(
                {
                    "start": round(cursor, 2),
                    "end": round(end_t, 2),
                    "duration": round(end_t - cursor, 2),
                    "transcript": "",
                    "opening_hook": "(Visual / instrumental highlight)",
                    "ending_point": "(Natural scene transition)",
                    "reason": "High visual motion and audio energy segment (no spoken dialogue detected).",
                    "score": score_100,
                    "engagement_potential": _engagement_label(score_100),
                }
            )
            cursor += 10.0

    if not candidates:
        target_dur = min(max_duration, max(min_duration, 40.0))
        end_t = min(total_duration, target_dur)
        return [
            {
                "clip_index": 1,
                "start": 0.0,
                "end": round(end_t, 2),
                "duration": round(end_t, 2),
                "transcript": " ".join(s["text"] for s in segments if s["start"] < end_t).strip(),
                "opening_hook": segments[0]["text"][:140] if segments else "(Opening highlight)",
                "ending_point": "(Clip boundary)",
                "reason": "Selected primary continuous segment from source video.",
                "score": 55,
                "engagement_potential": _engagement_label(55),
            }
        ]

    candidates.sort(key=lambda c: c["score"], reverse=True)
    quality_floor = 44

    selected: list[dict[str, Any]] = []
    for cand in candidates:
        if selected and cand["score"] < quality_floor:
            continue

        overlaps = any(
            not (cand["end"] <= s["start"] - 2.0 or cand["start"] >= s["end"] + 2.0)
            for s in selected
        )
        if overlaps:
            continue

        selected.append(cand)
        if max_clips > 0 and len(selected) >= max_clips:
            break

    selected.sort(key=lambda c: c["start"])
    for idx, clip in enumerate(selected, start=1):
        clip["clip_index"] = idx

    return selected