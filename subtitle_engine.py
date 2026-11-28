import os
import shutil
import subprocess
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any

from config import BASE_DIR, SUBTITLE_SIZES, SUBTITLE_STYLES

FONTS_DIR = BASE_DIR / "assets" / "fonts"

# 100% free open-source Google Fonts with full Devanagari (Hindi) + Latin support
HINDI_FONT_PACK: dict[str, dict[str, str]] = {
    "Poppins": {
        "filename": "Poppins-ExtraBold.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-ExtraBold.ttf",
        "mood": "modern_hinglish",
    },
    "Khand": {
        "filename": "Khand-Bold.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/khand/Khand-Bold.ttf",
        "mood": "viral_comedy",
    },
    "Mukta": {
        "filename": "Mukta-ExtraBold.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/mukta/Mukta-ExtraBold.ttf",
        "mood": "clean_informative",
    },
    "Hind": {
        "filename": "Hind-Bold.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/hind/Hind-Bold.ttf",
        "mood": "podcast_talk",
    },
    "Rozha One": {
        "filename": "RozhaOne-Regular.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/rozhaone/RozhaOne-Regular.ttf",
        "mood": "cinematic_dramatic",
    },
}

VIRAL_COMEDY_CUES = {
    "मजा", "मजेदार", "हँसी", "हंसी", "बवाल", "गजब", "कमाल", "धमाका",
    "पागल", "अरे", "भाई", "खतरनाक", "चौंक", "funny", "hilarious", "crazy",
    "viral", "reaction", "energy", "exclamation",
}

DRAMATIC_STORY_CUES = {
    "दिल", "जिंदगी", "ज़िंदगी", "कहानी", "सच", "धोखा", "रोना", "प्यार",
    "आंसू", "आँसू", "दर्द", "असली", "राज", "इतिहास", "emotional", "story",
    "dramatic", "cinematic",
}

INFORMATIVE_CUES = {
    "कैसे", "क्यों", "तरीका", "जानकारी", "नियम", "सच्चाई", "फायदा",
    "नुकसान", "टिप्स", "सीखें", "समझें", "explain", "tutorial", "facts",
}


def ensure_hindi_fonts() -> list[str]:
    """
    Automatically download free Google Hindi TTF fonts into assets/fonts/ once.
    Never requires manual Windows font installation. Returns list of ready font names.
    """
    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    ready: list[str] = []

    for font_name, meta in HINDI_FONT_PACK.items():
        target = FONTS_DIR / meta["filename"]
        if not target.exists() or target.stat().st_size < 10_000:
            try:
                req = urllib.request.Request(
                    meta["url"],
                    headers={"User-Agent": "SIGNAL311-Studio/3.0"},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = resp.read()
                if len(data) > 10_000:
                    target.write_bytes(data)
            except Exception:
                pass

        if target.exists() and target.stat().st_size > 10_000:
            ready.append(font_name)

    return ready


def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097F" for ch in (text or ""))


def _pick_devanagari_font() -> str:
    """Fallback system Devanagari font if offline and no bundled fonts exist yet."""
    ready = [
        name for name, meta in HINDI_FONT_PACK.items()
        if (FONTS_DIR / meta["filename"]).exists()
    ]
    if ready:
        return "Poppins" if "Poppins" in ready else ready[0]

    fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if fonts_dir.exists():
        existing = {p.name.lower() for p in fonts_dir.iterdir() if p.is_file()}
        for font_name, files in [
            ("Nirmala UI", ["nirmala.ttf", "nirmalab.ttf", "nirmala.ttc"]),
            ("Mangal", ["mangal.ttf", "mangalb.ttf"]),
        ]:
            if any(f in existing for f in files):
                return font_name
    return "Nirmala UI"


def select_best_hindi_font(
    clip_transcript: dict[str, Any],
    reason: str = "",
    style_name: str = "Viral Yellow Pop",
) -> str:
    """
    AI content-aware Hindi font selector.
    Automatically picks the most suitable Devanagari font based on clip mood,
    Hinglish mix, and selected subtitle preset — zero manual font selection needed.
    """
    ready = ensure_hindi_fonts()
    if not ready:
        return _pick_devanagari_font()

    text = f"{clip_transcript.get('text', '')} {reason}".lower()

    # Check if clip is heavily mixed Hinglish (lots of English words inside Hindi)
    dev_chars = sum(1 for ch in text if "\u0900" <= ch <= "\u097F")
    latin_chars = sum(1 for ch in text if "a" <= ch <= "z")
    is_hinglish = latin_chars > 20 and latin_chars >= dev_chars * 0.45

    if is_hinglish and "Poppins" in ready:
        return "Poppins"

    if style_name == "Cinematic Caption" and "Rozha One" in ready:
        return "Rozha One"
    if style_name in {"Minimal Modern", "Clean White Bold"} and "Mukta" in ready:
        return "Mukta"

    viral_hits = sum(1 for kw in VIRAL_COMEDY_CUES if kw in text) + text.count("!")
    dramatic_hits = sum(1 for kw in DRAMATIC_STORY_CUES if kw in text)
    info_hits = sum(1 for kw in INFORMATIVE_CUES if kw in text) + text.count("?")

    if viral_hits >= dramatic_hits and viral_hits >= info_hits and viral_hits >= 1:
        if "Khand" in ready:
            return "Khand"
    if dramatic_hits > viral_hits and dramatic_hits >= info_hits and dramatic_hits >= 1:
        if "Rozha One" in ready:
            return "Rozha One"
    if info_hits >= 1:
        if "Hind" in ready:
            return "Hind"
        if "Mukta" in ready:
            return "Mukta"

    # Default crisp modern Devanagari font
    for pref in ("Poppins", "Mukta", "Khand", "Hind"):
        if pref in ready:
            return pref
    return ready[0]


def _srt_timestamp(seconds: float) -> str:
    ms = max(0, round(seconds * 1000))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def _ass_timestamp(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    hours, rem = divmod(cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, centis = divmod(rem, 100)
    return f"{hours}:{minutes:02}:{secs:02}.{centis:02}"


def _clean_unicode_text(text: str) -> str:
    """Normalize to NFC so Devanagari matras combine cleanly without broken glyphs."""
    norm = unicodedata.normalize("NFC", text or "")
    return (
        norm.replace("\\", "\\\\")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\n", " ")
        .strip()
    )


def save_srt_file(segments: list[dict[str, Any]], srt_path: Path) -> None:
    """Save standalone UTF-8 BOM SRT file separately in subtitles/."""
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        text = unicodedata.normalize("NFC", seg.get("text", "").strip())
        if not text:
            continue
        blocks.append(
            f"{idx}\n"
            f"{_srt_timestamp(seg['start'])} --> {_srt_timestamp(seg['end'])}\n"
            f"{text}\n"
        )
    srt_path.write_text("\n".join(blocks), encoding="utf-8-sig")


def _group_words_into_phrases(
    words: list[dict[str, Any]],
    max_words: int = 3,
    max_chars: int = 24,
) -> list[list[dict[str, Any]]]:
    phrases: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    char_count = 0

    for w in words:
        w_text = unicodedata.normalize("NFC", w["word"].strip())
        if not w_text:
            continue

        pause_break = bool(current) and (w["start"] - current[-1]["end"] > 0.45)
        too_long = bool(current) and (
            len(current) >= max_words or (char_count + len(w_text) + 1) > max_chars
        )

        if pause_break or too_long:
            phrases.append(current)
            current = []
            char_count = 0

        current.append({**w, "word": w_text})
        char_count += len(w_text) + 1

        if w_text.endswith((".", "!", "?", ",", "।", "॥")) and len(current) >= 2:
            phrases.append(current)
            current = []
            char_count = 0

    if current:
        phrases.append(current)

    return phrases


def generate_ass_file(
    clip_transcript: dict[str, Any],
    ass_path: Path,
    style_name: str = "Viral Yellow Pop",
    size_name: str = "Medium",
    face_low: bool = False,
    reason: str = "",
) -> str:
    """
    Build a 1080x1920 native ASS subtitle track with AI-selected Hindi fonts
    and clean Devanagari matra shaping. Returns the font name used.
    """
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    style = SUBTITLE_STYLES.get(style_name, SUBTITLE_STYLES["Viral Yellow Pop"])
    font_size = SUBTITLE_SIZES.get(size_name, SUBTITLE_SIZES["Medium"])

    full_text = clip_transcript.get("text", "")
    lang = (clip_transcript.get("language") or "").lower()
    is_hindi = lang == "hi" or _has_devanagari(full_text)

    if is_hindi:
        font_name = select_best_hindi_font(clip_transcript, reason=reason, style_name=style_name)
        # Slightly boost Khand/Rozha One optical size for mobile punch
        if font_name in {"Khand", "Rozha One"}:
            font_size = int(round(font_size * 1.12))
    else:
        font_name = style["font_name"]

    margin_v = 230 if face_low else int(style["margin_v"])

    header = f"""[Script Info]
Title: SIGNAL311 STUDIO Auto Captions
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},{style['primary_color']},{style['highlight_color']},{style['outline_color']},{style['back_color']},{style['bold']},0,0,0,100,100,0,0,{style['border_style']},{style['outline']},{style['shadow']},2,70,70,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []
    words = clip_transcript.get("words", [])
    segments = clip_transcript.get("segments", [])
    uppercase = bool(style.get("uppercase", False)) and not is_hindi
    word_pop = bool(style.get("word_pop", False))
    max_words = int(style.get("max_words_per_line", 3))
    hl_color = style["highlight_color"]

    if words:
        phrases = _group_words_into_phrases(
            words,
            max_words=max_words,
            max_chars=26 if is_hindi else 22,
        )
        for phrase in phrases:
            if word_pop:
                for active_idx, active_word in enumerate(phrase):
                    t_start = active_word["start"]
                    if active_idx + 1 < len(phrase):
                        t_end = max(active_word["end"], phrase[active_idx + 1]["start"])
                    else:
                        t_end = max(active_word["end"], t_start + 0.12)

                    rendered_tokens = []
                    for idx, w in enumerate(phrase):
                        token = _clean_unicode_text(w["word"])
                        if uppercase:
                            token = token.upper()
                        if idx == active_idx:
                            if is_hindi:
                                # Clean color-only pop preserves Devanagari shirorekha & matra alignment
                                rendered_tokens.append(f"{{\\c{hl_color}&}}{token}{{\\r}}")
                            else:
                                rendered_tokens.append(
                                    f"{{\\c{hl_color}&\\fscx108\\fscy108}}{token}{{\\r}}"
                                )
                        else:
                            rendered_tokens.append(token)

                    line_text = " ".join(rendered_tokens)
                    events.append(
                        f"Dialogue: 0,{_ass_timestamp(t_start)},{_ass_timestamp(t_end)},Default,,0,0,0,,{line_text}"
                    )
            else:
                t_start = phrase[0]["start"]
                t_end = max(phrase[-1]["end"], t_start + 0.15)
                line_text = " ".join(_clean_unicode_text(w["word"]) for w in phrase)
                if uppercase:
                    line_text = line_text.upper()
                events.append(
                    f"Dialogue: 0,{_ass_timestamp(t_start)},{_ass_timestamp(t_end)},Default,,0,0,0,,{line_text}"
                )
    else:
        for seg in segments:
            text = _clean_unicode_text(seg.get("text", ""))
            if not text:
                continue
            if uppercase:
                text = text.upper()
            events.append(
                f"Dialogue: 0,{_ass_timestamp(seg['start'])},{_ass_timestamp(seg['end'])},Default,,0,0,0,,{text}"
            )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")
    return font_name


def apply_subtitles_to_clip(
    raw_clip_path: Path,
    final_export_path: Path,
    subtitles_dir: Path,
    clip_transcript: dict[str, Any],
    style_name: str = "Viral Yellow Pop",
    size_name: str = "Medium",
    face_low: bool = False,
    preset: str = "ultrafast",
    reason: str = "",
) -> dict[str, Any]:
    """Save SRT separately, generate styled ASS captions, and burn onto raw_clip_path."""
    final_export_path.parent.mkdir(parents=True, exist_ok=True)
    subtitles_dir.mkdir(parents=True, exist_ok=True)

    segments = clip_transcript.get("segments", [])
    words = clip_transcript.get("words", [])

    if not segments and not words:
        shutil.copy2(raw_clip_path, final_export_path)
        return {
            "success": True,
            "status": "No speech detected (exported clean)",
            "srt_path": None,
            "ass_path": None,
            "output_path": str(final_export_path),
            "error": "",
        }

    srt_path = subtitles_dir / f"{raw_clip_path.stem}.srt"
    ass_path = subtitles_dir / f"{raw_clip_path.stem}.ass"

    save_srt_file(segments, srt_path)
    used_font = generate_ass_file(
        clip_transcript=clip_transcript,
        ass_path=ass_path,
        style_name=style_name,
        size_name=size_name,
        face_low=face_low,
        reason=reason,
    )

    temp_export = final_export_path.parent / f"__sub_{final_export_path.name}"
    ass_filter = (
        f"ass='{ass_path.name}':fontsdir='../assets/fonts'"
        if FONTS_DIR.exists()
        else f"ass='{ass_path.name}'"
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(raw_clip_path.resolve()),
        "-vf", ass_filter,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", preset,
        "-crf", "24",
        "-threads", "0",
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(temp_export.resolve()),
    ]

    res = subprocess.run(cmd, cwd=str(subtitles_dir.resolve()), capture_output=True, text=True)

    if res.returncode != 0 or not temp_export.exists() or temp_export.stat().st_size < 1024:
        temp_export.unlink(missing_ok=True)
        return {
            "success": False,
            "status": "Subtitle burn failed (raw clip preserved)",
            "srt_path": str(srt_path),
            "ass_path": str(ass_path),
            "output_path": str(raw_clip_path),
            "error": res.stderr[-1500:] if res.stderr else "FFmpeg libass burn failed.",
        }

    temp_export.replace(final_export_path)
    return {
        "success": True,
        "status": f"Burned ({style_name} • {size_name} • AI Font: {used_font})",
        "srt_path": str(srt_path),
        "ass_path": str(ass_path),
        "output_path": str(final_export_path),
        "error": "",
    }