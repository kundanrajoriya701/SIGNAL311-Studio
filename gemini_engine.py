import json
import re
from datetime import datetime
from typing import Any

try:
    from google import genai
    from google.genai import types

    GEMINI_SDK_AVAILABLE = True
except ImportError:
    genai = None
    types = None
    GEMINI_SDK_AVAILABLE = False


def _get_client(api_key: str):
    if not GEMINI_SDK_AVAILABLE or not (api_key or "").strip():
        return None
    return genai.Client(api_key=api_key.strip())


def _parse_json_response(raw_text: str) -> Any:
    text = (raw_text or "").strip()
    if not text:
        return None
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def test_connection(api_key: str, model_name: str = "gemini-3.5-flash-lite") -> tuple[bool, str]:
    """Verify Gemini API key and model access."""
    if not GEMINI_SDK_AVAILABLE:
        return False, "google-genai is not installed. Run: python -m pip install --upgrade google-genai"
    if not (api_key or "").strip():
        return False, "Enter your Gemini API key first."
    try:
        client = _get_client(api_key)
        resp = client.models.generate_content(
            model=model_name,
            contents="Reply with OK",
        )
        reply = (resp.text or "").strip()
        return True, f"Connected to {model_name} (Response: {reply[:40]})"
    except Exception as exc:
        return False, f"Gemini API error: {exc}"


def detect_viral_moments_gemini(
    transcription: dict[str, Any],
    total_duration: float,
    min_duration: float = 30.0,
    max_duration: float = 50.0,
    max_clips: int = 0,
    api_key: str = "",
    model_name: str = "gemini-3.5-flash-lite",
) -> list[dict[str, Any]] | None:
    """
    Use Gemini API to analyze the full timestamped transcript and select the strongest
    non-overlapping 30-50s standalone YouTube Shorts moments.
    Returns None on any failure so the caller falls back to local clip_detector.py.
    """
    client = _get_client(api_key)
    segments = transcription.get("segments", [])
    if client is None or not segments or total_duration < min_duration:
        return None

    # Build compact timestamped transcript (cap at ~35k chars for fast response)
    lines = [
        f"[{seg['start']:.1f}-{seg['end']:.1f}] {seg['text']}"
        for seg in segments
    ]
    transcript_block = "\n".join(lines)[:35000]
    clip_count_rule = (
        f"Select up to {max_clips} best clips."
        if max_clips > 0
        else "Select as many high-quality non-overlapping clips as the video genuinely supports (quality over quantity)."
    )

    prompt = f"""You are an expert viral YouTube Shorts producer.
Analyze this timestamped video transcript (total duration: {total_duration:.1f}s, language: {transcription.get('language', 'auto')}).

Find the strongest standalone moments suitable for YouTube Shorts:
- Funny moments, surprising twists, strong reactions, emotional peaks, memorable statements, or strong opening hooks.
- Each clip MUST be between {int(min_duration)} and {int(max_duration)} seconds long.
- Start at a natural sentence opening (strong hook) and end at a complete sentence.
- Clips MUST NOT overlap.
- {clip_count_rule}

Return ONLY a JSON object with this exact schema:
{{
  "clips": [
    {{
      "start": 12.5,
      "end": 48.0,
      "opening_hook": "exact opening line or hook",
      "ending_point": "exact closing line",
      "reason": "short reason why this moment is engaging",
      "score": 85
    }}
  ]
}}

TRANSCRIPT:
{transcript_block}
"""

    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        data = _parse_json_response(resp.text)
        raw_clips = data.get("clips", []) if isinstance(data, dict) else []
        if not raw_clips:
            return None

        validated: list[dict[str, Any]] = []
        for item in raw_clips:
            try:
                start_t = max(0.0, float(item["start"]))
                end_t = min(total_duration, float(item["end"]))
            except Exception:
                continue

            dur = round(end_t - start_t, 2)
            if dur < max(15.0, min_duration - 3.0) or dur > max_duration + 6.0:
                continue

            # Enforce non-overlap
            if any(not (end_t <= s["start"] - 1.5 or start_t >= s["end"] + 1.5) for s in validated):
                continue

            clip_text = " ".join(
                seg["text"] for seg in segments
                if seg["end"] > start_t + 0.1 and seg["start"] < end_t - 0.1
            ).strip()

            score = int(max(40, min(99, int(item.get("score", 78)))))
            label = (
                f"High Estimate ({score}/100)" if score >= 78
                else f"Strong Estimate ({score}/100)" if score >= 62
                else f"Good Estimate ({score}/100)"
            )

            validated.append(
                {
                    "start": round(start_t, 2),
                    "end": round(end_t, 2),
                    "duration": dur,
                    "transcript": clip_text,
                    "opening_hook": str(item.get("opening_hook", ""))[:140] or clip_text[:140],
                    "ending_point": str(item.get("ending_point", ""))[-140:],
                    "reason": f"[Gemini AI] {str(item.get('reason', 'Strong standalone highlight.')).strip()}",
                    "score": score,
                    "engagement_potential": label,
                }
            )
            if max_clips > 0 and len(validated) >= max_clips:
                break

        if not validated:
            return None

        validated.sort(key=lambda c: c["start"])
        for idx, c in enumerate(validated, start=1):
            c["clip_index"] = idx
        return validated
    except Exception:
        return None


def proofread_clip_subtitles_gemini(
    clip_slice: dict[str, Any],
    api_key: str = "",
    model_name: str = "gemini-3.5-flash-lite",
) -> tuple[dict[str, Any], bool]:
    """
    Proofread Whisper word-level tokens in Hindi (Devanagari) or English while
    strictly preserving the exact word count and Whisper timestamps for 100% sync.
    Returns (updated_clip_slice, was_proofread).
    """
    client = _get_client(api_key)
    words = clip_slice.get("words", [])
    if client is None or not words or len(words) > 220:
        return clip_slice, False

    lang = (clip_slice.get("language") or "auto").lower()
    raw_word_list = [w["word"] for w in words]

    prompt = f"""You are a precise subtitle proofreader for {'Hindi (Devanagari)' if lang == 'hi' else 'Hindi/English'} YouTube Shorts.
Fix ONLY spelling errors, broken Hindi matras, and basic punctuation in the word array below.
CRITICAL RULES:
1. Return a JSON object: {{"words": [...]}} with the EXACT SAME NUMBER OF ITEMS ({len(raw_word_list)}) in the exact same order.
2. Do NOT merge, split, add, or remove any array elements.
3. Keep Hindi words in clean Devanagari script and English words in clean English.

INPUT WORDS ({len(raw_word_list)} items):
{json.dumps(raw_word_list, ensure_ascii=False)}
"""

    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        data = _parse_json_response(resp.text)
        fixed_words = data.get("words", []) if isinstance(data, dict) else []

        # Strict length check guarantees zero timestamp drift
        if not isinstance(fixed_words, list) or len(fixed_words) != len(words):
            return clip_slice, False

        new_words = []
        for orig, fixed in zip(words, fixed_words):
            cleaned = str(fixed).strip() or orig["word"]
            new_words.append({**orig, "word": cleaned})

        # Rebuild segments text from corrected words
        word_iter = iter(new_words)
        new_segments = []
        for seg in clip_slice.get("segments", []):
            seg_w_count = len(seg.get("words", []))
            if seg_w_count > 0:
                seg_words = [next(word_iter) for _ in range(seg_w_count)]
                seg_text = " ".join(w["word"] for w in seg_words).strip()
                new_segments.append({**seg, "text": seg_text, "words": seg_words})
            else:
                new_segments.append(seg)

        return {
            **clip_slice,
            "words": new_words,
            "segments": new_segments,
            "text": " ".join(w["word"] for w in new_words).strip(),
        }, True
    except Exception:
        return clip_slice, False


def generate_seo_gemini(
    clip_transcript: str,
    opening_hook: str,
    reason: str,
    source_name: str,
    clip_index: int,
    duration: float,
    used_titles: set[str] | None = None,
    language: str = "auto",
    api_key: str = "",
    model_name: str = "gemini-3.5-flash-lite",
) -> dict[str, Any] | None:
    """
    Generate high-CTR, accurate YouTube Shorts SEO (Title, Description, Hashtags, Search Tags)
    in Hindi (for Hindi clips) or English (for English clips) via Gemini API.
    Returns None on error so the caller falls back to local seo_engine.py.
    """
    client = _get_client(api_key)
    if client is None:
        return None

    used_titles = used_titles if used_titles is not None else set()
    is_hindi = (
        (language or "").lower() == "hi"
        or any("\u0900" <= ch <= "\u097F" for ch in f"{clip_transcript} {opening_hook}")
    )
    target_lang = "Hindi (Devanagari script)" if is_hindi else "English"
    avoid_list = list(used_titles)[:15]

    prompt = f"""You are a YouTube Shorts SEO strategist for SIGNAL311 STUDIO.
Write a unique, high-CTR, non-misleading YouTube Shorts SEO package strictly in {target_lang} based on this clip's actual transcript.

CLIP INFO:
- Source: {source_name} (Clip #{clip_index}, {duration:.0f}s)
- Opening Hook: {opening_hook}
- Highlight Reason: {reason}
- Transcript: {clip_transcript[:2500]}
- Avoid repeating these existing titles: {json.dumps(avoid_list, ensure_ascii=False)}

REQUIREMENTS:
- title: Catchy, accurate, <= 75 characters, in {target_lang}. No clickbait lies.
- description: 2-3 engaging lines in {target_lang} summarizing the clip + call to subscribe to SIGNAL311.
- hashtags: Array of 5-6 relevant hashtags starting with # (always include #Shorts and #SIGNAL311).
- tags: Array of 10-14 relevant YouTube search tags (no # symbol, total under 400 chars).

Return ONLY JSON:
{{
  "title": "...",
  "description": "...",
  "hashtags": ["#Shorts", "#SIGNAL311", "..."],
  "tags": ["...", "..."]
}}
"""

    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.6,
            ),
        )
        data = _parse_json_response(resp.text)
        if not isinstance(data, dict) or not data.get("title"):
            return None

        title = re.sub(r"[<>]+", "", str(data["title"])).strip()[:95]
        if title.lower() in used_titles:
            title = f"{title[:84]} #{clip_index}"
        used_titles.add(title.lower())

        raw_hashtags = data.get("hashtags", ["#Shorts", "#SIGNAL311"])
        hashtags = []
        for h in raw_hashtags:
            ht = str(h).strip()
            if not ht:
                continue
            if not ht.startswith("#"):
                ht = "#" + ht.replace(" ", "")
            if ht not in hashtags:
                hashtags.append(ht)
        if "#Shorts" not in hashtags:
            hashtags.insert(0, "#Shorts")
        if "#SIGNAL311" not in hashtags:
            hashtags.insert(1, "#SIGNAL311")
        hashtags = hashtags[:7]

        raw_tags = data.get("tags", [])
        tags: list[str] = []
        total_chars = 0
        for t in raw_tags:
            clean_t = re.sub(r"[<>\"#]+", "", str(t)).strip()
            if not clean_t or len(clean_t) > 30 or clean_t.lower() in {x.lower() for x in tags}:
                continue
            if total_chars + len(clean_t) + 2 > 450:
                break
            tags.append(clean_t)
            total_chars += len(clean_t) + 2

        desc = str(data.get("description", "")).strip()
        hashtags_text = " ".join(hashtags)
        if "#Shorts" not in desc:
            desc = f"{desc}\n\n{hashtags_text}".strip()

        return {
            "language": "hi" if is_hindi else "en",
            "source": f"Gemini ({model_name})",
            "title": title,
            "description": desc,
            "hashtags": hashtags,
            "hashtags_text": hashtags_text,
            "tags": tags,
            "tags_text": ", ".join(tags),
            "generated_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        }
    except Exception:
        return None