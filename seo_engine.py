import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

# Devanagari-safe tokenizers (preserves vowel matras and halant inside words)
HINDI_WORD_RE = re.compile(r"[\u0900-\u0963\u0971-\u097F]{2,}")
ENGLISH_WORD_RE = re.compile(r"[A-Za-z]{3,}")
MIXED_WORD_RE = re.compile(r"[\u0900-\u0963\u0971-\u097F]{2,}|[A-Za-z]{3,}")

ENGLISH_STOPWORDS = {
    "about", "above", "after", "again", "against", "almost", "already", "also",
    "always", "among", "another", "around", "because", "before", "being",
    "below", "between", "both", "cannot", "could", "doing", "during", "each",
    "either", "enough", "even", "ever", "every", "everyone", "everything",
    "from", "going", "gonna", "gotta", "great", "have", "having", "here",
    "hers", "herself", "himself", "into", "itself", "just", "kind", "know",
    "like", "little", "look", "make", "many", "maybe", "might", "more",
    "most", "much", "must", "myself", "need", "never", "nothing", "okay",
    "only", "other", "others", "ours", "ourselves", "over", "people", "pretty",
    "probably", "quite", "really", "right", "said", "same", "saying", "should",
    "since", "some", "someone", "something", "still", "such", "sure", "take",
    "tell", "than", "thank", "thanks", "that", "thats", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "thing", "things",
    "think", "this", "those", "though", "through", "time", "today", "together",
    "told", "too", "under", "until", "very", "wanna", "want", "wasnt", "watch",
    "well", "were", "what", "whats", "when", "where", "which", "while", "whole",
    "whom", "whose", "will", "with", "within", "without", "would", "yeah",
    "your", "yours", "yourself", "yourselves", "dont", "didnt", "doesnt",
    "isnt", "arent", "cant", "wont", "youre", "theyre", "ive",
}

HINDI_STOPWORDS = {
    "और", "है", "हैं", "था", "थे", "थी", "थीं", "का", "के", "की", "को", "में",
    "से", "पर", "यह", "वह", "इस", "उस", "इन", "उन", "कि", "तो", "भी", "ही",
    "नहीं", "नही", "ना", "एक", "दो", "कर", "करना", "करने", "किया", "किये",
    "किए", "करते", "करता", "करती", "हो", "होता", "होती", "होते", "हुआ", "हुई",
    "हुए", "रहा", "रही", "रहे", "लिए", "साथ", "अपने", "अपना", "अपनी", "आप",
    "हम", "तुम", "मैं", "मेरा", "मेरी", "मेरे", "तुम्हारा", "उसका", "उसकी",
    "उसके", "उनका", "उनकी", "उनके", "जो", "जब", "तब", "अब", "अभी", "बहुत",
    "कुछ", "सब", "सभी", "कोई", "क्या", "क्यों", "कैसे", "कहाँ", "कहां", "यहाँ",
    "वहाँ", "लेकिन", "मगर", "परंतु", "क्योंकि", "अगर", "यदि", "या", "फिर",
    "बाद", "पहले", "तक", "द्वारा", "जैसे", "वैसे", "ऐसे", "ऐसा", "ऐसी",
    "वाला", "वाली", "वाले", "गया", "गई", "गये", "गए", "दिया", "लिया", "जाता",
    "जाती", "जाते", "सकता", "सकती", "सकते", "चाहिए", "मतलब", "अरे", "भाई",
    "देखो", "सुनो", "चलो", "हाँ", "हां", "जी", "बस", "सिर्फ", "ही", "हूँ", "हूं",
}

FILLER_PREFIXES = (
    "um ", "uh ", "so ", "like ", "well ", "okay ", "ok ", "yeah ",
    "and ", "but ", "actually ", "basically ", "literally ", "you know ",
    "i mean ", "anyway ", "alright ",
    "तो ", "और ", "लेकिन ", "मतलब ", "देखो ", "अरे ", "हाँ ", "हां ", "वैसे ",
)

POWER_SIGNALS = {
    "why", "how", "what", "wait", "stop", "never", "secret", "truth",
    "crazy", "insane", "shocking", "funny", "unbelievable", "mistake",
    "problem", "biggest", "worst", "best", "finally", "warning", "real",
    "twist", "reaction", "unexpected", "hilarious", "wild", "genius",
    "सच", "कमाल", "खतरनाक", "हैरान", "गजब", "असली", "सीक्रेट", "राज",
    "धोखा", "मजेदार", "अचानक", "गलती", "यकीन", "चौंक", "बवाल", "शानदार",
    "जबरदस्त", "धमाका", "कैसे", "क्यों", "क्या",
}


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\n", " ")).strip()


def _is_hindi_content(transcript: str, opening_hook: str, language: str = "auto") -> bool:
    lang = (language or "auto").lower()
    combined = f"{transcript} {opening_hook}"
    dev_chars = sum(1 for ch in combined if "\u0900" <= ch <= "\u097F")
    latin_chars = sum(1 for ch in combined if "a" <= ch.lower() <= "z")

    if dev_chars >= 6 and dev_chars >= latin_chars * 0.25:
        return True
    if lang == "hi" and dev_chars > 0:
        return True
    return lang == "hi" and latin_chars == 0


def _clean_source_topic(source_name: str, is_hindi: bool = False) -> str:
    stem = Path(source_name).stem if source_name else ""
    cleaned = re.sub(r"[_\-.]+", " ", stem)
    cleaned = re.sub(
        r"\b(1080p|720p|4k|mp4|mkv|mov|raw|final|short|shorts|clip)\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = _clean_whitespace(cleaned)
    if len(cleaned) >= 3:
        return cleaned
    return "खास पल" if is_hindi else "Featured Highlight"


def _strip_filler_prefix(sentence: str) -> str:
    s = _clean_whitespace(sentence).strip(" ,;:-।॥")
    changed = True
    while changed:
        changed = False
        lower = s.lower()
        for prefix in FILLER_PREFIXES:
            if lower.startswith(prefix):
                s = s[len(prefix):].strip(" ,;:-।॥")
                changed = True
                break
    return s


def _smart_capitalize(text: str, is_hindi: bool = False) -> str:
    text = _clean_whitespace(text)
    if not text:
        return ""
    return text if is_hindi else (text[0].upper() + text[1:])


def _trim_to_length(text: str, max_len: int) -> str:
    text = _clean_whitespace(text)
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    cut = cut.rstrip(" ,;:-।॥")
    return f"{cut}..."


def _extract_sentences(transcript: str) -> list[str]:
    clean = _clean_whitespace(transcript)
    if not clean:
        return []
    raw = re.split(r"(?<=[.!?।॥])\s+", clean)
    sentences = []
    for s in raw:
        cleaned = _strip_filler_prefix(s)
        if len(cleaned) >= 10:
            sentences.append(cleaned)
    return sentences


def _extract_keywords(
    transcript: str,
    opening_hook: str,
    source_name: str,
    is_hindi: bool,
) -> tuple[list[str], list[str]]:
    """Extract ranked single keywords and 2-word phrases in Hindi or English."""
    clean_text = _clean_whitespace(transcript)
    hook_text = _clean_whitespace(opening_hook)

    if is_hindi:
        tokens = HINDI_WORD_RE.findall(clean_text)
        hook_tokens = set(HINDI_WORD_RE.findall(hook_text))
        stopwords = HINDI_STOPWORDS
        # Also pick up any mixed English keywords if transcript is Hinglish
        if len(tokens) < 4:
            tokens = [t.lower() for t in MIXED_WORD_RE.findall(clean_text)]
            hook_tokens = {t.lower() for t in MIXED_WORD_RE.findall(hook_text)}
            stopwords = HINDI_STOPWORDS | ENGLISH_STOPWORDS
    else:
        tokens = [t.lower() for t in ENGLISH_WORD_RE.findall(clean_text)]
        hook_tokens = {t.lower() for t in ENGLISH_WORD_RE.findall(hook_text)}
        stopwords = ENGLISH_STOPWORDS

    filtered = [t for t in tokens if t not in stopwords and len(t) <= 24]
    counts = Counter(filtered)

    weighted_scores: dict[str, float] = {}
    for word, cnt in counts.items():
        bonus = 1.6 if word in hook_tokens else 1.0
        weighted_scores[word] = cnt * bonus

    top_keywords = [
        w for w, _ in sorted(weighted_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
    ]

    bigram_counts: Counter[str] = Counter()
    for a, b in zip(tokens, tokens[1:]):
        if a not in stopwords and b not in stopwords and a != b:
            phrase = f"{a} {b}"
            if len(phrase) <= 30:
                bigram_counts[phrase] += 1

    top_bigrams = [p for p, _ in bigram_counts.most_common(6)]

    if not top_keywords:
        topic = _clean_source_topic(source_name, is_hindi=is_hindi)
        raw_topic = HINDI_WORD_RE.findall(topic) if is_hindi else [t.lower() for t in ENGLISH_WORD_RE.findall(topic)]
        top_keywords = [t for t in dict.fromkeys(raw_topic) if t not in stopwords][:6]

    return top_keywords, top_bigrams


def _pick_best_title_candidates(
    sentences: list[str],
    opening_hook: str,
    top_keywords: list[str],
    top_bigrams: list[str],
    source_name: str,
    clip_index: int,
    is_hindi: bool,
) -> list[str]:
    scored: list[tuple[float, str]] = []
    pool = list(dict.fromkeys([_strip_filler_prefix(opening_hook)] + sentences))

    for idx, sent in enumerate(pool):
        if not sent or len(sent) < 10:
            continue
        lower = sent.lower()
        score = 1.0
        if idx == 0:
            score += 0.45
        if "?" in sent or "!" in sent:
            score += 0.60
        hits = sum(1 for kw in POWER_SIGNALS if kw in lower)
        score += min(0.9, hits * 0.30)
        if 20 <= len(sent) <= 72:
            score += 0.55
        elif len(sent) <= 95:
            score += 0.25

        title_cand = _smart_capitalize(_trim_to_length(sent, 78), is_hindi=is_hindi)
        if title_cand.endswith((".", "।")) and not title_cand.endswith("..."):
            title_cand = title_cand[:-1].strip()
        scored.append((score, title_cand))

    scored.sort(key=lambda item: item[0], reverse=True)
    candidates = [t for _, t in scored]

    topic = _clean_source_topic(source_name, is_hindi=is_hindi)
    if is_hindi:
        if top_bigrams:
            candidates.append(_trim_to_length(f"{top_bigrams[0]} — कमाल का पल", 78))
        if top_keywords:
            lead_kw = " और ".join(top_keywords[:2])
            candidates.append(_trim_to_length(f"{lead_kw} — वीडियो का सबसे खास हिस्सा", 78))
        candidates.append(_trim_to_length(f"शानदार हिंदी शॉर्ट #{clip_index} — {topic}", 78))
    else:
        if top_bigrams:
            candidates.append(_smart_capitalize(_trim_to_length(f"{top_bigrams[0].title()} — {topic}", 78)))
        if top_keywords:
            lead_kw = " & ".join(k.title() for k in top_keywords[:2])
            candidates.append(_smart_capitalize(_trim_to_length(f"{lead_kw} Moment — {topic}", 78)))
        candidates.append(_trim_to_length(f"{topic} — Highlight #{clip_index}", 78))

    return list(dict.fromkeys(c for c in candidates if c))


def _ensure_unique_title(
    candidates: list[str],
    used_titles: set[str],
    top_keywords: list[str],
    clip_index: int,
    is_hindi: bool,
) -> str:
    for cand in candidates:
        norm = cand.lower().strip()
        if norm not in used_titles:
            used_titles.add(norm)
            return cand

    base = candidates[0] if candidates else (f"SIGNAL311 हिंदी शॉर्ट #{clip_index}" if is_hindi else f"SIGNAL311 Highlight #{clip_index}")
    for kw in top_keywords:
        label = kw if is_hindi else kw.title()
        variant = _trim_to_length(f"{base} ({label})", 92)
        if variant.lower().strip() not in used_titles:
            used_titles.add(variant.lower().strip())
            return variant

    suffix_num = clip_index
    while True:
        part_word = "भाग" if is_hindi else "Part"
        variant = _trim_to_length(f"{base} — {part_word} {suffix_num}", 92)
        if variant.lower().strip() not in used_titles:
            used_titles.add(variant.lower().strip())
            return variant
        suffix_num += 1


def _build_hashtags(top_keywords: list[str], top_bigrams: list[str], is_hindi: bool) -> list[str]:
    if is_hindi:
        tags = ["#Shorts", "#SIGNAL311", "#हिन्दी", "#हिंदीशॉर्ट्स"]
        seen = {"shorts", "signal311", "हिन्दी", "हिंदीशॉर्ट्स"}
        for kw in top_keywords[:6]:
            clean_kw = re.sub(r"\s+", "", kw)
            if not clean_kw or len(clean_kw) < 2 or len(clean_kw) > 22:
                continue
            key = clean_kw.lower()
            if key in seen:
                continue
            seen.add(key)
            tags.append(f"#{clean_kw}")
            if len(tags) >= 7:
                break
        return tags

    tags = ["#Shorts", "#SIGNAL311"]
    seen = {"shorts", "signal311"}
    raw_pool = top_bigrams[:2] + top_keywords[:6]
    for item in raw_pool:
        parts = ENGLISH_WORD_RE.findall(item)
        if not parts:
            continue
        camel = "".join(p.capitalize() for p in parts)
        key = camel.lower()
        if key in seen or len(camel) < 3 or len(camel) > 22:
            continue
        seen.add(key)
        tags.append(f"#{camel}")
        if len(tags) >= 6:
            break
    return tags


def _build_search_tags(
    top_keywords: list[str],
    top_bigrams: list[str],
    source_name: str,
    is_hindi: bool,
) -> list[str]:
    """Build YouTube-API-safe search tags in Hindi (for Hindi clips) or English (for English clips)."""
    raw_tags: list[str] = []

    if is_hindi:
        raw_tags.extend(top_bigrams[:5])
        raw_tags.extend(top_keywords[:8])
        if top_keywords:
            raw_tags.append(f"{top_keywords[0]} शॉर्ट्स")
        raw_tags.extend([
            "हिंदी शॉर्ट्स",
            "हिन्दी वीडियो",
            "हिंदी ट्रेंडिंग",
            "hindi shorts",
            "youtube shorts",
            "SIGNAL311",
        ])
    else:
        topic = _clean_source_topic(source_name, is_hindi=False).lower()
        raw_tags.extend(top_bigrams[:5])
        raw_tags.extend(top_keywords[:8])
        if top_keywords:
            raw_tags.append(f"{top_keywords[0]} shorts")
        if topic and topic != "featured highlight" and len(topic) <= 28:
            raw_tags.append(topic)
        raw_tags.extend(["youtube shorts", "shorts", "SIGNAL311"])

    cleaned_tags: list[str] = []
    seen: set[str] = set()
    total_chars = 0

    for t in raw_tags:
        tag = re.sub(r"[<>\"#]+", "", _clean_whitespace(t)).strip()
        if not tag or len(tag) < 2 or len(tag) > 30:
            continue
        norm = tag.lower()
        if norm in seen:
            continue
        if total_chars + len(tag) + 2 > 460:
            break
        seen.add(norm)
        cleaned_tags.append(tag)
        total_chars += len(tag) + 2
        if len(cleaned_tags) >= 15:
            break

    return cleaned_tags


def _build_description(
    title: str,
    sentences: list[str],
    opening_hook: str,
    reason: str,
    hashtags: list[str],
    duration: float,
    is_hindi: bool,
) -> str:
    lines: list[str] = []

    if sentences:
        summary_parts = []
        char_budget = 0
        for s in sentences[:3]:
            formatted = _smart_capitalize(s, is_hindi=is_hindi)
            if not formatted.endswith((".", "!", "?", "।", "॥")):
                formatted += "।" if is_hindi else "."
            if char_budget + len(formatted) > 280 and summary_parts:
                break
            summary_parts.append(formatted)
            char_budget += len(formatted)
        lines.append(" ".join(summary_parts))
    elif opening_hook and not opening_hook.startswith("("):
        lines.append(_smart_capitalize(opening_hook, is_hindi=is_hindi))
    else:
        if is_hindi:
            lines.append(f"{title} ({int(round(duration))} सेकंड का खास शॉर्ट वीडियो)।")
        else:
            lines.append(f"{title} ({int(round(duration))}s highlight clip).")

    if is_hindi:
        lines.append("")
        lines.append("वीडियो को अंत तक देखें और ऐसे ही मज़ेदार व ट्रेंडिंग हिंदी शॉर्ट्स के लिए SIGNAL311 को सब्सक्राइब करें।")
        lines.append("SIGNAL311 — VIRAL • ENTERTAINMENT • TRENDING")
    else:
        if reason:
            lines.append("")
            lines.append(f"Highlight focus: {reason}")
        lines.append("")
        lines.append("Watch till the end and subscribe for more Shorts from SIGNAL311.")
        lines.append("SIGNAL311 — VIRAL • ENTERTAINMENT • TRENDING")

    lines.append("")
    lines.append(" ".join(hashtags))
    return "\n".join(lines).strip()


def generate_seo_package(
    clip_transcript: str,
    opening_hook: str,
    reason: str,
    source_name: str,
    clip_index: int,
    duration: float,
    used_titles: set[str] | None = None,
    language: str = "auto",
) -> dict[str, Any]:
    """
    Generate a unique, transcript-grounded YouTube SEO package matching the clip's
    language (Hindi SEO for Hindi videos, English SEO for English videos).
    """
    if used_titles is None:
        used_titles = set()

    is_hindi = _is_hindi_content(clip_transcript, opening_hook, language=language)
    sentences = _extract_sentences(clip_transcript)
    top_keywords, top_bigrams = _extract_keywords(
        clip_transcript, opening_hook, source_name, is_hindi=is_hindi
    )

    candidates = _pick_best_title_candidates(
        sentences=sentences,
        opening_hook=opening_hook,
        top_keywords=top_keywords,
        top_bigrams=top_bigrams,
        source_name=source_name,
        clip_index=clip_index,
        is_hindi=is_hindi,
    )
    title = _ensure_unique_title(
        candidates, used_titles, top_keywords, clip_index, is_hindi=is_hindi
    )
    hashtags = _build_hashtags(top_keywords, top_bigrams, is_hindi=is_hindi)
    tags = _build_search_tags(top_keywords, top_bigrams, source_name, is_hindi=is_hindi)
    description = _build_description(
        title=title,
        sentences=sentences,
        opening_hook=opening_hook,
        reason=reason,
        hashtags=hashtags,
        duration=duration,
        is_hindi=is_hindi,
    )

    return {
        "language": "hi" if is_hindi else "en",
        "title": title,
        "description": description,
        "hashtags": hashtags,
        "hashtags_text": " ".join(hashtags),
        "tags": tags,
        "tags_text": ", ".join(tags),
        "keywords": top_keywords[:8],
        "generated_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
    }


def save_clip_seo(seo_package: dict[str, Any], seo_dir: Path, clip_stem: str) -> Path:
    seo_dir.mkdir(parents=True, exist_ok=True)
    out_path = seo_dir / f"{clip_stem}_seo.json"
    out_path.write_text(json.dumps(seo_package, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def collect_existing_titles(jobs: list[dict[str, Any]]) -> set[str]:
    existing: set[str] = set()
    for job in jobs:
        for clip in job.get("clips", []):
            title = clip.get("seo", {}).get("title", "")
            if title:
                existing.add(title.lower().strip())
    return existing