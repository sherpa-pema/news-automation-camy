"""Category inference, URL normalization, tagging, scoring, and news digest writing.

Zero imports from src.agents.*.
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
import zoneinfo

from src.utils.editor_cluster import _compile_word_boundary_re, extract_canonical_entities, tokenize
from src.utils.manifest import load_manifest, save_manifest, update_stage_status
from src.utils.nepali_date import today_npt
from src.utils.office_events import emit_office_event
from src.utils.schema_validate import validate_contract

KATHMANDU_TZ = zoneinfo.ZoneInfo("Asia/Kathmandu")

TRACKING_QUERY_PARAMS: set[str] = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "ref",
    "ref_src",
    "_ga",
    "action_object_map",
    "action_type_map",
    "action_ref_map",
}

DEFAULT_PRIORITY_TAGS: set[str] = {
    "cover",
    "breaking news",
    "breaking",
    "top story",
    "top stories",
    "exclusive",
    "trending",
    "featured",
    "मुख्य समाचार",
    "ब्रेकिङ",
}

AVAILABLE_CATEGORIES: dict[str, tuple[str, str, list[str]]] = {
    "1": ("headlines", "Headlines & Breaking News", ["breaking", "top stories", "cover", "exclusive"]),
    "2": ("politics", "National Politics", ["politics", "government", "parliament", "elections", "rajniti"]),
    "3": ("society_local", "Society & Local News", ["society", "local", "education", "transport", "disaster", "crime", "weather", "environment"]),
    "4": ("business_economics", "Business & Economics", ["business", "economy", "market", "finance", "trade"]),
    "5": ("health", "Health & Medicine", ["health", "hospital", "medical", "disease", "vaccine"]),
    "6": ("culture_entertainment", "Culture & Entertainment", ["culture", "festival", "heritage", "cinema", "arts", "tourism"]),
    "7": ("science_technology", "Science & Technology", ["technology", "telecom", "cyber", "ai", "digital", "science"]),
    "8": ("sports", "Sports", ["sports", "cricket", "football", "athletics", "tournament"]),
    "9": ("international", "International News", ["international", "world", "foreign", "global", "diplomacy"]),
}

CATEGORY_ALIAS_MAP: dict[str, set[str]] = {
    "headlines": {"headlines", "breaking", "top_stories", "cover", "exclusive"},
    "politics": {"politics", "national_politics", "political", "government", "parliament"},
    "national_politics": {"politics", "national_politics", "political", "government", "parliament"},
    "society_local": {"society_local", "society", "local", "education", "transport", "disaster", "crime", "weather", "environment", "climate"},
    "society": {"society_local", "society"},
    "local": {"society_local", "local"},
    "transport": {"society_local", "transport"},
    "disaster": {"society_local", "disaster"},
    "crime": {"society_local", "crime"},
    "weather": {"society_local", "weather"},
    "environment": {"society_local", "environment"},
    "climate": {"society_local", "climate"},
    "business_economics": {"business_economics", "economy", "business", "market", "finance"},
    "economy": {"business_economics", "economy"},
    "business": {"business_economics", "economy", "business"},
    "health": {"health", "medical"},
    "culture_entertainment": {"culture_entertainment", "culture", "entertainment", "tourism"},
    "culture": {"culture_entertainment", "culture"},
    "entertainment": {"culture_entertainment", "entertainment"},
    "tourism": {"culture_entertainment", "tourism"},
    "science_technology": {"science_technology", "technology", "science", "tech"},
    "technology": {"science_technology", "technology", "tech"},
    "science": {"science_technology", "science"},
    "sports": {"sports", "sport", "cricket", "football", "athletics"},
    "sport": {"sports", "sport"},
    "international": {"international", "world", "foreign", "global"},
    "world": {"international", "world", "foreign", "global"},
}

TAG_CATEGORY_MAP: dict[str, str] = {
    "politics": "politics",
    "political": "politics",
    "rajniti": "politics",
    "राजनीति": "politics",
    "प्रदेश": "politics",
    "economy": "economy",
    "economic": "economy",
    "business": "economy",
    "market": "economy",
    "money": "economy",
    "finance": "economy",
    "अर्थ": "economy",
    "अर्थतन्त्र": "economy",
    "बजार": "economy",
    "disaster": "disaster",
    "accident": "disaster",
    "earthquake": "disaster",
    "flood": "disaster",
    "landslide": "disaster",
    "विपद्": "disaster",
    "दुर्घटना": "disaster",
    "weather": "weather",
    "मौसम": "weather",
    "climate": "climate",
    "environment": "environment",
    "climate-environment": "environment",
    "वातावरण": "environment",
    "health": "health",
    "स्वास्थ्य": "health",
    "hospital": "health",
    "medical": "health",
    "medicine": "health",
    "disease": "health",
    "transport": "transport",
    "यातायात": "transport",
    "crime": "crime",
    "अपराध": "crime",
    "tourism": "tourism",
    "पर्यटन": "tourism",
    "technology": "technology",
    "tech": "technology",
    "science": "technology",
    "प्रविधि": "technology",
    "society": "society",
    "social": "society",
    "education": "society",
    "culture": "culture",
    "cultural": "culture",
    "संस्कृति": "culture",
    "कला": "entertainment",
    "साहित्य": "culture",
    "cinema": "entertainment",
    "film": "entertainment",
    "movie": "entertainment",
    "चलचित्र": "entertainment",
    "समाज": "society",
    "शिक्षा": "society",
    "sports": "sports",
    "sport": "sports",
    "cricket": "sports",
    "football": "sports",
    "खेलकुद": "sports",
    "खेल": "sports",
    "world": "world",
    "international": "world",
    "foreign": "world",
    "global": "world",
    "diplomacy": "world",
    "विदेश": "world",
    "अन्तर्राष्ट्रिय": "world",
    "entertainment": "entertainment",
    "मनोरञ्जन": "entertainment",
}

GENERIC_URL_SEGMENTS: set[str] = {
    "news",
    "story",
    "stories",
    "id",
    "nepal",
    "kathmandu",
    "national",
    "article",
    "articles",
    "post",
    "detail",
    "en",
    "ne",
}

EXTRA_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "politics": ["सरकार", "संसद", "मन्त्री", "प्रधानमन्त्री", "निर्वाचन", "दल", "अध्यक्ष", "सांसद", "प्रदेश", "मन्त्रिपरिषद्"],
    "economy": ["अर्थतन्त्र", "बजेट", "बैंक", "सेयर", "नेप्से", "राजस्व", "कर", "व्यापार", "निर्यात", "आयात", "मुद्रास्फीति"],
    "disaster": ["दुर्घटना", "मृत्यु", "घाइते", "पहिरो", "बाढी", "भूकम्प", "आगलागी", "इभी", "accident", "killed", "injured"],
    "weather": ["वर्षा", "मौसम", "हिमपात", "तापक्रम", "चिसो", "गर्मी", "हावाहुरी"],
    "health": [
        "health", "hospital", "doctor", "patient", "disease", "vaccine", "vaccination", "medicine", "medical",
        "diabetes", "blood pressure", "hypertension", "maternity", "heart", "cardiac", "trauma", "respiratory",
        "ebola", "rabies", "encephalitis", "dengue", "cancer", "clinic", "nurse", "nutrition", "mental health",
        "tuberculosis", "malaria", "surgery", "blood bank", "micronutrients", "energy drinks", "food safety",
        "स्वास्थ्य", "अस्पताल", "चिकित्सक", "बिरामी", "खोप", "रोग", "संक्रमण", "औषधि",
    ],
    "crime": ["प्रहरी", "पक्राउ", "ठगी", "भ्रष्टाचार", "तस्करी", "अनुसन्धान", "मुद्दा", "अदालत"],
    "sports": [
        "sports", "cricket", "football", "soccer", "basketball", "volleyball", "badminton",
        "athletics", "match", "matches", "tournament", "league", "championship", "playoff",
        "qualifier", "semifinal", "semi-final", "quarter-final", "stadium", "npl", "ipl",
        "world cup", "gold cup", "hat-trick", "wicket", "wickets", "batting", "bowling",
        "goal", "goals", "medal",
        "क्रिकेट", "फुटबल", "खेल", "खेलकुद", "खेलाडी", "रन", "विकेट", "लिग", "प्रतियोगिता", "जित",
    ],
    "world": ["iran", "ukraine", "russia", "china", "india", "usa", "united states", "europe", "gaza", "israel", "अमेरिका", "भारत", "चीन", "रुस", "युक्रेन", "विदेश", "अन्तर्राष्ट्रिय"],
    "international": ["iran", "ukraine", "russia", "china", "india", "usa", "united states", "europe", "gaza", "israel", "foreign", "global", "अमेरिका", "भारत", "चीन", "रुस", "युक्रेन", "विदेश", "अन्तर्राष्ट्रिय", "संयुक्त राष्ट्रसंघ"],
    "tourism": ["पर्यटन", "पर्यटक", "पर्वतारोहण", "होटल", "विमानस्थल"],
    "technology": ["प्रविधि", "इन्टरनेट", "साइबर", "डिजिटल", "सफ्टवेयर"],
    "society": ["शिक्षा", "विद्यालय", "विश्वविद्यालय", "समुदाय", "स्थानीय"],
    "culture": ["संस्कृति", "पर्व", "चाड", "दशैं", "तिहार", "छठ", "सम्पदा", "साहित्य"],
    "entertainment": ["मनोरञ्जन", "चलचित्र", "फिल्म", "सिनेमा", "कलाकार", "गीत", "संगीत"],
}


def normalize_url(url: str) -> str:
    """Normalizes an article URL by removing tracking query parameters and fragments."""
    if not url:
        return ""
    parsed = urlparse(url.strip())
    query_tuples = parse_qsl(parsed.query, keep_blank_values=False)
    filtered_queries = [(k, v) for k, v in query_tuples if k.lower() not in TRACKING_QUERY_PARAMS]
    clean_query = urlencode(filtered_queries)

    path = parsed.path
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    return urlunparse((
        parsed.scheme.lower(),
        parsed.netloc.lower(),
        path,
        parsed.params,
        clean_query,
        "",
    ))


def canonical_url_key(url: str) -> str:
    """Returns a scheme- and www-agnostic deduplication key for an article URL."""
    norm = normalize_url(url)
    if not norm:
        return ""
    parsed = urlparse(norm)
    netloc = parsed.netloc
    if netloc.startswith("www."):
        netloc = netloc[4:]
    key = f"{netloc}{parsed.path}"
    if parsed.query:
        key = f"{key}?{parsed.query}"
    return key


def clean_title(title: str) -> str:
    """Normalizes a headline for duplicate detection."""
    t = re.sub(r"[^\w\s]", "", title.lower())
    return " ".join(t.split())


def normalize_language_code(lang: str | None) -> str:
    """Normalizes a language string to ISO 639-1 two-letter code ('en', 'ne')."""
    if not lang:
        return "en"
    clean = lang.strip().lower()
    if clean in ("english", "en", "en-us", "en-gb"):
        return "en"
    if clean in ("nepali", "ne", "nep"):
        return "ne"
    return clean[:2]


def is_duplicate_title(title: str, existing_titles: list[str], threshold: float = 0.9) -> bool:
    """Checks if a title is nearly identical to any previously ingested title."""
    target_clean = clean_title(title)
    if not target_clean:
        return False
    for existing in existing_titles:
        ex_clean = clean_title(existing)
        ratio = difflib.SequenceMatcher(None, target_clean, ex_clean).ratio()
        if ratio >= threshold:
            return True
    return False


def extract_entry_tags(entry: Any) -> list[str]:
    """Extracts deduplicated RSS category/tag strings from a feedparser entry."""
    if not entry:
        return []
    raw = entry.get("tags") if isinstance(entry, dict) else getattr(entry, "tags", None)
    if not raw:
        return []
    seen: set[str] = set()
    tags: list[str] = []
    for item in raw:
        term = item.get("term") if isinstance(item, dict) else getattr(item, "term", None)
        if not term and isinstance(item, dict):
            term = item.get("label")
        if term:
            clean = str(term).strip()
            key = clean.lower()
            if clean and key not in seen:
                seen.add(key)
                tags.append(clean)
    return tags


def compute_importance_hint(
    feed_position: int | None,
    raw_tags: list[str] | None = None,
    priority_tags: set[str] | list[str] | None = None,
) -> float:
    """Computes a 0.0-1.0 importance hint from feed position decay and priority tags."""
    if feed_position is not None and feed_position >= 1:
        pos_score = 0.60 * math.exp(-0.12 * (feed_position - 1))
    else:
        pos_score = 0.15

    prio_set = {t.strip().lower() for t in (priority_tags or DEFAULT_PRIORITY_TAGS) if str(t).strip()}
    matched = 0
    for tag in raw_tags or []:
        t_low = tag.strip().lower()
        if t_low in prio_set or any(p in t_low for p in prio_set):
            matched += 1

    tag_boost = 0.35 if matched == 1 else (0.40 if matched >= 2 else 0.0)
    return round(min(1.0, pos_score + tag_boost), 3)


def _keyword_matches(kw: str, text_lower: str) -> bool:
    """Matches ASCII keywords on word boundaries to prevent substring false positives."""
    kw_l = kw.strip().lower()
    if not kw_l:
        return False
    if kw_l.isascii():
        return bool(_compile_word_boundary_re(kw_l).search(text_lower))
    return kw_l in text_lower


def infer_category_hint(
    url: str,
    title: str,
    text_summary: str,
    raw_tags: list[str] | None = None,
    editor_categories: dict[str, list[str]] | None = None,
) -> str:
    """Infers a canonical topic category from RSS tags, URL section, and keywords."""
    # Tier 1: RSS tags
    for tag in raw_tags or []:
        t_low = tag.strip().lower()
        if t_low in DEFAULT_PRIORITY_TAGS or t_low in ("exclusive", "breaking news", "cover"):
            continue
        if t_low in TAG_CATEGORY_MAP:
            return TAG_CATEGORY_MAP[t_low]
        for key, cat in TAG_CATEGORY_MAP.items():
            if _keyword_matches(key, t_low):
                return cat

    # Tier 2: URL section slug
    if url:
        path_parts = [p.lower() for p in urlparse(url).path.split("/") if p]
        for seg in path_parts[:2]:
            if seg.isdigit() or seg in GENERIC_URL_SEGMENTS:
                continue
            if seg.startswith("province-"):
                return "politics"
            if seg in TAG_CATEGORY_MAP:
                return TAG_CATEGORY_MAP[seg]
            for key, cat in TAG_CATEGORY_MAP.items():
                if _keyword_matches(key, seg):
                    return cat

    # Tier 3: Keyword scoring
    combined = f"{title} {text_summary}".lower()
    merged_kws: dict[str, set[str]] = {}
    for cat, kws in (editor_categories or {}).items():
        merged_kws.setdefault(cat, set()).update(str(k).strip().lower() for k in kws if str(k).strip())
    for cat, kws in EXTRA_CATEGORY_KEYWORDS.items():
        merged_kws.setdefault(cat, set()).update(str(k).strip().lower() for k in kws if str(k).strip())

    best_cat = "other"
    best_score = 0
    for cat, kws in merged_kws.items():
        score = sum(1 for kw in kws if _keyword_matches(kw, combined))
        if score > best_score:
            best_score = score
            best_cat = cat

    return best_cat


def article_matches_categories(
    category_hint: str | None,
    raw_tags: list[str] | None = None,
    feed_position: int | None = None,
    importance_hint: float | None = None,
    title: str = "",
    selected_categories: set[str] | None = None,
) -> bool:
    """Checks whether an article matches the user-selected categories."""
    if not selected_categories or "all" in selected_categories:
        return True

    # 1. Check headlines
    if "headlines" in selected_categories:
        if feed_position is not None and feed_position <= 3:
            return True
        if importance_hint is not None and importance_hint >= 0.8:
            return True
        for t in raw_tags or []:
            t_low = t.lower()
            if t_low in DEFAULT_PRIORITY_TAGS or "break" in t_low or "exclusive" in t_low:
                return True
        title_low = title.lower()
        if any(kw in title_low for kw in ("breaking", "urgent", "ताजा", "विशेष", "मुख्य समाचार")):
            return True

    # 2. Check category hint & aliases
    cat = (category_hint or "other").strip().lower()
    for sel in selected_categories:
        if sel == "headlines":
            continue
        allowed_aliases = CATEGORY_ALIAS_MAP.get(sel, {sel})
        if cat in allowed_aliases:
            return True
        for t in raw_tags or []:
            if t.lower() in allowed_aliases:
                return True

    return False


def parse_category_input(user_input: str) -> list[str]:
    """Parses user input string into canonical category keys."""
    raw = user_input.strip().lower()
    if not raw or raw in ("a", "all"):
        return ["all"]

    tokens = [t.strip() for t in re.split(r"[,;\s]+", raw) if t.strip()]
    selected: list[str] = []
    num_to_cat = {k: v[0] for k, v in AVAILABLE_CATEGORIES.items()}

    for tok in tokens:
        if tok in num_to_cat:
            cat = num_to_cat[tok]
            if cat not in selected:
                selected.append(cat)
        elif tok in ("a", "all"):
            return ["all"]
        else:
            matched = False
            for slug, label, _ in AVAILABLE_CATEGORIES.values():
                if tok == slug or tok in label.lower():
                    if slug not in selected:
                        selected.append(slug)
                    matched = True
                    break
            if not matched and tok:
                if tok not in selected:
                    selected.append(tok)

    return selected or ["headlines"]


def prompt_category_selection(
    category_counts: dict[str, int] | None = None,
    interactive: bool | None = None,
    target_date: str | None = None,
) -> list[str]:
    """Presents category menu to user, falling back to headlines in automated mode."""
    is_auto = False
    if interactive is False:
        is_auto = True
    elif interactive is None:
        is_auto = not sys.stdin.isatty() or bool(os.getenv("PYTEST_CURRENT_TEST"))

    if is_auto:
        print("[AUTOMATED] Automated run detected: falling back to Headlines & Breaking News.")
        return ["headlines"]

    print("\n" + "=" * 65)
    print(f" Nepal News Bot — Category Selection ({target_date or 'Today'})")
    print("=" * 65)
    print("Select categories to scrape:")
    for num, (slug, label, _) in AVAILABLE_CATEGORIES.items():
        count_str = f" ({category_counts.get(slug, 0)} items)" if category_counts else ""
        print(f"  [{num}] {label:<26}{count_str}")
    print("  [A] All Categories")
    print("-" * 65)
    print("Enter choice (e.g. 1,2,5 or 'politics,health', [Enter] = Headlines): ", end="", flush=True)

    try:
        choice = sys.stdin.readline()
        if not choice:
            print("\n[AUTOMATED] No input received: falling back to Headlines & Breaking News.")
            return ["headlines"]
        res = parse_category_input(choice)
        print(f"-> Selected: {', '.join(res)}\n")
        return res
    except (OSError, UnicodeDecodeError):
        print("\n[AUTOMATED] Input error: falling back to Headlines & Breaking News.")
        return ["headlines"]


def compute_priority_score(
    age_hours: float | None,
    feed_position: int | None,
    raw_tags: list[str] | None,
    source_trust: float,
    priority_tags: list[str] | set[str] | None = None,
) -> float:
    """Computes a 0.0-1.0 priority score balancing recency, feed position, tags, and source trust."""
    recency = math.exp(-max(0.0, float(age_hours)) / 12.0) if age_hours is not None else 0.5

    pos = feed_position if (feed_position is not None and feed_position >= 1) else 10
    pos_score = 1.0 / math.log2(max(1, pos) + 1.0)

    tags_score = 0.0
    if raw_tags and priority_tags:
        p_set = {t.lower().strip() for t in priority_tags if str(t).strip()}
        for rt in raw_tags:
            rt_low = rt.lower().strip()
            if rt_low in p_set or any(p in rt_low for p in p_set):
                tags_score = 1.0
                break

    trust_score = max(0.0, min(1.0, float(source_trust)))
    raw_score = 0.45 * recency + 0.30 * pos_score + 0.15 * tags_score + 0.10 * trust_score
    return round(max(0.0, min(1.0, raw_score)), 3)


def write_news_md(
    file_path: Path,
    articles: list[dict[str, Any]],
    run_date: str,
    stats: dict[str, dict[str, Any]],
    degraded: bool = False,
    min_eligible: int = 6,
    selected_categories: list[str] | set[str] | None = None,
) -> None:
    """Writes the human-readable news.md digest grouped by source."""
    sel_cats = list(selected_categories or ["headlines"])
    lines = [
        f"# Daily News Digest — {run_date}",
        "> Automated ingestion by `nepal-news-bot` Scraper Agent.",
        "",
    ]
    if degraded:
        lines.extend([
            f"> **DEGRADED INGEST**: Bulletin ingested under degraded conditions ({len(articles)} eligible stories, target {min_eligible}).",
            "",
        ])
    lines.extend([
        "## Ingestion Summary",
        f"- **Selected Categories**: {', '.join(sel_cats)}",
        f"- **Total Articles Available**: {len(articles)}",
        f"- **Total Words**: {sum(a.get('word_count', 0) for a in articles):,}",
        "",
        "### Per-Source Breakdown",
    ])

    for src, s in stats.items():
        extra_parts: list[str] = []
        if s.get("newest_age_hours") is not None:
            extra_parts.append(f"newest: {s['newest_age_hours']}h")
        if s.get("avg_latency_ms") is not None:
            extra_parts.append(f"avg_lat: {s['avg_latency_ms']}ms")
        drop_reasons = s.get("drop_reasons") or {}
        non_zero_drops = ", ".join(f"{k}={v}" for k, v in drop_reasons.items() if v)
        if non_zero_drops:
            extra_parts.append(f"drops: {non_zero_drops}")
        suffix = f" [{'; '.join(extra_parts)}]" if extra_parts else ""
        lines.append(
            f"- **{src}**: {s.get('extracted_ok', 0)} kept "
            f"(found: {s.get('found', 0)}, dropped: {s.get('dropped', 0)}){suffix}"
        )

    lines.extend(["", "---", ""])

    grouped: dict[str, list[dict[str, Any]]] = {}
    for a in articles:
        grouped.setdefault(a["source"], []).append(a)

    for src, items in grouped.items():
        lines.append(f"## {src} ({len(items)} stories)")
        lines.append("")
        for idx, item in enumerate(items, 1):
            pub = item.get("published_at") or "Date not specified"
            date_conf = item.get("date_confidence", "exact" if item.get("published_at") else "missing")
            date_warn = " [DATE UNVERIFIED]" if date_conf == "missing" else ""
            lines.append(f"### {idx}. {item['title']}")
            lines.append(f"- **URL**: [{item['url']}]({item['url']})")
            lines.append(
                f"- **Published**: `{pub}` ({date_conf}{date_warn}) | "
                f"**Lang**: `{item.get('language', 'en')}` | **Words**: {item.get('word_count', 0)}"
            )
            lines.append(
                f"- **Signals**: cat=`{item.get('category_hint', 'other')}` | "
                f"imp=`{item.get('importance_hint', 0.0)}` | prio=`{item.get('priority_score', 0.0)}` | pos=`#{item.get('feed_position')}` | "
                f"trust=`{item.get('source_trust', 0.70)}` | tags=`{item.get('raw_tags', [])}`"
            )
            lines.append("")
            lines.append(f"{item['text_summary']}")
            lines.append("")
        lines.append("---")
        lines.append("")

    file_path.write_text("\n".join(lines), encoding="utf-8")


def resolve_section_sources(
    active_sources: list[dict[str, Any]],
    selected_cats: list[str],
    lookback_hours: float | None,
) -> list[dict[str, Any]]:
    """Expands active sources with dedicated category section feeds when specific topics are selected."""
    topic_cats = [c for c in selected_cats if c not in ("all", "headlines")]
    if not topic_cats:
        return active_sources

    extra_section_sources: list[dict[str, Any]] = []
    for src in active_sources:
        cat_feeds = src.get("category_feeds") or {}
        if not isinstance(cat_feeds, dict):
            continue
        for cat_key in topic_cats:
            feed_cfg = cat_feeds.get(cat_key)
            if not isinstance(feed_cfg, dict) or not feed_cfg.get("url"):
                continue
            sec_method = feed_cfg.get("method", "rss")
            sec_src = dict(src)
            sec_src["name"] = f"{src['name']} ({cat_key})"
            sec_src["publisher_name"] = src["name"]
            sec_src["method"] = sec_method
            sec_src["max_articles"] = int(feed_cfg.get("max_articles", 10))
            sec_src["forced_category"] = cat_key
            if sec_method == "rss":
                sec_src["rss"] = feed_cfg["url"]
            else:
                sec_src["homepage"] = feed_cfg["url"]
                sec_src["rss"] = None
            if lookback_hours is None:
                sec_src["lookback_seconds_override"] = 14 * 24 * 3600
            extra_section_sources.append(sec_src)

    return extra_section_sources + active_sources if extra_section_sources else active_sources


def deduplicate_scraped_articles(
    ordered_results: list[tuple[str, list[dict[str, Any]], dict[str, Any], str | None]],
    entity_aliases: dict[str, list[str]],
    dedupe_mode: str = "url",
    logger: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
    """Deduplicates articles within and across sources, preserving multi-source coverage."""
    all_articles: list[dict[str, Any]] = []
    per_source_stats: dict[str, dict[str, Any]] = {}
    source_errors: dict[str, str] = {}
    seen_urls: set[str] = set()

    for name, src_articles, stats, err in ordered_results:
        per_source_stats[name] = stats
        if err:
            source_errors[name] = err

        for cand in src_articles:
            cand["_feed_name"] = name
            cand_key = canonical_url_key(cand.get("url", ""))
            if cand_key and cand_key in seen_urls:
                stats["dropped"] += 1
                stats["extracted_ok"] = max(0, stats["extracted_ok"] - 1)
                stats["drop_reasons"]["dup_url"] += 1
                continue

            cand_source = cand.get("source", "")
            cand_tokens = tokenize(f"{cand.get('title', '')} {cand.get('text_summary', '')}")
            text_combo = f"{cand.get('title', '')} {cand.get('text_summary', '')}"
            cand_entities = extract_canonical_entities(text_combo, entity_aliases=entity_aliases)
            dup_match_idx = -1

            for idx, existing in enumerate(all_articles):
                if existing.get("source", "") != cand_source:
                    continue
                if is_duplicate_title(cand.get("title", ""), [existing.get("title", "")], threshold=0.9):
                    dup_match_idx = idx
                    break
                if "token" in dedupe_mode:
                    exist_tokens = tokenize(f"{existing.get('title', '')} {existing.get('text_summary', '')}")
                    exist_combo = f"{existing.get('title', '')} {existing.get('text_summary', '')}"
                    exist_entities = extract_canonical_entities(exist_combo, entity_aliases=entity_aliases)
                    overlap = (len(cand_tokens & exist_tokens) / len(cand_tokens | exist_tokens)) if (cand_tokens | exist_tokens) else 0.0
                    if overlap >= 0.35 and bool(cand_entities & exist_entities):
                        dup_match_idx = idx
                        break

            if dup_match_idx != -1:
                existing = all_articles[dup_match_idx]
                cand_trust = float(cand.get("source_trust", 0.70))
                exist_trust = float(existing.get("source_trust", 0.70))
                cand_pub = cand.get("published_at") or ""
                exist_pub = existing.get("published_at") or ""

                if (cand_trust > exist_trust) or (cand_trust == exist_trust and cand_pub > exist_pub):
                    loser = existing
                    loser_src = loser.get("source", "")
                    loser_feed = loser.get("_feed_name") or loser_src
                    target_stat = per_source_stats.get(loser_feed)
                    if not target_stat:
                        for pk, pv in per_source_stats.items():
                            if pk == loser_src or pk.startswith(f"{loser_src} ("):
                                target_stat = pv
                                break
                    if target_stat:
                        target_stat["dropped"] += 1
                        target_stat["extracted_ok"] = max(0, target_stat["extracted_ok"] - 1)
                        target_stat["drop_reasons"]["dup_story"] += 1
                    if logger:
                        logger.info(f"Same-source duplicate: '{cand['title']}' ({cand['source']}) supersedes '{loser['title']}'")
                    if cand_key:
                        seen_urls.add(cand_key)
                    all_articles[dup_match_idx] = cand
                else:
                    cand_src = cand.get("source", "")
                    cand_stat = per_source_stats.get(name) or per_source_stats.get(cand_src)
                    if not cand_stat:
                        for pk, pv in per_source_stats.items():
                            if pk == cand_src or pk.startswith(f"{cand_src} ("):
                                cand_stat = pv
                                break
                    if cand_stat:
                        cand_stat["dropped"] += 1
                        cand_stat["extracted_ok"] = max(0, cand_stat["extracted_ok"] - 1)
                        cand_stat["drop_reasons"]["dup_story"] += 1
                    if logger:
                        logger.info(f"Same-source duplicate: '{existing['title']}' retained over '{cand['title']}'")
                    continue
            else:
                if cand_key:
                    seen_urls.add(cand_key)
                all_articles.append(cand)

    for a in all_articles:
        a.pop("_feed_name", None)
    return all_articles, per_source_stats, source_errors


def scan_feed_categories(
    agent: Any,
    active_sources: list[dict[str, Any]],
    user_agent: str,
    delay_seconds: float,
    ref_time: datetime,
) -> dict[str, int]:
    """Scans active RSS feeds to estimate category availability before prompt."""
    import feedparser as fp
    counts: dict[str, int] = {slug: 0 for slug, _, _ in AVAILABLE_CATEGORIES.values()}
    editor_cats = agent._load_editor_categories()
    prio_tags = agent._runtime_settings.get("priority_tags")

    for src in active_sources:
        if src.get("method", "rss") != "rss" or not src.get("rss"):
            continue
        rss_url = src["rss"]
        allowed, _ = agent._check_robots_for_url(rss_url, user_agent, delay_seconds)
        if not allowed:
            continue
        try:
            resp = agent.fetch_with_retry(rss_url, user_agent, delay_seconds, timeout=5)
            if not resp or resp.status_code != 200:
                continue
            feed = fp.parse(resp.content)
            for pos, entry in enumerate(feed.entries or [], 1):
                raw_url = getattr(entry, "link", "")
                title = getattr(entry, "title", "").strip()
                if not raw_url or not title:
                    continue
                norm_url = normalize_url(raw_url)
                raw_tags = extract_entry_tags(entry)
                summary = getattr(entry, "summary", "") or getattr(entry, "description", "") or ""
                cat_hint = infer_category_hint(norm_url, title, summary, raw_tags=raw_tags, editor_categories=editor_cats)
                imp = compute_importance_hint(pos, raw_tags=raw_tags, priority_tags=prio_tags)
                for slug, _, _ in AVAILABLE_CATEGORIES.values():
                    if article_matches_categories(cat_hint, raw_tags, pos, imp, title, {slug}):
                        counts[slug] = counts.get(slug, 0) + 1
        except Exception:
            continue
    return counts


def save_scraper_outputs(
    agent: Any,
    articles: list[dict[str, Any]],
    per_source_stats: dict[str, dict[str, Any]],
    errors: dict[str, str],
    degraded_pass: bool,
    degradation_reasons: list[str],
    target_date: str | None,
    min_eligible: int,
    manifest: dict[str, Any],
) -> list[str]:
    """Validates schema, persists raw outputs, updates manifest, and emits health events."""
    from datetime import datetime

    if degraded_pass:
        for art in articles:
            art["degraded_run"] = True

    for src_name, src_stats in per_source_stats.items():
        emit_office_event(
            agent.run_dir, "scraper_source_health", stage="scraper",
            status="error" if src_name in errors else "ok",
            message=errors.get(src_name) or f"{src_name}: {src_stats.get('extracted_ok', 0)} articles",
            extra={"source": src_name, **src_stats},
        )

    is_valid, validation_err = validate_contract(articles, agent.schema_contract_path)
    if not is_valid:
        raise ValueError(f"articles.json schema validation failed: {validation_err}")

    raw_dir = agent.run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    articles_file = raw_dir / "articles.json"
    with open(articles_file, "w", encoding="utf-8") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)

    news_md_file = raw_dir / "news.md"
    agent._write_news_md(news_md_file, articles, target_date or str(datetime.now().date()), per_source_stats, degraded=degraded_pass, min_eligible=min_eligible)

    output_files = ["raw/articles.json", "raw/news.md"]
    scraper_metrics = {
        "total_articles": len(articles), "total_words": sum(a.get("word_count", 0) for a in articles),
        "selected_categories": getattr(agent, "selected_categories", ["headlines"]),
        "per_source_stats": per_source_stats, "degraded": degraded_pass,
        "degradation_reasons": degradation_reasons, "robots_fallback_allowed": agent.allow_robots_fallback,
    }
    manifest["selected_categories"] = getattr(agent, "selected_categories", ["headlines"])
    if "stages" in manifest and "scraper" in manifest["stages"]:
        update_stage_status(manifest, "scraper", manifest["stages"]["scraper"].get("status", "running"), output_files=output_files, source_errors=errors if errors else None, metrics=scraper_metrics)

    manifest_file = agent.run_dir / "manifest.json"
    if manifest_file.exists():
        m = load_manifest(manifest_file)
        update_stage_status(m, "scraper", "done", output_files=output_files, source_errors=errors if errors else None, metrics=scraper_metrics)
        save_manifest(m, manifest_file)

    agent.logger.info(f"Scraper Agent completed successfully with {len(articles)} articles (degraded={degraded_pass}).")
    return output_files


def run_scraper_cli(agent_cls: type) -> int:
    """Executes the standalone scraper CLI."""
    parser = argparse.ArgumentParser(description="Run Scraper Agent independently.")
    parser.add_argument("--date", default=today_npt(), help="Target run date (YYYY-MM-DD)")
    parser.add_argument("--source", default=None, help="Limit scraping to one specific source name")
    parser.add_argument("--dry-run", action="store_true", help="Fetch and parse without saving outputs to disk")
    parser.add_argument("--backfill", action="store_true", help="Anchor lookback window to 23:59:59 of target date")
    parser.add_argument("--lookback-hours", type=float, default=None, help="Lookback window in hours")
    parser.add_argument("--allow-robots-fallback", action="store_true", help="Allow scraping even if robots.txt unavailable")
    parser.add_argument("--force-source", default=None, help="Bypass circuit breaker and force scraping specific source")
    parser.add_argument("--categories", default=None, help="Comma-separated categories to scrape")
    parser.add_argument("--automated", action="store_true", help="Run in automated mode without interactive prompt")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent
    run_dir = repo_root / "data" / "runs" / args.date

    scraper = agent_cls(
        run_dir=run_dir,
        backfill=args.backfill,
        lookback_hours=args.lookback_hours,
        allow_robots_fallback=args.allow_robots_fallback,
        force_source=args.force_source,
        categories=args.categories,
        interactive=False if args.automated else None,
    )
    articles, stats, _ = scraper.scrape_all(target_date=args.date, source_filter=args.source, backfill=args.backfill, lookback_hours=args.lookback_hours)

    if not args.dry_run:
        is_valid, err = validate_contract(articles, scraper.schema_contract_path)
        if not is_valid:
            print(f"[ERROR] Schema validation failed: {err}")
            return 1
        raw_dir = run_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        with open(raw_dir / "articles.json", "w", encoding="utf-8") as f:
            json.dump(articles, f, indent=2, ensure_ascii=False)
        scraper._write_news_md(raw_dir / "news.md", articles, args.date, stats)
    return 0

