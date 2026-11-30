"""HTML/RSS feed parsing, date extraction, and article content extractors.

Zero imports from src.agents.*.
Enforces Rule 1 (Stage Isolation) and Rule 3 (Explicit Error Handling).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
from urllib.parse import urljoin, urlparse
import yaml

from bs4 import BeautifulSoup
import dateparser
import feedparser
import trafilatura

from src.utils.editor_cluster import is_advertisement, is_thin_story
from src.utils.nepali_date import parse_nepali_date
from src.utils.scraper_enrich import (
    DEFAULT_PRIORITY_TAGS,
    KATHMANDU_TZ,
    article_matches_categories,
    canonical_url_key,
    compute_importance_hint,
    compute_priority_score,
    extract_entry_tags,
    infer_category_hint,
    is_duplicate_title,
    normalize_language_code,
    normalize_url,
    parse_category_input,
    prompt_category_selection,
    resolve_section_sources,
    scan_feed_categories,
)

logger = logging.getLogger("scraper.parsers")

ABBREV_END_RE = re.compile(
    r"(?:\b(?:rs|dr|mr|mrs|ms|prof|hon|gen|col|capt|sgt|lt|sr|jr|st|no|vol|fig|dept|govt|approx|est|vs|etc|eg|ie)|(?:[a-z]\.){1,}[a-z])\.$",
    re.IGNORECASE,
)

BOILERPLATE_PATTERNS = [
    r"\bsubscribe\b",
    r"\bsign\s*up\b",
    r"\bcookies?\b",
    r"\bto continue reading\b",
    r"\badvertisement\b",
    r"\bdownload our app\b",
    r"\ball rights reserved\b",
    r"\bterms of (?:use|service)\b",
    r"\bprivacy policy\b",
    r"सदस्यता",
    r"विज्ञापन",
    r"साइन\s*अप",
    r"एप डाउनलोड",
    r"सर्वाधिकार सुरक्षित",
]


def _is_abbreviation_boundary(text: str, dot_pos: int) -> bool:
    """Returns True if the period at dot_pos is part of a known abbreviation or initialism."""
    start = max(0, dot_pos - 12)
    prefix = text[start : dot_pos + 1]
    return bool(ABBREV_END_RE.search(prefix))


def truncate_at_sentence_boundary(text: str, max_chars: int = 6000) -> str:
    """Truncates text at or below max_chars on a clean sentence/paragraph/word boundary."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped

    window_start = int(max_chars * 0.70)
    candidate_slice = stripped[:max_chars]

    # Prefer the last clean sentence boundary inside [0.70 * max_chars, max_chars]
    last_clean_end: int | None = None
    for m in re.finditer(r"[.!?।॥](?=\s|$)", candidate_slice[window_start:]):
        abs_pos = window_start + m.start()
        if not _is_abbreviation_boundary(candidate_slice, abs_pos):
            last_clean_end = window_start + m.end()

    if last_clean_end is not None:
        return candidate_slice[:last_clean_end].strip()

    para_idx = candidate_slice.rfind("\n\n", window_start)
    if para_idx != -1:
        return candidate_slice[:para_idx].strip()

    parts = candidate_slice.rsplit(None, 1)
    if len(parts) > 1 and parts[0]:
        return parts[0].strip()
    return candidate_slice.strip()


def is_boilerplate(text: str) -> bool:
    """Checks whether text matches common cookie, subscription, or advertorial boilerplate."""
    t_low = text.lower()
    return any(bool(re.search(pat, t_low)) for pat in BOILERPLATE_PATTERNS)


def strip_datelines_and_bylines(para: str) -> str:
    """Strips common news datelines and bylines from the lead paragraph."""
    cleaned = para.strip()
    cleaned = re.sub(r"^[A-Z\s,()]{2,45}(?:,\s*[A-Za-z\s\d(),]{1,30})?\s*[-—–]\s*", "", cleaned)
    cleaned = re.sub(r"^[A-Z][A-Za-z\s,().\d]{0,40}\s+[-—–]\s+", "", cleaned)
    cleaned = re.sub(r"^[\u0900-\u097F\s,()]{2,45}\s*[-—–]\s*", "", cleaned)
    cleaned = re.sub(r"^(?:by\s+[A-Za-z\s]{1,40}[-—–]?\s*)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?i)\s*(?:read more|continue reading|थप पढ्नुहोस्|सम्बन्धित समाचार).*$", "", cleaned)
    return cleaned.strip()


def _truncate_summary_slice(
    text: str,
    min_cut: int = 500,
    max_cut: int = 650,
    fallback_max: int = 600,
) -> str:
    if len(text) <= fallback_max:
        return text

    search_region = text[min_cut:max_cut]
    for m in re.finditer(r"[.!?।॥](?=\s|$)", search_region):
        abs_pos = min_cut + m.start()
        if not _is_abbreviation_boundary(text, abs_pos):
            return text[: min_cut + m.end()].strip()

    parts = text[:fallback_max].rsplit(None, 1)
    if len(parts) > 1 and parts[0]:
        return parts[0].rstrip() + "..."
    return text[:fallback_max].rstrip() + "..."


def clean_text_content(text: str) -> str:
    """Cleans extracted text by normalizing whitespace and line endings."""
    if not text:
        return ""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def build_text_summary(
    full_text: str,
    min_cut: int = 500,
    max_cut: int = 650,
    fallback_max: int = 600,
    rss_entry: dict[str, Any] | None = None,
) -> str:
    """Extracts a high-quality lead summary (~600 chars), skipping boilerplate and datelines."""
    # 1. Feed summary when >= 120 chars and not boilerplate
    if rss_entry:
        raw_sum = rss_entry.get("summary") or rss_entry.get("description") or ""
        if not raw_sum and "content" in rss_entry and isinstance(rss_entry["content"], list):
            for c in rss_entry["content"]:
                if isinstance(c, dict) and c.get("value"):
                    raw_sum = c["value"]
                    break
        if raw_sum:
            soup = BeautifulSoup(raw_sum, "html.parser")
            clean_rss = clean_text_content(soup.get_text(separator=" ", strip=True))
            if len(clean_rss) >= 120 and not is_boilerplate(clean_rss):
                clean_rss = strip_datelines_and_bylines(clean_rss)
                if len(clean_rss) >= 60:
                    return _truncate_summary_slice(clean_rss, min_cut, max_cut, fallback_max)

    # 2. First clean paragraph of full_text
    paras = [p.strip() for p in full_text.split("\n") if p.strip()]
    for p in paras:
        if is_boilerplate(p):
            continue
        clean_p = strip_datelines_and_bylines(p)
        if len(clean_p) >= 40 and not is_boilerplate(clean_p):
            return _truncate_summary_slice(clean_p, min_cut, max_cut, fallback_max)

    return _truncate_summary_slice(full_text, min_cut, max_cut, fallback_max)


def parse_article_date_with_confidence(
    entry: dict[str, Any],
    url: str,
    ref_time: datetime | None = None,
) -> tuple[datetime | None, str]:
    """Extracts publication datetime (Asia/Kathmandu) and returns (dt, confidence)."""
    raw_date = None
    for key in ("published", "pubDate", "updated", "dc:date"):
        if entry.get(key):
            raw_date = str(entry[key])
            break

    dt = None
    confidence = "missing"
    if raw_date:
        if entry.get("published_parsed"):
            try:
                st = entry["published_parsed"]
                dt_utc = datetime(*st[:6], tzinfo=timezone.utc)
                return dt_utc.astimezone(KATHMANDU_TZ), "exact"
            except (ValueError, TypeError, OverflowError):
                pass

        bs_d = parse_nepali_date(raw_date)
        if bs_d is not None:
            dt = datetime(bs_d.year, bs_d.month, bs_d.day, 12, 0, 0, tzinfo=KATHMANDU_TZ)
            confidence = "exact"
        else:
            try:
                dt = dateparser.parse(raw_date)
                if dt is not None:
                    if 2070 <= dt.year <= 2095:
                        converted = parse_nepali_date(f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}")
                        if converted:
                            dt = datetime(converted.year, converted.month, converted.day, dt.hour, dt.minute, dt.second, tzinfo=KATHMANDU_TZ)
                    confidence = "exact"
            except (ValueError, TypeError):
                dt = None

    if dt is None and url:
        match = re.search(r"/(\d{4})/(\d{2})/(\d{2})/", url)
        if match:
            try:
                year, month, day = map(int, match.groups())
                if 2070 <= year <= 2095:
                    converted = parse_nepali_date(f"{year:04d}-{month:02d}-{day:02d}")
                    if converted:
                        dt = datetime(converted.year, converted.month, converted.day, 12, 0, 0, tzinfo=KATHMANDU_TZ)
                        confidence = "url_date"
                if dt is None:
                    dt = datetime(year, month, day, 12, 0, 0)
                    confidence = "url_date"
            except (ValueError, TypeError):
                dt = None

    if dt is None:
        return None, "missing"

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=KATHMANDU_TZ)
    else:
        dt = dt.astimezone(KATHMANDU_TZ)

    if confidence == "url_date" and ref_time is not None:
        ref_ktm = ref_time.astimezone(KATHMANDU_TZ) if ref_time.tzinfo else ref_time.replace(tzinfo=KATHMANDU_TZ)
        if dt.date() == ref_ktm.date() and dt > ref_ktm:
            dt = ref_ktm.replace(microsecond=0)

    return dt, confidence


def parse_article_date(
    entry: dict[str, Any],
    url: str,
    ref_time: datetime | None = None,
) -> datetime | None:
    """Extracts and parses publication date from feed entry or URL structure."""
    dt, _ = parse_article_date_with_confidence(entry, url, ref_time=ref_time)
    return dt


def extract_html_published_at(
    html_text: str,
    ref_time: datetime | None = None,
) -> datetime | None:
    """Attempts to extract an article publication timestamp from HTML metadata."""
    if not html_text:
        return None

    candidates: list[str] = []
    try:
        meta = trafilatura.extract_metadata(html_text)
        if meta and getattr(meta, "date", None):
            candidates.append(str(meta.date))
    except Exception:
        pass

    try:
        soup = BeautifulSoup(html_text, "html.parser")
        meta_specs = [
            ("property", "article:published_time"),
            ("property", "og:published_time"),
            ("name", "pubdate"),
            ("name", "publishdate"),
            ("name", "date"),
            ("itemprop", "datePublished"),
        ]
        for attr, val in meta_specs:
            tag = soup.find("meta", attrs={attr: val})
            if tag and tag.get("content"):
                candidates.append(str(tag["content"]))
        time_tag = soup.find("time", attrs={"datetime": True})
        if time_tag and time_tag.get("datetime"):
            candidates.append(str(time_tag["datetime"]))
    except Exception:
        pass

    for raw in candidates:
        try:
            dt = dateparser.parse(raw)
        except (ValueError, TypeError):
            dt = None
        if dt is None:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=KATHMANDU_TZ)
        else:
            dt = dt.astimezone(KATHMANDU_TZ)
        if ref_time is not None:
            ref_ktm = ref_time.astimezone(KATHMANDU_TZ) if ref_time.tzinfo else ref_time.replace(tzinfo=KATHMANDU_TZ)
            if dt.date() == ref_ktm.date() and dt > ref_ktm:
                dt = ref_ktm.replace(microsecond=0)
        return dt

    return None


def extract_jsonld_article(html: str) -> tuple[str, dict[str, Any]]:
    """Extracts articleBody, headline, author, published date from JSON-LD schema if present."""
    try:
        soup = BeautifulSoup(html, "html.parser")
        for script in soup.find_all("script", type=re.compile(r"application/ld\+json", re.I)):
            try:
                raw_content = script.string or script.get_text()
                if not raw_content:
                    continue
                data = json.loads(raw_content)
                candidates = []
                if isinstance(data, list):
                    candidates.extend(data)
                elif isinstance(data, dict):
                    if "@graph" in data and isinstance(data["@graph"], list):
                        candidates.extend(data["@graph"])
                    else:
                        candidates.append(data)
                for item in candidates:
                    if not isinstance(item, dict):
                        continue
                    body = item.get("articleBody") or item.get("text")
                    if body and isinstance(body, str) and len(clean_text_content(body)) >= 50:
                        author_val = None
                        if "author" in item:
                            auth = item["author"]
                            if isinstance(auth, dict):
                                author_val = auth.get("name")
                            elif isinstance(auth, list) and auth and isinstance(auth[0], dict):
                                author_val = auth[0].get("name")
                            elif isinstance(auth, str):
                                author_val = auth
                        meta = {
                            "headline": item.get("headline") or item.get("name"),
                            "author": author_val,
                            "datePublished": item.get("datePublished") or item.get("dateCreated"),
                            "published_at": item.get("datePublished") or item.get("dateCreated"),
                        }
                        return clean_text_content(body), meta
            except (json.JSONDecodeError, ValueError, KeyError):
                continue
    except Exception:
        pass
    return "", {}


def extract_meta_description(html: str) -> str:
    """Extracts meta description or og:description from HTML."""
    try:
        soup = BeautifulSoup(html, "html.parser")
        tag = (
            soup.find("meta", attrs={"name": "description"})
            or soup.find("meta", attrs={"property": "og:description"})
            or soup.find("meta", attrs={"name": "twitter:description"})
        )
        if tag and tag.get("content"):
            return clean_text_content(str(tag["content"]))
    except Exception:
        pass
    return ""


def load_feed_cache(cache_dir: Path, source_name: str) -> dict[str, Any] | None:
    """Loads cached feed XML and etag from disk."""
    try:
        slug = re.sub(r"[^a-zA-Z0-9._-]", "_", source_name.lower())
        cache_file = cache_dir / "feeds" / f"{slug}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    return None


def save_feed_cache(cache_dir: Path, source_name: str, etag: str | None, last_modified: str | None, raw_xml: str) -> None:
    """Saves feed XML and etag to disk cache."""
    try:
        slug = re.sub(r"[^a-zA-Z0-9._-]", "_", source_name.lower())
        feeds_dir = cache_dir / "feeds"
        feeds_dir.mkdir(parents=True, exist_ok=True)
        cache_file = feeds_dir / f"{slug}.json"
        cache_file.write_text(
            json.dumps(
                {
                    "etag": etag,
                    "last_modified": last_modified,
                    "raw_xml": raw_xml,
                    "cached_at": time.time(),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass


def extract_article(
    agent: Any,
    source_name: str = "",
    title: str = "",
    url: str = "",
    published_at: str | None = None,
    rss_entry: dict[str, Any] | None = None,
    user_agent: str = "NepalNewsBot/0.1",
    delay_seconds: float = 0.0,
    language: str = "en",
    scraped_at: str | None = None,
    age_hours: float | None = None,
    ref_time: datetime | None = None,
    latency_sink: list[float] | None = None,
    raw_tags: list[str] | None = None,
    feed_position: int | None = None,
    source_trust: float | None = None,
    date_confidence: str | None = None,
    html_text: str | None = None,
    source: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Extracts article text with trafilatura / JSON-LD / RSS summary fallback chain."""
    if source and isinstance(source, dict):
        source_name = source.get("name", source_name)
        language = source.get("language", language)
        source_trust = source.get("trust_weight") or source.get("trust") or source_trust
    if rss_entry is None:
        rss_entry = {}

    allowed, art_err = agent._check_robots_for_url(url, user_agent, delay_seconds)
    if not allowed:
        agent.logger.info(f"Skipping article URL disallowed or blocked by robots.txt: {url} ({art_err})")
        return None

    extracted_text = ""
    winning_method: str | None = None
    extracted_title = title
    author = rss_entry.get("author")
    effective_date_conf = date_confidence or ("exact" if published_at else "missing")

    raw_html: str | None = html_text
    if raw_html is None:
        fetch_kwargs: dict[str, Any] = {"timeout": 15}
        if latency_sink is not None:
            fetch_kwargs["latency_sink"] = latency_sink
        html_resp = agent.fetch_with_retry(url, user_agent, delay_seconds, **fetch_kwargs)
        if html_resp and html_resp.status_code == 200:
            if html_resp.encoding is None or html_resp.encoding.lower() == "iso-8859-1":
                html_resp.encoding = html_resp.apparent_encoding or "utf-8"
            raw_html = html_resp.text

    if raw_html:
        try:
            raw_text = trafilatura.extract(
                raw_html,
                url=url,
                include_links=False,
                include_images=False,
                output_format="txt",
            )
            if raw_text:
                clean_cand = clean_text_content(raw_text)
                if len(clean_cand) >= 200:
                    extracted_text = clean_cand
                    winning_method = "trafilatura"

            if len(extracted_text) < 200:
                j_body, j_meta = extract_jsonld_article(raw_html)
                if len(j_body) >= 60:
                    extracted_text = j_body
                    winning_method = "json_ld"
                    if (not extracted_title or len(extracted_title) < 5) and j_meta.get("headline"):
                        extracted_title = str(j_meta["headline"]).strip()
                    if not author and j_meta.get("author"):
                        author = str(j_meta["author"]).strip()
                    if published_at is None and j_meta.get("datePublished"):
                        try:
                            p_dt = dateparser.parse(str(j_meta["datePublished"]))
                            if p_dt:
                                published_at = (p_dt.astimezone(KATHMANDU_TZ) if p_dt.tzinfo else p_dt.replace(tzinfo=KATHMANDU_TZ)).isoformat()
                                effective_date_conf = "metadata"
                        except (ValueError, TypeError):
                            pass

            if len(extracted_text) < 200:
                meta_desc = extract_meta_description(raw_html)
                if len(meta_desc) >= 60:
                    extracted_text = meta_desc
                    winning_method = "meta_description"

            if len(extracted_title) < 5 or extracted_title.lower() == "untitled article":
                meta = trafilatura.extract_metadata(raw_html)
                if meta and meta.title:
                    extracted_title = meta.title.strip()
                if meta and meta.author and not author:
                    author = meta.author.strip()
                if len(extracted_title) < 5 or extracted_title.lower() == "untitled article":
                    try:
                        t_soup = BeautifulSoup(raw_html, "html.parser")
                        og_t = t_soup.find("meta", attrs={"property": "og:title"})
                        h1_t = t_soup.find("h1")
                        if og_t and og_t.get("content"):
                            extracted_title = str(og_t["content"]).strip()
                        elif h1_t and h1_t.get_text(strip=True):
                            extracted_title = h1_t.get_text(" ", strip=True)
                    except Exception:
                        pass

            if published_at is None:
                meta_dt = extract_html_published_at(raw_html, ref_time=ref_time)
                if meta_dt is not None:
                    published_at = meta_dt.isoformat()
                    effective_date_conf = "metadata"
                    if ref_time is not None:
                        ref_ktm = ref_time.astimezone(KATHMANDU_TZ) if ref_time.tzinfo else ref_time.replace(tzinfo=KATHMANDU_TZ)
                        age_hours = round((ref_ktm - meta_dt).total_seconds() / 3600.0, 2)
        except Exception as e:
            agent.logger.debug(f"HTML extraction exception on {url}: {e}")

    if len(extracted_text) < 200:
        agent.logger.debug(f"Main text extraction under 200 chars ({len(extracted_text)}) for {url}. Attempting RSS fallback.")
        summary_raw = rss_entry.get("summary") or rss_entry.get("description") or ""
        if summary_raw:
            soup = BeautifulSoup(summary_raw, "html.parser")
            fallback_text = clean_text_content(soup.get_text(separator=" ", strip=True))
            if len(fallback_text) >= 50:
                extracted_text = fallback_text
                winning_method = "rss_summary"
            else:
                agent.logger.info(f"Article dropped: RSS summary too short (<50 chars) for {url}")
                return None
        elif not extracted_text:
            agent.logger.info(f"Article dropped: Extraction failed (<200 chars) and no RSS fallback for {url}")
            return None

    if not extracted_text or len(extracted_text) < 50:
        return None

    winning_method = winning_method or "trafilatura"
    if not extracted_title or extracted_title == "Untitled Article":
        extracted_title = title if len(title) > 5 else "Nepal News Report"

    norm_lang = normalize_language_code(language)
    if norm_lang == "ne":
        tokens = re.findall(r"\b[a-zA-Z0-9_-]+\b|[\u0900-\u097F]+", extracted_text)
        word_count = len(tokens)
    else:
        word_count = len(extracted_text.split())

    full_text = truncate_at_sentence_boundary(extracted_text, max_chars=6000)
    text_summary = build_text_summary(full_text, rss_entry=rss_entry)
    tags_list = list(raw_tags) if raw_tags is not None else extract_entry_tags(rss_entry)

    category_hint = infer_category_hint(
        url=url,
        title=extracted_title,
        text_summary=text_summary,
        raw_tags=tags_list,
        editor_categories=agent._load_editor_categories(),
    )
    importance_hint = compute_importance_hint(
        feed_position=feed_position,
        raw_tags=tags_list,
        priority_tags=agent._runtime_settings.get("priority_tags"),
    )
    default_trust = float(agent._runtime_settings.get("default_trust_weight", 0.70))
    effective_trust = round(float(source_trust if source_trust is not None else default_trust), 2)

    priority_score = compute_priority_score(
        age_hours=age_hours,
        feed_position=feed_position,
        raw_tags=tags_list,
        source_trust=effective_trust,
        priority_tags=agent._runtime_settings.get("priority_tags"),
    )

    needs_trans = (norm_lang != "en")
    trans_status = "pending" if needs_trans else "not_required"

    return {
        "source": source_name,
        "title": extracted_title,
        "url": url,
        "published_at": published_at,
        "text_summary": text_summary,
        "full_text": full_text,
        "language": norm_lang,
        "word_count": word_count,
        "author": author if author else None,
        "scraped_at": scraped_at or datetime.now(timezone.utc).isoformat(),
        "age_hours": age_hours,
        "category_hint": category_hint,
        "raw_tags": tags_list,
        "importance_hint": importance_hint,
        "feed_position": feed_position,
        "source_trust": effective_trust,
        "date_confidence": effective_date_conf,
        "needs_translation": needs_trans,
        "translation_status": trans_status,
        "priority_score": priority_score,
        "extraction": {"method": winning_method, "chars": len(extracted_text)},
    }


def fetch_rss_source(
    agent: Any,
    source: dict[str, Any],
    user_agent: str,
    delay_seconds: float,
    ref_time: datetime,
    seen_urls: set[str],
    seen_titles: list[str],
    default_language: str = "en",
    lookback_seconds: float = 30 * 3600,
    selected_categories: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], str | None]:
    """Fetches and processes an RSS source."""
    if selected_categories is None and getattr(agent, "selected_categories", None):
        selected_categories = set(agent.selected_categories)
    stats = agent._init_source_stats()
    latencies: list[float] = []
    error_msg = None
    articles: list[dict[str, Any]] = []

    source_name = source["name"]
    publisher_name = source.get("publisher_name") or source_name
    effective_lookback_sec = float(source.get("lookback_seconds_override") or lookback_seconds)
    source_lang = normalize_language_code(source.get("language") or default_language)
    lang_policy = source.get("language_policy", agent._runtime_settings.get("language_policy_default", "translate"))
    if source_lang != "en" and lang_policy == "skip":
        agent.logger.info(f"{source_name}: Skipping source because language is {source_lang} and language_policy is skip.")
        return articles, stats, None

    cb_cfg = agent._runtime_settings.get("circuit_breaker") or {"failures": 3, "cooldown_runs": 3}
    if agent._is_circuit_breaker_tripped(source_name, cb_cfg):
        stats["circuit_breaker_skipped"] = True
        error_msg = "CIRCUIT_BREAKER_TRIPPED: Consecutive failures threshold reached; source in cooldown"
        agent.logger.warning(f"{source_name}: {error_msg}")
        return articles, stats, error_msg

    rss_url = source.get("rss")
    if not rss_url:
        return articles, stats, "Missing RSS endpoint"

    allowed, robots_err = agent._check_robots_for_url(rss_url, user_agent, delay_seconds)
    if not allowed:
        if robots_err == "ROBOTS_UNKNOWN":
            stats["robots_unknown"] = True
            stats["drop_reasons"]["robots_unavailable"] += 1
            error_msg = f"ROBOTS_UNKNOWN: robots.txt could not be retrieved for {rss_url}"
            agent.logger.warning(f"{source_name}: {error_msg}")
            agent._record_circuit_breaker_outcome(source_name, 0, error_msg, cb_cfg)
            agent._finalize_latency_stats(stats, latencies)
            return articles, stats, error_msg
        else:
            stats["dropped"] += 1
            stats["drop_reasons"]["robots"] += 1
            error_msg = f"Feed URL disallowed by robots.txt: {rss_url}"
            agent.logger.warning(f"{source_name}: {error_msg}")
            agent._record_circuit_breaker_outcome(source_name, 0, error_msg, cb_cfg)
            agent._finalize_latency_stats(stats, latencies)
            return articles, stats, error_msg

    max_articles = source.get("max_articles", 20)
    extra_headers: dict[str, str] = {}
    cached_feed = None if agent.backfill else agent._load_feed_cache(source_name)
    if cached_feed:
        if cached_feed.get("etag"):
            extra_headers["If-None-Match"] = str(cached_feed["etag"])
        if cached_feed.get("last_modified"):
            extra_headers["If-Modified-Since"] = str(cached_feed["last_modified"])

    agent.logger.info(f"Fetching RSS for {source_name}: {rss_url}")
    fetch_kwargs: dict[str, Any] = {"timeout": 15, "latency_sink": latencies}
    if extra_headers:
        fetch_kwargs["extra_headers"] = extra_headers
    resp = agent.fetch_with_retry(rss_url, user_agent, delay_seconds, **fetch_kwargs)

    raw_content: bytes | str | None = None
    if resp and resp.status_code == 304 and cached_feed and cached_feed.get("raw_xml"):
        agent.logger.info(f"{source_name}: RSS 304 Not Modified; using cached feed XML.")
        raw_content = cached_feed["raw_xml"]
    elif not resp or resp.status_code != 200:
        status = resp.status_code if resp else "timeout/connection failure"
        error_msg = f"Failed to fetch RSS feed ({status})"
        if resp and resp.status_code == 429:
            stats["drop_reasons"]["rate_limited"] += 1
        agent.logger.warning(f"{source_name}: {error_msg}")
        agent._record_circuit_breaker_outcome(source_name, 0, error_msg, cb_cfg)
        agent._finalize_latency_stats(stats, latencies)
        return articles, stats, error_msg
    else:
        raw_content = resp.content
        resp_headers = getattr(resp, "headers", {}) or {}
        etag = resp_headers.get("ETag") if hasattr(resp_headers, "get") else None
        last_mod = resp_headers.get("Last-Modified") if hasattr(resp_headers, "get") else None
        if (etag or last_mod) and isinstance(getattr(resp, "text", None), str):
            agent._save_feed_cache(source_name, etag, last_mod, resp.text)

    feed = feedparser.parse(raw_content)
    if getattr(feed, "bozo", False) and not getattr(feed, "entries", None) and resp is not None:
        fallback_text = getattr(resp, "text", None)
        if isinstance(fallback_text, str) and fallback_text:
            agent.logger.warning(f"{source_name}: feedparser bozo error ({getattr(feed, 'bozo_exception', '')}); retrying with decoded text.")
            feed = feedparser.parse(fallback_text)

    entries = feed.entries or []
    stats["found"] = len(entries)
    agent.logger.info(f"{source_name}: {len(entries)} entries found in feed.")

    feed_ages: list[float] = []
    for entry in entries:
        e_url = normalize_url(getattr(entry, "link", ""))
        e_dt = parse_article_date(entry, e_url, ref_time=ref_time)
        if e_dt is not None:
            e_diff = (ref_time - e_dt).total_seconds()
            if e_diff >= -3600:
                feed_ages.append(max(0.0, round(e_diff / 3600.0, 2)))
    if feed_ages:
        stats["newest_age_hours"] = min(feed_ages)

    max_undated_pos = int(
        source.get(
            "max_undated_feed_position",
            agent._runtime_settings.get("max_undated_feed_position", 5),
        )
    )
    default_trust = float(agent._runtime_settings.get("default_trust_weight", 0.70))
    source_trust = round(float(source.get("trust_weight") or source.get("trust") or default_trust), 2)

    for feed_pos, entry in enumerate(entries, 1):
        if getattr(agent, "_start_time", None) is not None:
            budget_sec = float(agent._runtime_settings.get("budget_seconds", 150.0))
            if (time.monotonic() - agent._start_time) > budget_sec:
                stats["budget_exhausted"] = True
                agent.logger.warning(f"{source_name}: Scraper time budget ({budget_sec}s) exhausted. Stopping gracefully.")
                break

        raw_url = getattr(entry, "link", "")
        title = getattr(entry, "title", "").strip()
        if not raw_url or not title:
            stats["dropped"] += 1
            stats["drop_reasons"]["missing_fields"] += 1
            continue

        norm_url = normalize_url(raw_url)
        url_key = canonical_url_key(norm_url)
        if norm_url in seen_urls or url_key in seen_urls:
            agent.logger.debug(f"Dropping duplicate URL: {norm_url}")
            stats["dropped"] += 1
            stats["drop_reasons"]["dup_url"] += 1
            continue

        if is_duplicate_title(title, seen_titles, threshold=0.9):
            agent.logger.debug(f"Dropping duplicate title: {title}")
            stats["dropped"] += 1
            stats["drop_reasons"]["dup_title"] += 1
            continue

        art_allowed, art_err = agent._check_robots_for_url(norm_url, user_agent, delay_seconds)
        if not art_allowed:
            stats["dropped"] += 1
            if art_err == "ROBOTS_UNKNOWN":
                stats["drop_reasons"]["robots_unavailable"] += 1
            else:
                stats["drop_reasons"]["robots"] += 1
            continue

        pub_dt, date_conf = parse_article_date_with_confidence(entry, norm_url, ref_time=ref_time)
        age_hours = None
        if pub_dt is not None:
            diff_seconds = (ref_time - pub_dt).total_seconds()
            age_hours = round(diff_seconds / 3600.0, 2)
            if diff_seconds > effective_lookback_sec:
                agent.logger.debug(f"Dropping article outside lookback window ({pub_dt.isoformat()}): {title}")
                stats["dropped"] += 1
                stats["drop_reasons"]["lookback"] += 1
                continue
            if diff_seconds < -3600:
                agent.logger.debug(f"Dropping future-dated article ({pub_dt.isoformat()}): {title}")
                stats["dropped"] += 1
                stats["drop_reasons"]["future"] += 1
                continue
            pub_iso = pub_dt.isoformat()
        else:
            pub_iso = None
            if feed_pos > max_undated_pos:
                agent.logger.debug(
                    f"Dropping undated RSS entry at position #{feed_pos} (> {max_undated_pos}): {title}"
                )
                stats["dropped"] += 1
                stats["drop_reasons"]["undated_low_pos"] += 1
                continue

        stats["kept_filter"] += 1
        raw_tags = extract_entry_tags(entry)

        if selected_categories and "all" not in selected_categories:
            summary_raw = getattr(entry, "summary", "") or getattr(entry, "description", "") or ""
            pre_cat = infer_category_hint(
                norm_url, title, summary_raw, raw_tags=raw_tags,
                editor_categories=agent._load_editor_categories(),
            )
            pre_imp = compute_importance_hint(
                feed_pos, raw_tags=raw_tags,
                priority_tags=agent._runtime_settings.get("priority_tags"),
            )
            if not article_matches_categories(
                category_hint=pre_cat,
                raw_tags=raw_tags,
                feed_position=feed_pos,
                importance_hint=pre_imp,
                title=title,
                selected_categories=selected_categories,
            ):
                stats["dropped"] += 1
                stats["drop_reasons"]["category_filtered"] += 1
                continue

        article = agent._extract_article(
            source_name=publisher_name,
            title=title,
            url=norm_url,
            published_at=pub_iso,
            rss_entry=entry,
            user_agent=user_agent,
            delay_seconds=delay_seconds,
            language=source_lang,
            scraped_at=ref_time.isoformat(),
            age_hours=age_hours,
            ref_time=ref_time,
            latency_sink=latencies,
            raw_tags=raw_tags,
            feed_position=feed_pos,
            source_trust=source_trust,
            date_confidence=date_conf,
        )

        if not article:
            stats["dropped"] += 1
            if getattr(agent, "_last_http_status", None) == 429 or getattr(agent.http, "_last_http_status", None) == 429:
                stats["drop_reasons"]["rate_limited"] += 1
            else:
                stats["drop_reasons"]["extract_fail"] += 1
            continue

        if is_advertisement(article):
            agent.logger.debug(f"Dropping advertorial article: {article['title']}")
            stats["dropped"] += 1
            stats["drop_reasons"]["advertorial"] += 1
            continue

        min_words = agent._get_min_full_text_words()
        if is_thin_story(article, min_words=min_words):
            agent.logger.debug(f"Dropping thin story article (<{min_words} words): {article['title']}")
            stats["dropped"] += 1
            stats["drop_reasons"]["thin_story"] += 1
            continue

        if pub_dt is None and article.get("age_hours") is not None:
            diff_seconds = float(article["age_hours"]) * 3600.0
            if diff_seconds > effective_lookback_sec:
                stats["dropped"] += 1
                stats["drop_reasons"]["lookback"] += 1
                continue
            if diff_seconds < -3600:
                stats["dropped"] += 1
                stats["drop_reasons"]["future"] += 1
                continue
        elif article.get("date_confidence") == "missing":
            stats["undated_kept"] += 1

        if source.get("forced_category") and article.get("category_hint") in (None, "", "other"):
            article["category_hint"] = source["forced_category"]

        if (
            selected_categories
            and "all" not in selected_categories
            and not source.get("forced_category")
            and not article_matches_categories(
                category_hint=article.get("category_hint"),
                raw_tags=article.get("raw_tags"),
                feed_position=article.get("feed_position"),
                importance_hint=article.get("importance_hint"),
                title=article.get("title", ""),
                selected_categories=selected_categories,
            )
        ):
            stats["dropped"] += 1
            stats["drop_reasons"]["category_filtered"] += 1
            continue

        articles.append(article)
        seen_urls.add(norm_url)
        seen_urls.add(url_key)
        seen_titles.append(title)
        stats["extracted_ok"] += 1
        if len(articles) >= max_articles:
            break

    agent._record_circuit_breaker_outcome(source_name, len(articles), error_msg, cb_cfg, stats=stats)
    agent._finalize_latency_stats(stats, latencies)
    return articles, stats, error_msg


def fetch_html_source(
    agent: Any,
    source: dict[str, Any],
    user_agent: str,
    delay_seconds: float,
    ref_time: datetime,
    seen_urls: set[str],
    seen_titles: list[str],
    default_language: str = "en",
    lookback_seconds: float = 30 * 3600,
    selected_categories: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], str | None]:
    """Fetches and processes an HTML-only source by discovering links on the homepage."""
    if selected_categories is None and getattr(agent, "selected_categories", None):
        selected_categories = set(agent.selected_categories)
    stats = agent._init_source_stats()
    latencies: list[float] = []
    error_msg = None
    articles: list[dict[str, Any]] = []

    source_name = source["name"]
    publisher_name = source.get("publisher_name") or source_name
    effective_lookback_sec = float(source.get("lookback_seconds_override") or lookback_seconds)
    source_lang = normalize_language_code(source.get("language") or default_language)
    lang_policy = source.get("language_policy", agent._runtime_settings.get("language_policy_default", "translate"))
    if source_lang != "en" and lang_policy == "skip":
        agent.logger.info(f"{source_name}: Skipping source because language is {source_lang} and language_policy is skip.")
        return articles, stats, None

    cb_cfg = agent._runtime_settings.get("circuit_breaker") or {"failures": 3, "cooldown_runs": 3}
    if agent._is_circuit_breaker_tripped(source_name, cb_cfg):
        stats["circuit_breaker_skipped"] = True
        error_msg = "CIRCUIT_BREAKER_TRIPPED: Consecutive failures threshold reached; source in cooldown"
        agent.logger.warning(f"{source_name}: {error_msg}")
        return articles, stats, error_msg

    homepage = source.get("homepage", "").rstrip("/")
    if not homepage:
        return articles, stats, "Missing homepage URL"

    # Check robots.txt for homepage
    allowed, robots_err = agent._check_robots_for_url(homepage, user_agent, delay_seconds)
    if not allowed:
        if robots_err == "ROBOTS_UNKNOWN":
            stats["robots_unknown"] = True
            stats["drop_reasons"]["robots_unavailable"] += 1
            error_msg = f"ROBOTS_UNKNOWN: robots.txt could not be retrieved for {homepage}"
            agent.logger.warning(f"{source_name}: {error_msg}")
            agent._record_circuit_breaker_outcome(source_name, 0, error_msg, cb_cfg)
            agent._finalize_latency_stats(stats, latencies)
            return articles, stats, error_msg
        else:
            stats["dropped"] += 1
            stats["drop_reasons"]["robots"] += 1
            error_msg = f"Homepage disallowed by robots.txt: {homepage}"
            agent.logger.warning(f"{source_name}: {error_msg}")
            agent._record_circuit_breaker_outcome(source_name, 0, error_msg, cb_cfg)
            agent._finalize_latency_stats(stats, latencies)
            return articles, stats, error_msg

    max_articles = source.get("max_articles", 5)
    include_patterns = [re.compile(p) for p in (source.get("include_url_patterns") or [])]
    exclude_patterns = [re.compile(p) for p in (source.get("exclude_url_patterns") or [])]
    max_undated_pos = int(
        source.get(
            "max_undated_feed_position",
            agent._runtime_settings.get("max_undated_feed_position", 5),
        )
    )
    default_trust = float(agent._runtime_settings.get("default_trust_weight", 0.70))
    source_trust = round(float(source.get("trust_weight") or source.get("trust") or default_trust), 2)

    agent.logger.info(f"Fetching HTML homepage for {source_name}: {homepage}")
    resp = agent.fetch_with_retry(homepage, user_agent, delay_seconds, timeout=15, latency_sink=latencies)
    if not resp or resp.status_code != 200:
        status = resp.status_code if resp else "connection failure"
        error_msg = f"Failed to fetch homepage ({status})"
        if resp and resp.status_code == 429:
            stats["drop_reasons"]["rate_limited"] += 1
        agent.logger.warning(f"{source_name}: {error_msg}")
        agent._record_circuit_breaker_outcome(source_name, 0, error_msg, cb_cfg)
        agent._finalize_latency_stats(stats, latencies)
        return articles, stats, error_msg

    raw_markup: Any = None
    if hasattr(resp, "content") and isinstance(resp.content, (bytes, bytearray)):
        raw_markup = resp.content
    elif hasattr(resp, "text") and isinstance(resp.text, str):
        raw_markup = resp.text
    else:
        raw_markup = getattr(resp, "content", None) or getattr(resp, "text", "") or ""
    soup = BeautifulSoup(raw_markup, "html.parser")
    base_domain = urlparse(homepage).netloc

    candidate_entries: list[dict[str, Any]] = []
    seen_candidates: dict[str, dict[str, Any]] = {}
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        anchor_text = a.get_text(" ", strip=True)
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue

        full_url = href if href.startswith("http") else urljoin(homepage, href)
        parsed = urlparse(full_url)
        if parsed.netloc != base_domain or len(parsed.path) <= 5:
            continue
        if any(parsed.path.endswith(ext) for ext in (".css", ".js", ".png", ".jpg", ".svg", ".pdf")):
            continue
        if exclude_patterns and any(pat.search(parsed.path) for pat in exclude_patterns):
            continue
        if include_patterns and not any(pat.search(parsed.path) for pat in include_patterns):
            continue
        cand_key = canonical_url_key(full_url)
        if cand_key in seen_candidates:
            if not seen_candidates[cand_key]["title"] and len(anchor_text) > 5:
                seen_candidates[cand_key]["title"] = anchor_text
            continue

        cand_dt: datetime | None = None
        date_m = re.search(r"/(\d{4})/(\d{1,2})/(\d{1,2})/", parsed.path)
        if date_m:
            try:
                cand_dt = datetime(int(date_m.group(1)), int(date_m.group(2)), int(date_m.group(3)), 12, 0, tzinfo=KATHMANDU_TZ)
            except Exception:
                pass
        if cand_dt is None:
            time_node = a.find("time") or (a.parent and a.parent.find("time"))
            if time_node and time_node.get("datetime"):
                try:
                    cand_dt = dateparser.parse(time_node["datetime"])
                    if cand_dt and cand_dt.tzinfo is None:
                        cand_dt = cand_dt.replace(tzinfo=KATHMANDU_TZ)
                except Exception:
                    pass

        if cand_dt is not None:
            cand_age_sec = (ref_time - cand_dt).total_seconds()
            if cand_age_sec > effective_lookback_sec:
                stats["dropped"] += 1
                stats["drop_reasons"]["lookback"] += 1
                continue

        entry_obj = {
            "url": full_url,
            "title": anchor_text,
            "cand_dt": cand_dt,
        }
        seen_candidates[cand_key] = entry_obj
        candidate_entries.append(entry_obj)

    candidate_entries.sort(
        key=lambda e: (e["cand_dt"] is not None, e["cand_dt"] or datetime.min.replace(tzinfo=KATHMANDU_TZ)),
        reverse=True,
    )

    stats["found"] = len(candidate_entries)
    agent.logger.info(f"{source_name}: Found {len(candidate_entries)} candidate article links.")

    html_ages: list[float] = []
    for feed_pos, cand in enumerate(candidate_entries, 1):
        if getattr(agent, "_start_time", None) is not None:
            budget_sec = float(agent._runtime_settings.get("budget_seconds", 150.0))
            if (time.monotonic() - agent._start_time) > budget_sec:
                stats["budget_exhausted"] = True
                agent.logger.warning(f"{source_name}: Scraper time budget ({budget_sec}s) exhausted. Stopping gracefully.")
                break

        raw_url = cand["url"]
        anchor_title = cand["title"]
        norm_url = normalize_url(raw_url)
        url_key = canonical_url_key(norm_url)
        if norm_url in seen_urls or url_key in seen_urls:
            stats["dropped"] += 1
            stats["drop_reasons"]["dup_url"] += 1
            continue

        art_allowed, art_err = agent._check_robots_for_url(norm_url, user_agent, delay_seconds)
        if not art_allowed:
            agent.logger.info(f"Skipping robots-disallowed path: {norm_url}")
            stats["dropped"] += 1
            if art_err == "ROBOTS_UNKNOWN":
                stats["drop_reasons"]["robots_unavailable"] += 1
            else:
                stats["drop_reasons"]["robots"] += 1
            continue

        if anchor_title and len(anchor_title.strip()) > 5:
            if is_duplicate_title(anchor_title.strip(), seen_titles, threshold=0.9):
                agent.logger.debug(f"Dropping duplicate title before deep-fetch: {anchor_title}")
                stats["dropped"] += 1
                stats["drop_reasons"]["dup_title"] += 1
                continue
            seen_titles.append(anchor_title.strip())

        stats["kept_filter"] += 1

        if selected_categories and "all" not in selected_categories:
            pre_cat = infer_category_hint(
                norm_url, anchor_title, "", raw_tags=[],
                editor_categories=agent._load_editor_categories(),
            )
            pre_imp = compute_importance_hint(feed_pos, raw_tags=[])
            if not article_matches_categories(
                category_hint=pre_cat,
                raw_tags=[],
                feed_position=feed_pos,
                importance_hint=pre_imp,
                title=anchor_title,
                selected_categories=selected_categories,
            ):
                stats["dropped"] += 1
                stats["drop_reasons"]["category_filtered"] += 1
                continue

        cand_pub_at = cand["cand_dt"].isoformat() if cand.get("cand_dt") else None
        cand_age = round((ref_time - cand["cand_dt"]).total_seconds() / 3600.0, 2) if cand.get("cand_dt") else None
        cand_conf = "url_date" if cand.get("cand_dt") else "missing"

        article = agent._extract_article(
            source_name=publisher_name,
            title=anchor_title or "Untitled Article",
            url=norm_url,
            published_at=cand_pub_at,
            rss_entry={},
            user_agent=user_agent,
            delay_seconds=delay_seconds,
            language=source_lang,
            scraped_at=ref_time.isoformat(),
            age_hours=cand_age,
            ref_time=ref_time,
            latency_sink=latencies,
            raw_tags=[],
            feed_position=feed_pos,
            source_trust=source_trust,
            date_confidence=cand_conf,
        )

        if not article:
            stats["dropped"] += 1
            if getattr(agent, "_last_http_status", None) == 429 or getattr(agent.http, "_last_http_status", None) == 429:
                stats["drop_reasons"]["rate_limited"] += 1
            else:
                stats["drop_reasons"]["extract_fail"] += 1
            continue

        if is_advertisement(article):
            agent.logger.debug(f"Dropping advertorial HTML article: {article['title']}")
            stats["dropped"] += 1
            stats["drop_reasons"]["advertorial"] += 1
            continue

        min_words = agent._get_min_full_text_words()
        if is_thin_story(article, min_words=min_words):
            agent.logger.debug(f"Dropping thin story HTML article (<{min_words} words): {article['title']}")
            stats["dropped"] += 1
            stats["drop_reasons"]["thin_story"] += 1
            continue

        if article.get("age_hours") is not None:
            diff_seconds = float(article["age_hours"]) * 3600.0
            if diff_seconds > effective_lookback_sec:
                agent.logger.debug(f"Dropping HTML article outside lookback ({article['age_hours']}h): {article['title']}")
                stats["dropped"] += 1
                stats["drop_reasons"]["lookback"] += 1
                continue
            if diff_seconds < -3600:
                stats["dropped"] += 1
                stats["drop_reasons"]["future"] += 1
                continue
            html_ages.append(max(0.0, float(article["age_hours"])))
        elif article.get("date_confidence") == "missing":
            if feed_pos > max_undated_pos:
                stats["dropped"] += 1
                stats["drop_reasons"]["undated_low_pos"] += 1
                continue
            stats["undated_kept"] += 1

        if source.get("forced_category") and article.get("category_hint") in (None, "", "other"):
            article["category_hint"] = source["forced_category"]

        if (
            selected_categories
            and "all" not in selected_categories
            and not source.get("forced_category")
            and not article_matches_categories(
                category_hint=article.get("category_hint"),
                raw_tags=article.get("raw_tags"),
                feed_position=article.get("feed_position"),
                importance_hint=article.get("importance_hint"),
                title=article.get("title", ""),
                selected_categories=selected_categories,
            )
        ):
            stats["dropped"] += 1
            stats["drop_reasons"]["category_filtered"] += 1
            continue

        articles.append(article)
        seen_urls.add(norm_url)
        seen_urls.add(url_key)
        seen_titles.append(article["title"])
        stats["extracted_ok"] += 1
        if len(articles) >= max_articles:
            break

    if html_ages:
        stats["newest_age_hours"] = min(html_ages)
    agent._record_circuit_breaker_outcome(source_name, len(articles), error_msg, cb_cfg, stats=stats)
    agent._finalize_latency_stats(stats, latencies)
    return articles, stats, error_msg


def execute_lookback_ladder(
    agent: Any,
    target_date: str | None,
    min_eligible: int,
    degraded_floor: int,
    degradation_lookback: float,
    effective_cats: Any,
    articles: list[dict[str, Any]],
    per_source_stats: dict[str, dict[str, Any]],
    errors: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, str], bool, list[str]]:
    """Handles lookback widening ladder and degraded ingest validation."""
    active_stats = list(per_source_stats.values())
    all_access_outage = bool(active_stats and all(
        st.get("robots_unknown")
        or (st.get("drop_reasons", {}).get("robots_unavailable", 0) > 0 and st.get("extracted_ok", 0) == 0)
        or (st.get("drop_reasons", {}).get("rate_limited", 0) > 0 and st.get("extracted_ok", 0) == 0)
        or (st.get("found", 0) == 0 and st.get("extracted_ok", 0) == 0 and sname in errors)
        for sname, st in per_source_stats.items()
    ))

    if all_access_outage:
        err_msg = "ACCESS_OUTAGE: All sources were unreachable, rate-limited, or blocked by robots.txt."
        agent.logger.error(err_msg)
        manifest_file = agent.run_dir / "manifest.json"
        if manifest_file.exists():
            from src.utils.manifest import load_manifest, save_manifest, update_stage_status
            m = load_manifest(manifest_file)
            update_stage_status(m, "scraper", "failed", error_message=err_msg, source_errors=errors, metrics={"total_articles": len(articles), "per_source_stats": per_source_stats})
            save_manifest(m, manifest_file)
        raise RuntimeError(err_msg)

    agent.logger.info(f"Ingest shortfall ({len(articles)} < {min_eligible}). Widening lookback to {degradation_lookback}h...")
    articles_w, per_source_stats_w, errors_w = agent.scrape_all(
        target_date=target_date,
        backfill=agent.backfill,
        lookback_hours=degradation_lookback,
        categories=getattr(agent, "selected_categories", effective_cats),
        interactive=False,
    )
    if len(articles_w) >= min_eligible:
        return articles_w, per_source_stats_w, errors_w, False, []
    elif len(articles_w) >= degraded_floor:
        reason = f"Eligible stories ({len(articles_w)}) below target ({min_eligible}); accepted under degraded floor ({degraded_floor}) with {degradation_lookback}h lookback."
        return articles_w, per_source_stats_w, errors_w, True, [reason]
    else:
        err_msg = f"INSUFFICIENT_SOURCES: Scraped {len(articles_w)} articles after lookback ladder ({degradation_lookback}h), below degraded floor ({degraded_floor})."
        agent.logger.error(err_msg)
        manifest_file = agent.run_dir / "manifest.json"
        if manifest_file.exists():
            from src.utils.manifest import load_manifest, save_manifest, update_stage_status
            m = load_manifest(manifest_file)
            update_stage_status(m, "scraper", "failed", error_message=err_msg, source_errors=errors_w, metrics={"total_articles": len(articles_w), "per_source_stats": per_source_stats_w})
            save_manifest(m, manifest_file)
        raise RuntimeError(err_msg)


def init_source_stats() -> dict[str, Any]:
    """Returns a freshly initialized statistics dictionary for a scraping source."""
    return {
        "found": 0,
        "kept_filter": 0,
        "extracted_ok": 0,
        "dropped": 0,
        "undated_kept": 0,
        "newest_age_hours": None,
        "drop_reasons": {
            "missing_fields": 0,
            "dup_url": 0,
            "dup_title": 0,
            "dup_story": 0,
            "lookback": 0,
            "future": 0,
            "undated_low_pos": 0,
            "robots": 0,
            "robots_unavailable": 0,
            "rate_limited": 0,
            "thin_story": 0,
            "advertorial": 0,
            "url_filter": 0,
            "category_filtered": 0,
            "extract_fail": 0,
        },
        "avg_latency_ms": None,
        "max_latency_ms": None,
        "robots_unknown": False,
        "circuit_breaker_skipped": False,
        "budget_exhausted": False,
    }


def scrape_single_source(
    agent: Any,
    src: dict[str, Any],
    user_agent: str,
    delay_seconds: float,
    ref_time: datetime,
    default_language: str,
    lookback_seconds: float,
    selected_categories: set[str] | None = None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any], str | None]:
    """Scrapes a single source via RSS or HTML homepage link discovery."""
    name = src.get("name", "Unknown Source")
    method = src.get("method", "rss")
    local_urls: set[str] = set()
    local_titles: list[str] = []

    if method == "rss":
        src_articles, stats, err = agent._fetch_rss_source(
            src, user_agent, delay_seconds, ref_time, local_urls, local_titles,
            default_language=default_language, lookback_seconds=lookback_seconds, selected_categories=selected_categories
        )
    elif method in ("html_only", "html"):
        src_articles, stats, err = agent._fetch_html_source(
            src, user_agent, delay_seconds, ref_time, local_urls, local_titles,
            default_language=default_language, lookback_seconds=lookback_seconds, selected_categories=selected_categories
        )
    else:
        agent.logger.warning(f"Unknown method '{method}' for {name}")
        return name, [], agent._init_source_stats(), f"Unknown method '{method}'"

    min_expected = int(src.get("min_expected_articles", 2))
    if not err and stats.get("extracted_ok", 0) < min_expected:
        agent.logger.warning(f"Low yield for {name}: {stats.get('extracted_ok', 0)} articles (expected >= {min_expected})")
    return name, src_articles, stats, err


def run_scrape_all(
    agent: Any,
    target_date: str | None = None,
    source_filter: str | None = None,
    backfill: bool | None = None,
    lookback_hours: float | None = None,
    ref_time: datetime | None = None,
    categories: list[str] | str | None = None,
    interactive: bool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
    """Runs end-to-end multi-source scraping coordinator."""
    agent._start_time = time.monotonic()
    sources_cfg = agent._load_sources_config()
    settings = sources_cfg.get("settings", {})
    agent._runtime_settings = settings
    agent.http.runtime_settings = settings
    user_agent = settings.get("user_agent", "NepalNewsBot/0.1 (personal project)")
    delay_seconds = float(settings.get("request_delay_seconds", 2))
    default_language = normalize_language_code(settings.get("language", "en"))

    is_backfill = agent.backfill if backfill is None else backfill
    effective_lookback_hours = lookback_hours if lookback_hours is not None else (agent.lookback_hours if agent.lookback_hours is not None else settings.get("lookback_hours", 30))
    lookback_seconds = float(effective_lookback_hours) * 3600

    if ref_time is None:
        if is_backfill and target_date:
            try:
                y, m, d = map(int, target_date.split("-"))
                ref_time = datetime(y, m, d, 23, 59, 59, tzinfo=KATHMANDU_TZ)
            except (ValueError, TypeError):
                ref_time = datetime.now(KATHMANDU_TZ)
        else:
            ref_time = datetime.now(KATHMANDU_TZ)

    active_sources: list[dict[str, Any]] = [
        src for src in sources_cfg.get("sources", [])
        if (not source_filter or source_filter.lower() in src.get("name", "").lower())
        and src.get("robots_ok", True) and src.get("enabled", True)
    ]

    effective_interactive = agent.interactive if interactive is None else interactive
    if categories is not None:
        selected_cats = parse_category_input(categories if isinstance(categories, str) else ",".join(categories))
    elif agent.categories is not None:
        selected_cats = list(agent.categories)
    else:
        is_auto = (effective_interactive is False) or (effective_interactive is None and (not sys.stdin.isatty() or bool(os.getenv("PYTEST_CURRENT_TEST"))))
        if is_auto:
            selected_cats = ["headlines"]
        else:
            cat_counts = agent.preflight_scan_feed_categories(active_sources, user_agent, delay_seconds, ref_time)
            selected_cats = prompt_category_selection(cat_counts, interactive=effective_interactive, target_date=target_date)

    agent.selected_categories = selected_cats
    selected_categories_set = set(selected_cats)

    topic_cats = [c for c in selected_cats if c not in ("all", "headlines")]
    if topic_cats:
        active_sources = resolve_section_sources(active_sources, topic_cats, agent.lookback_hours)

    ordered_results: list[tuple[str, list[dict[str, Any]], dict[str, Any], str | None]] = []
    run_parallel = agent._should_run_parallel() and len(active_sources) > 1

    if run_parallel:
        max_workers = min(len(active_sources), 8)
        futures_by_idx: dict[int, Any] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for idx, src in enumerate(active_sources):
                fut = pool.submit(agent._scrape_single_source, src, user_agent, delay_seconds, ref_time, default_language, lookback_seconds, selected_categories=selected_categories_set)
                futures_by_idx[idx] = fut
            for idx in range(len(active_sources)):
                ordered_results.append(futures_by_idx[idx].result())
    else:
        for src in active_sources:
            ordered_results.append(agent._scrape_single_source(src, user_agent, delay_seconds, ref_time, default_language, lookback_seconds, selected_categories=selected_categories_set))

    entity_aliases: dict[str, list[str]] = {}
    try:
        ed_cfg = agent.repo_root / "config" / "editor.yaml"
        if ed_cfg.exists():
            ed_data = yaml.safe_load(ed_cfg.read_text(encoding="utf-8")) or {}
            entity_aliases = ed_data.get("entity_aliases", {})
    except (OSError, yaml.YAMLError):
        pass

    return agent._deduplicate_scraped_articles(ordered_results, entity_aliases)

