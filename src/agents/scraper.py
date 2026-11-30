"""Scraper Agent: Ingests news from RSS feeds and HTML sources into raw/articles.json.

Acts as coordinator delegating transport to scraper_http, parsing to scraper_parsers,
and classification/tagging/scoring to scraper_enrich.
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
import requests
import yaml

from src.agents.base import BaseAgent
from src.utils.editor_cluster import extract_canonical_entities
from src.utils.logging import setup_logger
from src.utils.manifest import load_manifest, save_manifest, update_stage_status
from src.utils.nepali_date import today_npt
from src.utils.office_events import emit_office_event
from src.utils.schema_validate import validate_contract
from src.utils.scraper_http import ScraperHttpClient

from src.utils.scraper_enrich import (
    AVAILABLE_CATEGORIES,
    CATEGORY_ALIAS_MAP,
    DEFAULT_PRIORITY_TAGS,
    EXTRA_CATEGORY_KEYWORDS,
    GENERIC_URL_SEGMENTS,
    KATHMANDU_TZ,
    TAG_CATEGORY_MAP,
    TRACKING_QUERY_PARAMS,
    article_matches_categories,
    canonical_url_key,
    clean_title,
    compute_importance_hint,
    compute_priority_score,
    deduplicate_scraped_articles,
    extract_entry_tags,
    infer_category_hint,
    is_duplicate_title,
    normalize_language_code,
    normalize_url,
    parse_category_input,
    prompt_category_selection,
    resolve_section_sources,
    run_scraper_cli,
    save_scraper_outputs,
    scan_feed_categories,
    write_news_md,
)

from src.utils.scraper_parsers import (
    ABBREV_END_RE,
    BOILERPLATE_PATTERNS,
    _is_abbreviation_boundary,
    _truncate_summary_slice,
    build_text_summary,
    clean_text_content,
    execute_lookback_ladder,
    extract_article,
    extract_html_published_at,
    extract_jsonld_article,
    extract_meta_description,
    fetch_html_source,
    fetch_rss_source,
    init_source_stats,
    is_boilerplate,
    load_feed_cache,
    parse_article_date,
    parse_article_date_with_confidence,
    run_scrape_all,
    save_feed_cache,
    scrape_single_source,
    strip_datelines_and_bylines,
    truncate_at_sentence_boundary,
)

__all__ = [
    "AVAILABLE_CATEGORIES", "CATEGORY_ALIAS_MAP", "DEFAULT_PRIORITY_TAGS", "KATHMANDU_TZ",
    "ScraperAgent", "article_matches_categories", "build_text_summary", "canonical_url_key",
    "clean_text_content", "clean_title", "compute_importance_hint", "compute_priority_score",
    "extract_article", "extract_entry_tags", "extract_html_published_at", "extract_jsonld_article",
    "extract_meta_description", "infer_category_hint", "is_boilerplate", "is_duplicate_title",
    "main", "normalize_language_code", "normalize_url", "parse_article_date",
    "parse_article_date_with_confidence", "parse_category_input", "prompt_category_selection",
    "strip_datelines_and_bylines", "truncate_at_sentence_boundary", "write_news_md",
]


class ScraperAgent(BaseAgent):
    """Scraper Agent coordinator for ingesting articles from RSS and HTML news sources."""

    def __init__(
        self,
        run_dir: Path,
        config: dict[str, Any] | None = None,
        sources_path: Path | str = "config/sources.yaml",
        pipeline_path: Path | str = "config/pipeline.yaml",
        backfill: bool = False,
        lookback_hours: float | None = None,
        cache_dir: Path | str | None = None,
        allow_robots_fallback: bool = False,
        force_source: str | None = None,
        categories: list[str] | str | None = None,
        interactive: bool | None = None,
    ) -> None:
        super().__init__(run_dir, config)
        self.sources_path = Path(sources_path)
        self.pipeline_path = Path(pipeline_path)
        self.logger = setup_logger("scraper")
        self.backfill = backfill or (self.config.get("backfill", False) if self.config else False)
        self.lookback_hours = lookback_hours if lookback_hours is not None else (self.config.get("lookback_hours") if self.config else None)

        if categories is not None:
            self.categories = parse_category_input(categories if isinstance(categories, str) else ",".join(categories))
        elif self.config and self.config.get("categories"):
            cfg_cats = self.config.get("categories")
            self.categories = parse_category_input(cfg_cats if isinstance(cfg_cats, str) else ",".join(cfg_cats))
        else:
            self.categories = None

        self.interactive = interactive if interactive is not None else (self.config.get("interactive") if self.config else None)
        self.selected_categories: list[str] = self.categories or []
        repo_root = Path(__file__).resolve().parent.parent.parent
        self.repo_root = repo_root

        is_external = False
        try:
            is_external = self.run_dir and not self.run_dir.resolve().is_relative_to(repo_root.resolve())
        except (ValueError, OSError):
            pass

        self.cache_dir = Path(cache_dir) if cache_dir else (self.run_dir / "cache" if is_external else repo_root / "data" / "cache")
        self.allow_robots_fallback = allow_robots_fallback or (self.config.get("allow_robots_fallback", False) if self.config else False)
        self._force_src = force_source or (self.config.get("force_source") if self.config else None)
        self._cb_file = (self.run_dir / "source_health.json") if is_external else (self.repo_root / "data" / "state" / "source_health.json")

        self._editor_categories_cache: dict[str, list[str]] | None = None
        self._editor_config_cache: dict[str, Any] | None = None
        self._runtime_settings: dict[str, Any] = {}
        self._start_time: float | None = None

        self.http = ScraperHttpClient(
            cache_dir=self.cache_dir,
            runtime_settings=self._runtime_settings,
            logger_instance=self.logger,
            allow_robots_fallback=self.allow_robots_fallback,
            force_source=self._force_src,
            agent=self,
        )
        self.http._circuit_breaker_file = self._cb_file
        self.last_domain_request = self.http.last_domain_request
        self._domain_locks = self.http._domain_locks
        self._domain_locks_guard = self.http._domain_locks_guard
        self._domain_cooldowns = self.http._domain_cooldowns
        self.robot_parsers = self.http.robot_parsers
        self._robots_failed = self.http._robots_failed
        self._robots_lock = self.http._robots_lock
        self._circuit_breaker_lock = self.http._circuit_breaker_lock
        self._sessions = self.http._sessions
        self._last_http_status = self.http._last_http_status

    @property
    def name(self) -> str:
        return "scraper"

    @property
    def schema_contract_path(self) -> str | None:
        return "contracts/articles.schema.json"

    @property
    def _circuit_breaker_file(self) -> Path:
        return self._cb_file

    @_circuit_breaker_file.setter
    def _circuit_breaker_file(self, val: Path) -> None:
        self._cb_file = val
        if hasattr(self, "http"):
            self.http._circuit_breaker_file = val

    @property
    def force_source(self) -> str | None:
        return self._force_src

    @force_source.setter
    def force_source(self, val: str | None) -> None:
        self._force_src = val
        if hasattr(self, "http"):
            self.http.force_source = val

    def _get_session(self, domain: str) -> Any:
        return self.http.get_session(domain)

    def _close_sessions(self) -> None:
        self.http.close_sessions()

    def _get_domain_lock(self, domain: str) -> threading.Lock:
        return self.http.get_domain_lock(domain)

    def _respect_request_delay(self, url: str, delay_seconds: float) -> None:
        self.http.respect_request_delay(url, delay_seconds)

    def fetch_with_retry(self, url: str, user_agent: str, delay_seconds: float, **kwargs: Any) -> Any:
        return self.http.fetch_with_retry(url, user_agent, delay_seconds, **kwargs)

    def _load_cached_robots(self, domain: str, ttl_seconds: float = 86400.0) -> tuple[bool, str | None, bool]:
        return self.http.load_cached_robots(domain, ttl_seconds)

    def _save_cached_robots(self, domain: str, body: str | None, failure: bool = False) -> None:
        self.http.save_cached_robots(domain, body, failure)

    def _get_robot_parser(self, domain: str, user_agent: str, delay_seconds: float) -> tuple[bool, Any, str | None]:
        return self.http.get_robot_parser(domain, user_agent, delay_seconds)

    def _check_robots_for_url(self, url: str, user_agent: str, delay_seconds: float) -> tuple[bool, str | None]:
        return self.http.check_robots_for_url(url, user_agent, delay_seconds)

    def _is_url_allowed_by_robots(self, url: str, user_agent: str, delay_seconds: float) -> bool:
        return self.http.is_url_allowed_by_robots(url, user_agent, delay_seconds)

    def _load_circuit_breaker_state(self) -> dict[str, Any]:
        return self.http.load_circuit_breaker_state()

    def _save_circuit_breaker_state(self, state: dict[str, Any]) -> None:
        self.http.save_circuit_breaker_state(state)

    def _is_circuit_breaker_tripped(self, source_name: str, cb_cfg: dict[str, Any] | None = None) -> bool:
        return self.http.is_circuit_breaker_tripped(source_name, cb_cfg)

    def _record_circuit_breaker_outcome(self, source_name: str, kept: int, error: str | None = None, cb_cfg: dict[str, Any] | None = None, stats: dict[str, Any] | None = None) -> None:
        self.http.record_circuit_breaker_outcome(source_name, kept, error, cb_cfg, stats)

    def _load_feed_cache(self, source_name: str) -> dict[str, Any] | None:
        return load_feed_cache(self.cache_dir, source_name)

    def _save_feed_cache(self, source_name: str, etag: str | None, last_modified: str | None, raw_xml: str) -> None:
        save_feed_cache(self.cache_dir, source_name, etag, last_modified, raw_xml)

    def _fetch_rss_source(self, *args: Any, **kwargs: Any) -> Any:
        return fetch_rss_source(self, *args, **kwargs)

    def _fetch_html_source(self, *args: Any, **kwargs: Any) -> Any:
        return fetch_html_source(self, *args, **kwargs)

    def _extract_article(self, *args: Any, **kwargs: Any) -> Any:
        return extract_article(self, *args, **kwargs)

    def _write_news_md(self, file_path: Path, articles: list[dict[str, Any]], run_date: str, stats: dict[str, dict[str, Any]], degraded: bool = False, min_eligible: int = 6) -> None:
        write_news_md(file_path, articles, run_date, stats, degraded, min_eligible, getattr(self, "selected_categories", ["headlines"]))

    def _load_sources_config(self) -> dict[str, Any]:
        path = self.sources_path if self.sources_path.is_absolute() else (self.repo_root / self.sources_path)
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _load_pipeline_config(self) -> dict[str, Any]:
        path = self.pipeline_path if self.pipeline_path.is_absolute() else (self.repo_root / self.pipeline_path)
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _get_min_full_text_words(self) -> int:
        if self._editor_config_cache is None:
            try:
                ed_path = self.repo_root / "config" / "editor.yaml"
                if ed_path.exists():
                    self._editor_config_cache = yaml.safe_load(ed_path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                self._editor_config_cache = {}
        return int((self._editor_config_cache or {}).get("clustering", {}).get("min_full_text_words", 60))

    def _load_editor_categories(self) -> dict[str, list[str]]:
        if self._editor_categories_cache is not None:
            return self._editor_categories_cache
        cats: dict[str, list[str]] = {}
        try:
            ed_path = self.repo_root / "config" / "editor.yaml"
            if ed_path.exists():
                data = yaml.safe_load(ed_path.read_text(encoding="utf-8")) or {}
                if isinstance(data.get("categories"), dict):
                    cats = {str(k): list(v or []) for k, v in data["categories"].items()}
        except (OSError, yaml.YAMLError):
            pass
        self._editor_categories_cache = cats
        return cats

    def _init_source_stats(self) -> dict[str, Any]:
        return init_source_stats()

    def _finalize_latency_stats(self, stats: dict[str, Any], latencies: list[float]) -> None:
        if latencies:
            stats["avg_latency_ms"] = round(sum(latencies) / len(latencies), 1)
            stats["min_latency_ms"] = round(min(latencies), 1)
            stats["max_latency_ms"] = round(max(latencies), 1)

    def _should_run_parallel(self) -> bool:
        if self.config and "execution" in self.config:
            return bool(self.config["execution"].get("allow_parallel", True))
        try:
            pipeline_cfg = self._load_pipeline_config()
            return bool(pipeline_cfg.get("execution", {}).get("allow_parallel", True))
        except (OSError, yaml.YAMLError):
            return True

    def _scrape_single_source(self, src: dict[str, Any], user_agent: str, delay_seconds: float, ref_time: datetime, default_language: str, lookback_seconds: float, selected_categories: set[str] | None = None) -> tuple[str, list[dict[str, Any]], dict[str, Any], str | None]:
        return scrape_single_source(self, src, user_agent, delay_seconds, ref_time, default_language, lookback_seconds, selected_categories)

    def _extract_entities_from_article(self, article: dict[str, Any], entity_aliases: dict[str, list[str]]) -> set[str]:
        text = f"{article.get('title', '')} {article.get('text_summary', '')}"
        return extract_canonical_entities(text, entity_aliases=entity_aliases)

    def preflight_scan_feed_categories(self, active_sources: list[dict[str, Any]], user_agent: str, delay_seconds: float, ref_time: datetime) -> dict[str, int]:
        return scan_feed_categories(self, active_sources, user_agent, delay_seconds, ref_time)

    def _deduplicate_scraped_articles(self, ordered_results: list[tuple[str, list[dict[str, Any]], dict[str, Any], str | None]], entity_aliases: dict[str, list[str]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
        return deduplicate_scraped_articles(ordered_results, entity_aliases, self._runtime_settings.get("dedupe_mode", "url"), self.logger)

    def scrape_all(
        self,
        target_date: str | None = None,
        source_filter: str | None = None,
        backfill: bool | None = None,
        lookback_hours: float | None = None,
        ref_time: datetime | None = None,
        categories: list[str] | str | None = None,
        interactive: bool | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
        return run_scrape_all(self, target_date, source_filter, backfill, lookback_hours, ref_time, categories, interactive)

    def run(self, manifest: dict[str, Any]) -> list[str]:
        """Executes the Scraper Agent within the multi-agent pipeline."""
        try:
            return self._run_internal(manifest)
        finally:
            self._close_sessions()

    def _run_internal(self, manifest: dict[str, Any]) -> list[str]:
        target_date = manifest.get("date")
        pipeline_cfg = self._load_pipeline_config()
        scraper_st = next((st for st in pipeline_cfg.get("stages", []) if st.get("id") == "scraper"), {})

        if not self._runtime_settings:
            sources_cfg = self._load_sources_config()
            self._runtime_settings = sources_cfg.get("settings", {})
            self.http.runtime_settings = self._runtime_settings

        min_eligible = int(scraper_st.get("min_eligible_articles", scraper_st.get("min_articles", 6)))
        degraded_floor = int(scraper_st.get("degraded_floor", 3))
        degradation_lookback = float(scraper_st.get("degradation_lookback_hours", 48.0))
        lookback_normal = float(self.lookback_hours if self.lookback_hours is not None else self._runtime_settings.get("lookback_hours", 30.0))

        effective_cats = self.categories or manifest.get("selected_categories") or manifest.get("stages", {}).get("scraper", {}).get("metrics", {}).get("selected_categories")
        if effective_cats and "all" not in effective_cats and len(effective_cats) == 1:
            min_eligible = min(min_eligible, 3)

        self.logger.info(f"Running Scraper Agent for run date: {target_date} (min_eligible={min_eligible})")
        articles, per_source_stats, errors = self.scrape_all(target_date=target_date, backfill=self.backfill, lookback_hours=lookback_normal, categories=effective_cats, interactive=self.interactive)

        degraded_pass = False
        degradation_reasons: list[str] = []

        if len(articles) < min_eligible:
            articles, per_source_stats, errors, degraded_pass, degradation_reasons = execute_lookback_ladder(
                self, target_date, min_eligible, degraded_floor, degradation_lookback,
                effective_cats, articles, per_source_stats, errors
            )

        return save_scraper_outputs(
            self, articles, per_source_stats, errors, degraded_pass, degradation_reasons,
            target_date, min_eligible, manifest
        )


def main() -> int:
    """Standalone CLI entry point for testing and debugging the Scraper Agent."""
    return run_scraper_cli(ScraperAgent)


if __name__ == "__main__":
    sys.exit(main())
