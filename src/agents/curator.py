"""Curator Agent for Nepal News Bot.

Responsible for Step 1 of editorial pipeline:
- Cross-day deduplication and prior story history loading
- Content clustering and topic category filtering
- Speech-rate budget calculation and freezing (budget.json)
- Editor briefing generation (editor_brief.md) and shortlist compilation (shortlist.json)
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
import logging
from pathlib import Path
from typing import Any
import yaml

from src.agents.base import BaseAgent
from src.utils.daily_ops import write_status_md
from src.utils.editor_brief import generate_editor_brief
from src.utils.editor_budget import (
    calculate_words_per_second_details,
    compute_word_budget,
)
from src.utils.editor_cluster import (
    cluster_articles,
    extract_spine_numbers,
    parse_timestamp,
)
from src.utils.editor_validator import load_editor_config
from src.utils.logging import setup_logger
from src.utils.manifest import (
    reconcile_manifest_status,
    save_manifest,
    update_stage_status,
)
from src.utils.office_events import emit_office_event
from src.utils.scraper_enrich import CATEGORY_ALIAS_MAP

logger = setup_logger("curator")


class CuratorAgent(BaseAgent):
    """Curator Agent handles story deduplication, clustering, budget calculation, and briefing."""

    def __init__(
        self,
        run_dir: Path | str,
        config: dict[str, Any] | None = None,
        categories: list[str] | str | None = None,
    ) -> None:
        super().__init__(run_dir, config)
        self.script_dir = self.run_dir / "script"
        self.script_dir.mkdir(parents=True, exist_ok=True)
        self.editor_cfg, self.whitelist = load_editor_config()
        self.categories = categories

    @property
    def name(self) -> str:
        return "curator"

    @property
    def schema_contract_path(self) -> str | None:
        return None

    def _get_default_run_kind(self) -> str:
        """Reads default_run_kind from config/pipeline.yaml (defaults to 'test')."""
        cfg_path = Path("config/pipeline.yaml")
        if cfg_path.exists():
            try:
                data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                rk = data.get("execution", {}).get("default_run_kind")
                if rk in ("test", "production"):
                    return str(rk)
            except Exception:
                pass
        return "test"

    def _load_prior_stories(self) -> list[dict[str, Any]]:
        """Loads aired story scenes from recent prior run directories for cross-day deduplication."""
        try:
            target_dt = date.fromisoformat(self.run_dir.name)
        except ValueError:
            return []

        lookback_days = int(self.editor_cfg.get("deduplication", {}).get("cross_day_lookback_days", 2))
        if lookback_days <= 0:
            return []

        prior_stories: list[dict[str, Any]] = []
        runs_root = self.run_dir.parent
        for delta in range(1, lookback_days + 1):
            prev_date = (target_dt - timedelta(days=delta)).isoformat()
            prev_dir = runs_root / prev_date / "script"
            script_path = prev_dir / "script.json"
            if not script_path.exists():
                continue

            try:
                prev_script = json.loads(script_path.read_text(encoding="utf-8"))
            except Exception:
                continue

            approved_ts = self._resolve_prior_approved_ts(prev_dir, prev_script, script_path)
            selected_ids = self._load_prior_selected_ids(prev_dir)

            for sc in prev_script.get("scenes", []):
                if sc.get("type") == "story":
                    prior_stories.append(self._build_prior_story_entry(sc, prev_date, approved_ts, selected_ids, target_dt.year))
        return prior_stories

    def _resolve_prior_approved_ts(self, prev_dir: Path, prev_script: dict[str, Any], script_path: Path) -> float:
        app_path = prev_dir / "approval.json"
        if app_path.exists():
            try:
                return parse_timestamp(json.loads(app_path.read_text(encoding="utf-8")).get("approved_at"))
            except Exception:
                pass
        return parse_timestamp(prev_script.get("validated_at")) or script_path.stat().st_mtime

    def _load_prior_selected_ids(self, prev_dir: Path) -> list[str]:
        sel_path = prev_dir / "selection.json"
        if sel_path.exists():
            try:
                sel_data = json.loads(sel_path.read_text(encoding="utf-8"))
                return [str(it.get("cluster_id", "")) for it in sel_data.get("selected_clusters", []) if isinstance(it, dict)]
            except Exception:
                pass
        return []

    def _build_prior_story_entry(self, sc: dict[str, Any], prev_date: str, approved_ts: float, sel_ids: list[str], target_year: int) -> dict[str, Any]:
        hl = sc.get("headline", "")
        narr = sc.get("narration", "")
        return {
            "run_date": prev_date,
            "title": hl,
            "narration": narr,
            "source_urls": sc.get("source_urls", []),
            "approved_ts": approved_ts,
            "selected_cluster_ids": sel_ids,
            "numbers": extract_spine_numbers(f"{hl} {narr}", exclude_years={target_year}),
            "pseudo_article": {"title": hl, "text_summary": narr, "full_text": narr},
        }

    def _filter_clusters_by_category(self, shortlist: list[dict[str, Any]], manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
        raw_cats = self.categories or manifest.get("selected_categories") or manifest.get("stages", {}).get("scraper", {}).get("metrics", {}).get("selected_categories") or []
        if isinstance(raw_cats, str):
            raw_cats = [c.strip() for c in raw_cats.split(",") if c.strip()]
        selected_cats = [str(c).strip().lower() for c in raw_cats if str(c).strip()]

        if not selected_cats or "all" in selected_cats or "headlines" in selected_cats:
            return shortlist, selected_cats

        allowed = {alias for sel in selected_cats for alias in CATEGORY_ALIAS_MAP.get(sel, {sel})}
        filtered = []
        for cl in shortlist:
            c_cat = str(cl.get("category_guess") or "other").strip().lower()
            if c_cat in allowed:
                filtered.append(cl)
            elif c_cat == "other":
                if {str(a.get("category_hint") or "").strip().lower() for a in cl.get("articles", [])} & allowed:
                    filtered.append(cl)

        if filtered:
            logger.info(f"Filtered to {len(filtered)} cluster(s) within {selected_cats}.")
            return filtered, selected_cats
        return shortlist, selected_cats

    def _resolve_word_budget(
        self,
        shortlist: list[dict[str, Any]],
        manifest: dict[str, Any],
        selected_cats: list[str],
        budget_details: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], float, str, str]:
        budget_path = self.script_dir / "budget.json"
        forced_format = manifest.get("format") or manifest.get("mode")
        if forced_format in ("headlines", "focused"):
            mode = forced_format
        elif selected_cats and "all" not in selected_cats and "headlines" not in selected_cats:
            mode = "focused"
        elif len(shortlist) < 10:
            mode = "focused"
        else:
            mode = "headlines"

        if budget_path.exists():
            frozen = json.loads(budget_path.read_text(encoding="utf-8"))
            wps, sps = float(frozen["words_per_second"]), float(frozen.get("syllables_per_second", 3.3))
            saved_mode = forced_format or frozen.get("format") or mode
            # Reconcile if frozen format contradicts manifest category configuration
            if not forced_format and frozen.get("format") == "focused" and not (selected_cats and "all" not in selected_cats and "headlines" not in selected_cats) and len(shortlist) >= 10:
                saved_mode = "headlines"

            if saved_mode != frozen.get("format"):
                comma_pause = float(frozen.get("comma_pause_sec", 0.25))
                period_pause = float(frozen.get("period_pause_sec", 0.55))
                budget = compute_word_budget(wps, sps=sps, comma_pause_sec=comma_pause, period_pause_sec=period_pause, format=saved_mode, cluster_count=len(shortlist))
                payload = {
                    "words_per_second": wps,
                    "syllables_per_second": sps,
                    "comma_pause_sec": comma_pause,
                    "period_pause_sec": period_pause,
                    "source": frozen.get("source"),
                    "source_file": frozen.get("source_file"),
                    "calculation": frozen.get("calculation"),
                    "format": saved_mode,
                    **{k: v for k, v in budget.items() if k not in ("words_per_second", "syllables_per_second", "comma_pause_sec", "period_pause_sec")},
                }
                budget_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                return budget, wps, frozen.get("calculation", f"Reconciled budget: {wps:.2f} wps"), saved_mode

            budget = compute_word_budget(wps, sps=sps, format=saved_mode, cluster_count=len(shortlist))
            for k, v in frozen.items():
                if k not in ("words_per_second", "syllables_per_second"):
                    budget[k] = v
            budget["format"] = saved_mode
            return budget, wps, frozen.get("calculation", f"Frozen budget: {wps:.2f} wps"), saved_mode

        details = budget_details or calculate_words_per_second_details(self.run_dir.parent)
        wps, sps = float(details["words_per_second"]), float(details.get("syllables_per_second", 3.3))
        comma_pause = float(details.get("comma_pause_sec", 0.25))
        period_pause = float(details.get("period_pause_sec", 0.55))
        budget = compute_word_budget(wps, sps=sps, comma_pause_sec=comma_pause, period_pause_sec=period_pause, format=mode, cluster_count=len(shortlist))
        payload = {
            "words_per_second": wps,
            "syllables_per_second": sps,
            "comma_pause_sec": comma_pause,
            "period_pause_sec": period_pause,
            "source": details.get("source"),
            "source_file": details.get("source_file"),
            "calculation": details.get("calculation"),
            "format": mode,
            **{k: v for k, v in budget.items() if k not in ("words_per_second", "syllables_per_second", "comma_pause_sec", "period_pause_sec")},
        }
        budget_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return budget, wps, str(details.get("message", "")), mode

    def prepare(self, manifest: dict[str, Any]) -> list[str]:
        if manifest.get("status") == "abandoned":
            raise RuntimeError(f"Run '{self.run_dir.name}' is abandoned. No stage may run on it.")

        raw_path = self.run_dir / "raw" / "articles.json"
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing raw articles input: {raw_path}")
        articles = json.loads(raw_path.read_text(encoding="utf-8"))

        prior = self._load_prior_stories()
        budget_path = self.script_dir / "budget.json"
        budget_details = None

        if budget_path.exists():
            shortlist, op_cl, st_cl = cluster_articles(articles, self.editor_cfg, True, True, None, prior)
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_cl = pool.submit(cluster_articles, articles, self.editor_cfg, True, True, None, prior)
                fut_bg = pool.submit(calculate_words_per_second_details, self.run_dir.parent)
                shortlist, op_cl, st_cl = fut_cl.result()
                budget_details = fut_bg.result()

        shortlist, sel_cats = self._filter_clusters_by_category(shortlist, manifest)
        (self.script_dir / "shortlist.json").write_text(json.dumps(shortlist, indent=2), encoding="utf-8")
        budget, wps, calib, mode = self._resolve_word_budget(shortlist, manifest, sel_cats, budget_details)

        run_kind = manifest.get("run_kind") or self._get_default_run_kind()
        manifest["run_kind"] = run_kind
        brief = generate_editor_brief(self.run_dir.name, budget, calib, shortlist, op_cl, st_cl, run_kind, budget.get("format", mode), sel_cats, self.editor_cfg.get("intro_templates"))
        (self.script_dir / "editor_brief.md").write_text(brief, encoding="utf-8")

        self._record_prepare_manifest(manifest, articles, shortlist, op_cl, st_cl, wps, budget, run_kind, sel_cats)
        emit_office_event(self.run_dir, "packet_handoff", stage="editor", from_station="editor", to_station="boss", artifact="script/editor_brief.md", label="editor_brief.md (Needs Writer)")
        emit_office_event(self.run_dir, "boss_alert", stage="editor", status="prepared", message="Editor brief ready — draft script needed.")
        return [str(self.script_dir / "shortlist.json"), str(self.script_dir / "editor_brief.md"), str(budget_path)]

    def _record_prepare_manifest(self, manifest: dict[str, Any], articles: list[Any], shortlist: list[Any], op_cl: list[Any], st_cl: list[Any], wps: float, budget: dict[str, Any], run_kind: str, sel_cats: list[str]) -> None:
        mf_path = self.run_dir / "manifest.json"
        if not mf_path.exists():
            return
        manifest["run_kind"] = run_kind
        if sel_cats and not manifest.get("selected_categories"):
            manifest["selected_categories"] = sel_cats
        outs = ["script/shortlist.json", "script/editor_brief.md", "script/budget.json"]
        metrics = {"total_raw_articles": len(articles), "shortlisted_clusters": len(shortlist), "excluded_opinion_clusters": len(op_cl), "excluded_stale_preview_clusters": len(st_cl), "words_per_second": wps, "target_total_words": budget["target_total_words"], "word_budget_range": [budget["min_total_words"], budget["max_total_words"]]}
        update_stage_status(manifest, "editor", "prepared", output_files=outs, metrics=metrics)
        reconcile_manifest_status(manifest, run_dir=self.run_dir, active_process=False)
        save_manifest(manifest, mf_path)
        write_status_md(self.run_dir, manifest)

    def run(self, manifest: dict[str, Any]) -> list[str]:
        return self.prepare(manifest)
