"""Media Agent facade for Nepal News Bot.

Coordinates the visual sourcing and normalization pipeline by delegating to:
- MediaScoutAgent (shot planning, stock search & ranking, candidate pack generation)
- MediaConformAgent (asset download/normalization, pick application, media_manifest assembly)
Maintains 100% backwards compatibility with existing orchestrator stages, tests, and CLI.
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
import sys
from typing import Any
import yaml

from src.agents.base import BaseAgent
from src.agents.media_conform import MediaConformAgent
from src.agents.media_scout import MediaScoutAgent
from src.utils.daily_ops import write_status_md
from src.utils.logging import setup_logger
from src.utils.manifest import (
    load_manifest,
    reconcile_manifest_status,
    save_manifest,
    update_stage_status,
)
from src.utils.media_review import save_candidate_thumbnail as save_candidate_thumbnail
from src.utils.office_events import emit_office_event

logger = setup_logger("media")

__all__ = [
    "MediaAgent",
    "MediaConformAgent",
    "MediaScoutAgent",
    "save_candidate_thumbnail",
]


class MediaAgent(BaseAgent):
    """Media Agent facade coordinating visual scouting and conform pipeline."""

    def __init__(
        self,
        run_dir: Path | str,
        config: dict[str, Any] | None = None,
        media_config_path: Path | str = "config/media.yaml",
        offline: bool = False,
        allow_fixture: bool = False,
        auto: bool = False,
        dry_run: bool = False,
        orientation: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(run_dir, config)
        self.media_config_path = Path(media_config_path)
        self.offline = offline
        self.allow_fixture = allow_fixture
        self.auto = auto
        self.dry_run = dry_run
        self.orientation = orientation

        self.media_config = self._load_yaml(self.media_config_path)
        resolved_orient = orientation
        if not resolved_orient and self.config:
            for stg in self.config.get("stages", []):
                if isinstance(stg, dict) and stg.get("id") == "media" and stg.get("orientation"):
                    resolved_orient = stg.get("orientation")
                    break
        if resolved_orient:
            self.media_config.setdefault("settings", {})["orientation"] = resolved_orient
            if resolved_orient == "vertical":
                self.media_config["settings"]["resolution"] = [1080, 1920]
            else:
                self.media_config["settings"]["resolution"] = [1920, 1080]

        self.scout = MediaScoutAgent(
            run_dir,
            config=config,
            media_config=self.media_config,
            offline=offline,
            allow_fixture=allow_fixture,
            orientation=resolved_orient,
        )
        self.conform = MediaConformAgent(
            run_dir,
            config=config,
            media_config=self.media_config,
            offline=offline,
            allow_fixture=allow_fixture,
            cache_mgr=self.scout.cache_mgr,
            selector=self.scout.selector,
            orientation=resolved_orient,
        )

        # Backwards compatibility attributes for external test inspections
        self.media_config = self.scout.media_config
        self.warnings: list[str] = self.conform.warnings

    @property
    def cache_mgr(self) -> Any:
        return self.scout.cache_mgr

    @cache_mgr.setter
    def cache_mgr(self, mgr: Any) -> None:
        self.scout.cache_mgr = mgr
        self.conform.cache_mgr = mgr

    @property
    def selector(self) -> Any:
        return self.scout.selector

    @selector.setter
    def selector(self, sel: Any) -> None:
        self.scout.selector = sel
        self.conform.selector = sel

    @property
    def sources(self) -> dict[str, Any]:
        return getattr(self.selector, "sources", {})

    def _load_yaml(self, path: Path) -> dict[str, Any]:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    @property
    def name(self) -> str:
        return "media"

    @property
    def schema_contract_path(self) -> str | None:
        return "contracts/media_manifest.schema.json"

    def _load_inputs(self, require_timeline: bool = True) -> tuple[dict[str, Any], dict[str, Any] | None]:
        if require_timeline:
            return self.conform._load_inputs()
        return self.scout._load_inputs()

    def run_candidates(self, candidates_k: int = 6) -> dict[str, Any]:
        """Runs candidate discovery mode: gathers top K visual candidates and builds picker UI."""
        mod = sys.modules.get("src.agents.media")
        if mod and hasattr(mod, "save_candidate_thumbnail"):
            self.scout.save_thumbnail_fn = getattr(mod, "save_candidate_thumbnail")
        return self.scout.run_candidates(candidates_k=candidates_k)

    def apply_picks(self, picks_file: Path | str) -> list[str]:
        """Applies human visual review choices from picks.json and normalizes assets."""
        outs = self.conform.apply_picks(picks_file)
        self.warnings = self.conform.warnings
        return outs

    def run_conform(self, picks_file: Path | str | None = None) -> list[str]:
        """Applies available picks file without re-running candidate discovery."""
        outs = self.conform.run_conform(picks_file=picks_file)
        self.warnings = self.conform.warnings
        return outs

    def run_auto(self, manifest: dict[str, Any] | None = None, candidates_k: int = 6) -> list[str]:
        """Runs visual stage in automatic mode: plans, auto-picks top candidate, and conforms."""
        import time
        t_start = time.time()
        candidates_data = self.scout.run_candidates(candidates_k=candidates_k)

        picks_map: dict[str, dict[str, Any]] = {}
        clips_picked, cards_picked = 0, 0
        for sh in candidates_data.get("shots", []):
            sh_id = sh["shot_id"]
            if sh.get("auto_pick_type") == "clip" and sh.get("auto_pick_id"):
                cand_obj = next((c for c in sh.get("candidates", []) if c.get("id") == sh["auto_pick_id"]), None)
                picks_map[sh_id] = {
                    "action": "pick",
                    "scene_id": sh["scene_id"],
                    "shot_index": sh["shot_index"],
                    "candidate_id": sh["auto_pick_id"],
                    "source": cand_obj.get("source") if cand_obj else None,
                }
                clips_picked += 1
            else:
                picks_map[sh_id] = {
                    "action": "card",
                    "scene_id": sh["scene_id"],
                    "shot_index": sh["shot_index"],
                    "card_text": sh.get("scene_headline") or sh["scene_id"],
                }
                cards_picked += 1

        auto_picks_path = self.run_dir / "media" / "review" / "auto_picks.json"
        auto_picks_path.parent.mkdir(parents=True, exist_ok=True)
        auto_picks_path.write_text(json.dumps({
            "date": self.run_dir.name,
            "mode": "auto",
            "min_relevance": candidates_data.get("min_relevance"),
            "picks": picks_map,
        }, indent=2), encoding="utf-8")

        applied_outputs = self.conform.apply_picks(auto_picks_path)
        self.warnings = self.conform.warnings

        wall_time = round(time.time() - t_start, 2)
        if manifest and "stages" in manifest and "media" in manifest["stages"]:
            manifest["stages"]["media"]["metrics"] = {
                "auto_mode": True,
                "total_shots": len(candidates_data.get("shots", [])),
                "auto_clips_count": clips_picked,
                "auto_cards_count": cards_picked,
                "min_relevance": candidates_data.get("min_relevance"),
                "wall_time_sec": wall_time,
                "warnings_count": len(self.warnings),
            }
        return list(dict.fromkeys(applied_outputs + ["media/shot_plan.json", "media/review/picker.html"]))

    def _validate_manifest_shots(self, manifest_shots: list[dict[str, Any]], planned_scenes: list[Any]) -> None:
        self.conform._validate_manifest_shots(manifest_shots, planned_scenes)

    def run(self, manifest: dict[str, Any], auto: bool | None = None) -> list[str]:
        """Executes full media sourcing and normalization pipeline."""
        use_auto = self.auto if auto is None else auto
        if use_auto:
            return self.run_auto(manifest=manifest)

        # If picks exist, conform them
        picks_file = self.run_dir / "media" / "review" / "picks_ui.json"
        if not picks_file.exists():
            picks_file = self.run_dir / "media" / "picks.json"
        if not picks_file.exists():
            picks_file = self.run_dir / "media" / "review" / "picks.json"
        if picks_file.exists():
            return self.run_conform(picks_file=picks_file)

        return self.run_auto(manifest=manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Nepal News Bot Media Agent.")
    parser.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"), help="Run date in YYYY-MM-DD")
    parser.add_argument("--runs-dir", default="data/runs", help="Base runs directory")
    parser.add_argument("--offline", action="store_true", help="Run offline using cached assets only")
    parser.add_argument("--allow-fixture", action="store_true", help="Allow running on fixture script data")
    parser.add_argument("--candidates", action="store_true", help="Run candidate planning only without downloading")
    parser.add_argument("--auto", action="store_true", help="Run automatic pick selection and conform")
    parser.add_argument("--picks", default=None, help="Picks file to apply")
    args = parser.parse_args()

    run_dir = Path(args.runs_dir) / args.date
    if not run_dir.exists():
        print(f"Error: Run directory not found: {run_dir}", file=sys.stderr)
        sys.exit(1)

    agent = MediaAgent(run_dir, offline=args.offline, allow_fixture=args.allow_fixture, auto=args.auto)
    manifest_path = run_dir / "manifest.json"
    manifest = load_manifest(manifest_path) if manifest_path.exists() else {}

    if args.candidates:
        agent.run_candidates()
    elif args.picks:
        agent.apply_picks(args.picks)
    else:
        agent.run(manifest)
    print("Media Agent execution complete.")


if __name__ == "__main__":
    main()
