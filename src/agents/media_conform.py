"""Media Conform Agent for Nepal News Bot.

Responsible for asset normalization, pick application, and media manifest assembly:
- Applies user visual review selections from picks.json or runs automated pick conform
- Downloads, normalizes, crops, and validates media assets to broadcast spec (1920x1080/1080x1920)
- Enforces license compliance, domain blocklists, and perceptual hash duplicate guards
- Produces media_manifest.json, shot_plan.json, credits.md, and per-scene contact sheets
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any
import yaml

from src.agents.base import BaseAgent
from src.utils.logging import setup_logger
from src.utils.media_cache import MediaCacheManager
from src.utils.media_conform_ops import (
    conform_card_shot,
    conform_link_shot,
    conform_own_file_shot,
    conform_pick_shot,
    validate_manifest_shots,
    write_conform_deliverables,
)
from src.utils.media_selector import MediaSelector
from src.utils.shot_planner import plan_shots_for_scenes

logger = setup_logger("media_conform")


class MediaConformAgent(BaseAgent):
    """Media Conform Agent normalizes selected assets and validates the final media manifest."""

    def __init__(
        self,
        run_dir: Path | str,
        config: dict[str, Any] | None = None,
        media_config: dict[str, Any] | None = None,
        offline: bool = False,
        allow_fixture: bool = False,
        cache_mgr: MediaCacheManager | None = None,
        selector: MediaSelector | None = None,
        orientation: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(run_dir, config)
        self.offline = offline
        self.allow_fixture = allow_fixture
        self.media_config = media_config if media_config is not None else self._load_media_config()
        self.orientation = orientation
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

        cache_dir = self.media_config.get("settings", {}).get("cache_dir", "data/media_cache")
        user_agent = self.media_config.get("settings", {}).get("user_agent", "NepalNewsBot/1.0")
        ttl_seconds = int(self.media_config.get("settings", {}).get("cache_ttl_hours", 24)) * 3600
        self.cache_mgr = cache_mgr or MediaCacheManager(
            cache_dir=cache_dir,
            user_agent=user_agent,
            ttl_seconds=ttl_seconds,
        )
        self.selector = selector or MediaSelector(self.media_config, cache_mgr=self.cache_mgr, offline=self.offline)
        self.warnings: list[str] = []

    def _load_media_config(self) -> dict[str, Any]:
        p = Path("config/media.yaml")
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    @property
    def name(self) -> str:
        return "media_conform"

    @property
    def schema_contract_path(self) -> str | None:
        return "contracts/media_manifest.schema.json"

    def _load_inputs(self) -> tuple[dict[str, Any], dict[str, Any]]:
        script_path = self.run_dir / "script" / "script.json"
        if not script_path.exists():
            script_path = self.run_dir.parent.parent / "runs" / self.run_dir.name / "script" / "script.json"
        timeline_path = self.run_dir / "timeline" / "timeline.json"
        if not timeline_path.exists():
            timeline_path = self.run_dir / "timeline.json"
        if not script_path.exists():
            raise FileNotFoundError(f"Missing required script.json at {script_path}")
        if not timeline_path.exists():
            raise FileNotFoundError(f"Missing required timeline.json at {timeline_path}")
        return json.loads(script_path.read_text(encoding="utf-8")), json.loads(timeline_path.read_text(encoding="utf-8"))

    def _verify_provenance_gate(self, script_data: dict[str, Any]) -> None:
        if script_data.get("origin") == "fixture":
            if not self.allow_fixture:
                raise ValueError("Refusing to run on fixture script data without --allow-fixture.")
            return

        app_file = self.run_dir / "script" / "approval.json"
        if not app_file.exists():
            raise ValueError("script changed after approval, re-run validate and approve")
        app_data = json.loads(app_file.read_text(encoding="utf-8"))
        script_path = self.run_dir / "script" / "script.json"
        if app_data.get("script_sha256") != hashlib.sha256(script_path.read_bytes()).hexdigest():
            raise ValueError("script changed after approval, re-run validate and approve")

        from src.utils.approval_gate import compute_validator_fingerprint, extract_script_validation_fingerprint
        curr_fp = extract_script_validation_fingerprint(compute_validator_fingerprint())
        app_fp = extract_script_validation_fingerprint(app_data.get("validator_fingerprint"))
        if app_fp and app_fp != curr_fp:
            raise ValueError("validator or editor config changed after approval, re-run validate and approve")
        rep_file = self.run_dir / "script" / "validation_report.json"
        if rep_file.exists():
            rep_data = json.loads(rep_file.read_text(encoding="utf-8"))
            rep_fp = extract_script_validation_fingerprint(rep_data.get("validator_fingerprint"))
            if rep_fp and rep_fp != curr_fp:
                raise ValueError("validator or editor config changed since validation, re-run validate and approve")

    def _validate_manifest_shots(self, manifest_shots: list[dict[str, Any]], planned_scenes: list[Any]) -> None:
        validate_manifest_shots(manifest_shots, planned_scenes, self.selector, self.run_dir)

    def _resolve_picks_file(self, picks_file: Path | str) -> Path:
        p_path = Path(picks_file)
        if p_path.exists():
            return p_path
        for candidate in [self.run_dir / picks_file, self.run_dir / "media" / picks_file, self.run_dir / "media" / "review" / picks_file]:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Picks file not found: {picks_file}")

    def apply_picks(self, picks_file: Path | str) -> list[str]:
        """Applies visual review choices from picks.json and normalizes assets."""
        logger.info(f"Applying visual review picks from: {picks_file}")
        self.warnings = []
        script_data, timeline_data = self._load_inputs()
        self._verify_provenance_gate(script_data)

        # Snapshot pre-picks manifest (if any) to measure shot changes
        prev_shots_list: list[dict[str, Any]] = []
        existing_manifest_path = self.run_dir / "media" / "media_manifest.json"
        if not existing_manifest_path.exists():
            existing_manifest_path = self.run_dir / "media_manifest.json"
        if existing_manifest_path.exists():
            try:
                prev_shots_list = json.loads(existing_manifest_path.read_text(encoding="utf-8")).get("shots", [])
            except Exception:
                pass

        disclose_voice = self._should_disclose_voice()
        p_path = self._resolve_picks_file(picks_file)
        raw_picks = json.loads(p_path.read_text(encoding="utf-8"))
        picks_dict: dict[str, dict[str, Any]] = raw_picks.get("picks", raw_picks)

        candidates_by_id = self._load_candidates_index()
        media_dir = self.run_dir / "media"
        shots_dir = media_dir / "shots"
        shots_dir.mkdir(parents=True, exist_ok=True)

        settings = self.media_config.get("settings", {})
        target_shot_sec = float(settings.get("target_shot_sec", settings.get("target_shot_duration", 7.0)))
        target_res = tuple(settings.get("resolution", [1920, 1080]))
        fps = int(settings.get("fps", 30))
        orientation = settings.get("orientation", "landscape")

        scenes = timeline_data.get("scenes", [])
        script_scenes = {s["id"]: s for s in script_data.get("scenes", [])}
        planned_scenes = plan_shots_for_scenes(scenes=scenes, target_duration=target_shot_sec, min_duration=float(settings.get("min_shot_duration", 4.0)), max_duration=float(settings.get("max_shot_duration", 10.0)))

        manifest_shots, action_counts, applied, refused, failed, cards, dl_bytes, round2_research = self._process_all_shots(
            planned_scenes, script_scenes, picks_dict, candidates_by_id, shots_dir, target_res, fps
        )

        if round2_research:
            review_dir = media_dir / "review"
            review_dir.mkdir(parents=True, exist_ok=True)
            r2_path = review_dir / "candidates_round2.json"
            r2_path.write_text(json.dumps({"date": self.run_dir.name, "research_shots": round2_research}, indent=2), encoding="utf-8")
            logger.info(f"Round 2 research written to {r2_path}")

        self._validate_manifest_shots(manifest_shots, planned_scenes)

        manifest_payload = {
            "date": self.run_dir.name, "orientation": orientation, "resolution": list(target_res), "fps": fps,
            "illustrative_label": bool(settings.get("illustrative_label", True)), "disclose_synthetic_voice": disclose_voice,
            "script_origin": script_data.get("origin", "fixture"), "shots": manifest_shots, "warnings": self.warnings,
        }

        picks_log_data = {
            "date": self.run_dir.name, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "picks_file": str(picks_file),
            "action_counts": action_counts, "total_shots": len(manifest_shots),
            "previous_total_shots": len(prev_shots_list) if prev_shots_list else None,
            "applied_picks": applied, "refused_picks": refused, "failed_downloads": failed, "cards_created": cards,
            "download_size_mb": round(dl_bytes / (1024 * 1024), 2), "warnings": self.warnings, "picks": picks_dict,
        }

        outputs = write_conform_deliverables(
            self.run_dir, manifest_payload, planned_scenes, script_scenes, self.schema_contract_path,
            disclose_voice, target_shot_sec, picks_log_data
        )
        logger.info(f"Successfully applied picks! Total shots: {len(manifest_shots)}, Applied picks: {len(applied)}")
        return outputs

    def _should_disclose_voice(self) -> bool:
        mf_path = self.run_dir / "manifest.json"
        if mf_path.exists():
            try:
                data = json.loads(mf_path.read_text(encoding="utf-8"))
                return bool(data.get("stages", {}).get("voice", {}).get("metrics", {}).get("disclose_synthetic_voice", True))
            except Exception:
                pass
        return True

    def _load_candidates_index(self) -> dict[str, dict[str, Any]]:
        cand_path = self.run_dir / "media" / "review" / "candidates.json"
        if cand_path.exists():
            try:
                data = json.loads(cand_path.read_text(encoding="utf-8"))
                return {c["id"]: c for sh in data.get("shots", []) for c in sh.get("candidates", [])}
            except Exception:
                pass
        return {}

    def _conform_single_shot(
        self,
        action: str,
        shot: Any,
        sc_id: str,
        sc_script: dict[str, Any],
        pick: dict[str, Any],
        candidates_by_id: dict[str, Any],
        scene_shots_dir: Path,
        target_res: tuple[int, int],
        fps: int,
        is_sensitive: bool,
        is_default_card: bool,
        shot_key: str,
    ) -> tuple[dict[str, Any], Any, Any, Any, int, dict[str, Any] | None]:
        if action == "pick":
            cand_id = pick.get("candidate_id")
            cand_info = candidates_by_id.get(cand_id) or pick.get("candidate")
            if not cand_info:
                raise ValueError(f"Candidate metadata not found for pick {shot_key} (cand_id: {cand_id})")
            m_ent, app_ent, fail_ent, card_ent, dl_b = conform_pick_shot(
                shot, sc_id, sc_script, pick, cand_info, scene_shots_dir, target_res, fps, is_sensitive,
                self.cache_mgr, self.selector, self.offline, self.warnings
            )
            return m_ent, app_ent, fail_ent, card_ent, dl_b, None
        if action in ("own_file", "upload"):
            m_ent = conform_own_file_shot(shot, sc_id, pick, scene_shots_dir, target_res, fps, is_sensitive, self.run_dir)
            return m_ent, None, None, None, 0, None
        if action in ("link", "url"):
            m_ent, fail_ent, card_ent, dl_b = conform_link_shot(
                shot, sc_id, sc_script, pick, scene_shots_dir, target_res, fps, is_sensitive,
                self.cache_mgr, self.selector, self.offline, self.warnings
            )
            return m_ent, None, fail_ent, card_ent, dl_b, None
        if action == "research":
            new_query = pick.get("query", sc_script.get("headline", sc_id))
            r2_cands = []
            for c, q, s_name in self.selector.iter_candidates_for_shot(
                scene={"id": sc_id, "visual_keywords": [new_query]}, shot=shot, stills_in_scene=0, max_stills=10,
            ):
                r2_cands.append(c)
                if len(r2_cands) >= 6:
                    break
            r2_entry = {
                "shot_id": shot_key, "query": new_query, "candidates_count": len(r2_cands),
                "candidates": [{"id": rc.id, "source": rc.source, "title": rc.title, "page_url": rc.page_url, "score": getattr(rc, "score", 0.0)} for rc in r2_cands],
            }
            m_ent, card_ent = conform_card_shot(shot, sc_id, sc_script, {"action": "card", "card_text": new_query}, scene_shots_dir, target_res, is_sensitive, is_default_card=False)
            return m_ent, None, None, card_ent, 0, r2_entry

        m_ent, card_ent = conform_card_shot(shot, sc_id, sc_script, pick, scene_shots_dir, target_res, is_sensitive, is_default_card)
        return m_ent, None, None, card_ent, 0, None

    def _process_all_shots(
        self,
        planned_scenes: list[Any],
        script_scenes: dict[str, Any],
        picks_dict: dict[str, Any],
        candidates_by_id: dict[str, Any],
        shots_dir: Path,
        target_res: tuple[int, int],
        fps: int,
    ) -> tuple[list[dict[str, Any]], dict[str, int], list[Any], list[Any], list[Any], list[Any], int, list[dict[str, Any]]]:
        manifest_shots: list[dict[str, Any]] = []
        round2_research: list[dict[str, Any]] = []
        action_counts = {"pick": 0, "card": 0, "own_file": 0, "upload": 0, "link": 0, "research": 0}
        applied, refused, failed, cards = [], [], [], []
        total_dl_bytes = 0

        for ps in planned_scenes:
            sc_id = ps.scene_id
            sc_script = script_scenes.get(sc_id, {"id": sc_id, "headline": sc_id})
            is_sensitive = self.selector.is_scene_sensitive(sc_script)
            scene_shots_dir = shots_dir / sc_id
            scene_shots_dir.mkdir(parents=True, exist_ok=True)

            for shot in ps.shots:
                shot_key = f"{sc_id}_{shot.shot_index:02d}"
                pick = picks_dict.get(shot_key) or picks_dict.get(f"{sc_id}_{shot.shot_index}")
                is_default_card = not pick
                if is_default_card:
                    pick = {"action": "card", "card_text": sc_script.get("headline", sc_id)}

                action = pick.get("action") or pick.get("type", "card")
                action_counts[action] = action_counts.get(action, 0) + 1

                m_ent, app_ent, fail_ent, card_ent, dl_b, r2_ent = self._conform_single_shot(
                    action, shot, sc_id, sc_script, pick, candidates_by_id, scene_shots_dir, target_res, fps, is_sensitive, is_default_card, shot_key
                )
                manifest_shots.append(m_ent)
                if app_ent: applied.append(app_ent)
                if fail_ent: failed.append(fail_ent)
                if card_ent: cards.append(card_ent)
                if r2_ent: round2_research.append(r2_ent)
                total_dl_bytes += dl_b

        return manifest_shots, action_counts, applied, refused, failed, cards, total_dl_bytes, round2_research

    def run_conform(self, picks_file: Path | str | None = None) -> list[str]:
        if picks_file:
            return self.apply_picks(picks_file)
        for cand in [self.run_dir / "media" / "review" / "picks_ui.json", self.run_dir / "media" / "picks.json", self.run_dir / "media" / "review" / "auto_picks.json"]:
            if cand.exists():
                return self.apply_picks(cand)
        raise FileNotFoundError(f"No picks file found in {self.run_dir}/media")

    def run(self, manifest: dict[str, Any]) -> list[str]:
        return self.run_conform()
