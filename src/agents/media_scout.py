"""Media Scout Agent for Nepal News Bot.

Responsible for visual discovery and planning:
- Plans visual shots across scenes (from timeline or estimated script durations)
- Searches multi-source stock libraries (Pixabay, Pexels, Unsplash, Wikimedia, Local)
- Scores visual relevance against story keywords and narration sentences
- Saves visual candidate thumbnails and assembles review pack (candidates.json, picker.html, wanted_clips.md)
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any
import yaml

from src.agents.base import BaseAgent
from src.utils.logging import setup_logger
from src.utils.media_cache import MediaCacheManager
from src.utils.media_review import (
    generate_wanted_clips_md,
    save_candidate_thumbnail,
)
from src.utils.media_selector import MediaSelector
from src.utils.office_events import emit_office_event
from src.utils.media_models import Candidate
from src.utils.shot_planner import (
    estimate_timeline_scenes_from_script,
    plan_shots_for_scenes,
)
from web_office.media_picker_ui import generate_picker_html

logger = setup_logger("media_scout")


class MediaScoutAgent(BaseAgent):
    """Media Scout Agent searches, ranks, and plans visual candidates for each shot."""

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
        self.save_thumbnail_fn = save_candidate_thumbnail

    def _load_media_config(self) -> dict[str, Any]:
        p = Path("config/media.yaml")
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    @property
    def name(self) -> str:
        return "media_scout"

    @property
    def schema_contract_path(self) -> str | None:
        return None

    def _load_inputs(self) -> tuple[dict[str, Any], dict[str, Any] | None]:
        script_path = self.run_dir / "script" / "script.json"
        if not script_path.exists():
            script_path = self.run_dir.parent.parent / "runs" / self.run_dir.name / "script" / "script.json"
        if not script_path.exists():
            raise FileNotFoundError(f"Missing required script.json at {script_path}")

        script_data = json.loads(script_path.read_text(encoding="utf-8"))
        timeline_path = self.run_dir / "timeline" / "timeline.json"
        if not timeline_path.exists():
            timeline_path = self.run_dir / "timeline.json"

        timeline_data = json.loads(timeline_path.read_text(encoding="utf-8")) if timeline_path.exists() else None
        return script_data, timeline_data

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

    def run_candidates(self, candidates_k: int = 6) -> dict[str, Any]:
        """Plans shots, gathers top visual candidates per shot, and writes candidates.json and picker.html."""
        logger.info(f"Starting Media Scout candidates mode (k={candidates_k}) for run: {self.run_dir.name}")
        script_data, timeline_data = self._load_inputs()
        self._verify_provenance_gate(script_data)

        if timeline_data is not None:
            scenes = timeline_data.get("scenes", [])
            is_provisional = False
        else:
            scenes = estimate_timeline_scenes_from_script(script_data.get("scenes", []))
            is_provisional = True

        script_scenes = {s["id"]: s for s in script_data.get("scenes", [])}
        media_dir = self.run_dir / "media"
        review_dir = media_dir / "review"
        thumbs_dir = review_dir / "thumbs"
        thumbs_dir.mkdir(parents=True, exist_ok=True)

        settings = self.media_config.get("settings", {})
        target_shot_sec = float(settings.get("target_shot_sec", settings.get("target_shot_duration", 7.0)))
        min_shot = float(settings.get("min_shot_duration", 4.0))
        max_shot = float(settings.get("max_shot_duration", 10.0))
        min_relevance = float(settings.get("min_relevance", 0.5))

        planned_scenes = plan_shots_for_scenes(scenes=scenes, target_duration=target_shot_sec, min_duration=min_shot, max_duration=max_shot)
        self._write_shot_plan(planned_scenes, media_dir / "shot_plan.json", target_shot_sec, is_provisional)

        shots_output = self._collect_candidates_for_shots(planned_scenes, script_scenes, scenes, thumbs_dir, candidates_k, min_relevance)
        candidates_data = {
            "date": self.run_dir.name,
            "min_relevance": min_relevance,
            "target_shot_sec": target_shot_sec,
            "total_shots": len(shots_output),
            "shots": shots_output,
        }

        (review_dir / "candidates.json").write_text(json.dumps(candidates_data, indent=2), encoding="utf-8")
        generate_picker_html(candidates_data, review_dir / "picker.html")
        generate_wanted_clips_md(candidates_data, review_dir / "wanted_clips.md")

        logger.info(f"Media Scout complete: {len(shots_output)} shots planned.")
        return candidates_data

    def _write_shot_plan(self, planned_scenes: list[Any], out_path: Path, target_sec: float, provisional: bool) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "date": self.run_dir.name,
            "scene_count": len(planned_scenes),
            "target_shot_sec": target_sec,
            "provisional": provisional,
            "scenes": [
                {
                    "scene_id": ps.scene_id, "start": ps.start, "end": ps.end, "duration": ps.duration,
                    "shots": [{"shot_index": sh.shot_index, "start": sh.start, "end": sh.end, "duration": sh.duration, "snapped_to_sentence": sh.snapped_to_sentence} for sh in ps.shots],
                }
                for ps in planned_scenes
            ],
        }
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _collect_candidates_for_shots(
        self,
        planned_scenes: list[Any],
        script_scenes: dict[str, Any],
        scenes: list[dict[str, Any]],
        thumbs_dir: Path,
        candidates_k: int,
        min_relevance: float,
    ) -> list[dict[str, Any]]:
        shots_output: list[dict[str, Any]] = []
        used_auto_picks: set[str] = set()
        total_shots = sum(len(ps.shots) for ps in planned_scenes)
        shot_num = 0

        for ps in planned_scenes:
            sc_id = ps.scene_id
            sc_script = script_scenes.get(sc_id, {"id": sc_id, "headline": sc_id, "visual_keywords": []})
            sc_tl = next((s for s in scenes if s.get("id") == sc_id), {})

            for shot in ps.shots:
                shot_num += 1
                shot_id = f"{sc_id}_{shot.shot_index:02d}"
                emit_office_event(self.run_dir, "substage_progress", stage="media", current=shot_num, total=total_shots, message=f"Searching visual candidates {shot_num}/{total_shots} ({shot_id})", extra={"shot_id": shot_id})

                sentences = [sent["text"] for sent in sc_tl.get("sentences", []) if sent.get("start", 0.0) < shot.end and sent.get("end", 0.0) > shot.start] or ([sc_tl["sentences"][0]["text"]] if sc_tl.get("sentences") else [])
                pool_cands: dict[str, Candidate] = {}
                for cand, _, _ in self.selector.iter_candidates_for_shot(scene=sc_script, shot=shot, stills_in_scene=0, max_stills=10):
                    prev = pool_cands.get(cand.id)
                    if prev is None or float(getattr(cand, "score", 0.0)) > float(getattr(prev, "score", 0.0)):
                        pool_cands[cand.id] = cand
                    if len(pool_cands) >= max(candidates_k * 5, 30):
                        break

                sorted_cands = sorted(pool_cands.values(), key=lambda c: (0 if c.source in ("local_library", "user-provided") else 1, 1 if c.id in used_auto_picks else 0, -float(getattr(c, "score", 0.0))))[:candidates_k]
                cand_entries = [self._format_candidate_entry(c, thumbs_dir) for c in sorted_cands]
                best_score = max((c["score"] for c in cand_entries), default=0.0)

                auto_pick_id, auto_pick_type = None, "card"
                for c in cand_entries:
                    if c["score"] >= min_relevance and c["id"] not in used_auto_picks:
                        auto_pick_id = c["id"]
                        auto_pick_type = "clip"
                        used_auto_picks.add(c["id"])
                        break

                shots_output.append({
                    "shot_id": shot_id, "scene_id": sc_id, "shot_index": shot.shot_index,
                    "scene_headline": sc_script.get("headline", sc_id), "start": round(shot.start, 3), "end": round(shot.end, 3),
                    "duration": round(shot.duration, 3), "narration_sentences": sentences, "visual_keywords": sc_script.get("visual_keywords", []),
                    "auto_pick_id": auto_pick_id, "auto_pick_type": auto_pick_type, "best_score": round(best_score, 2), "candidates": cand_entries,
                })
        return shots_output

    def _format_candidate_entry(self, c: Candidate, thumbs_dir: Path) -> dict[str, Any]:
        save_fn = getattr(self, "save_thumbnail_fn", save_candidate_thumbnail)
        rel_thumb = save_fn(c, thumbs_dir, cache_mgr=self.cache_mgr, offline=self.offline)
        return {
            "id": c.id, "source": c.source, "title": c.title, "page_url": c.page_url, "download_url": c.download_url,
            "kind": c.kind, "license": c.license_id, "license_url": c.license_url, "author": c.author,
            "attribution_text": c.attribution_text or f"{c.kind.title()} by {c.author} via {c.source}",
            "attribution_required": c.attribution_required, "width": c.width, "height": c.height, "duration": c.duration,
            "score": round(float(getattr(c, "score", 0.0)), 2), "matched_tokens": getattr(c, "matched_tokens", []), "thumb": rel_thumb,
        }

    def run(self, manifest: dict[str, Any]) -> list[str]:
        candidates_data = self.run_candidates()
        return ["media/shot_plan.json", "media/review/candidates.json", "media/review/picker.html", "media/review/wanted_clips.md"]
