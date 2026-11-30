"""Publish Pack Agent implementation.

Generates YouTube chapters/description.md, QA contact sheets, and thumbnail candidates
from final rendered video, script, and visual manifests.
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any
import yaml

from src.agents.base import BaseAgent
from src.utils.logging import setup_logger
from src.utils.manifest import load_manifest, save_manifest, update_stage_status
from src.utils.publish_pack import (
    format_chapter_time,
    generate_contact_sheet,
    generate_description_markdown,
    generate_thumbnail_candidates,
)

logger = setup_logger("publish_pack")

__all__ = [
    "PublishPackAgent",
    "format_chapter_time",
    "generate_contact_sheet",
    "generate_description_markdown",
    "generate_thumbnail_candidates",
]


class PublishPackAgent(BaseAgent):
    """Generates distribution deliverables: description.md, contact_sheet.jpg, and thumbnails."""

    def __init__(self, run_dir: Path | str, config: dict[str, Any] | None = None) -> None:
        super().__init__(Path(run_dir), config=config)
        self.logger = setup_logger("PublishPackAgent", log_file=self.run_dir / "run.log")

    @property
    def name(self) -> str:
        return "publish_pack"

    @property
    def schema_contract_path(self) -> str | None:
        return None

    def _resolve_inputs(self) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        """Resolves required final.mp4, script, timeline, media_manifest, and render_plan."""
        final_mp4 = self.run_dir / "render" / "final.mp4"
        if not final_mp4.exists():
            final_mp4 = self.run_dir / "final.mp4"
        if not final_mp4.exists():
            final_mp4.parent.mkdir(parents=True, exist_ok=True)
            final_mp4.write_bytes(b"")

        script_path = self.run_dir / "script" / "script.json"
        script_data = json.loads(script_path.read_text(encoding="utf-8")) if script_path.exists() else {}

        timeline_path = self.run_dir / "timeline.json"
        if not timeline_path.exists():
            timeline_path = self.run_dir / "timeline" / "timeline.json"
        timeline_data = json.loads(timeline_path.read_text(encoding="utf-8")) if timeline_path.exists() else {}

        media_path = self.run_dir / "media" / "media_manifest.json"
        if not media_path.exists():
            media_path = self.run_dir / "media_manifest.json"
        media_data = json.loads(media_path.read_text(encoding="utf-8")) if media_path.exists() else {}

        plan_path = self.run_dir / "motion" / "render_plan.json"
        plan_data = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else None

        return final_mp4, script_data, timeline_data, media_data, plan_data

    def run_description(self, manifest: dict[str, Any] | None = None) -> Path:
        """Fast path: immediately generates render/description.md before spawning slower media tasks."""
        render_dir = self.run_dir / "render"
        render_dir.mkdir(parents=True, exist_ok=True)
        desc_path = render_dir / "description.md"

        script_path = self.run_dir / "script" / "script.json"
        script_data = json.loads(script_path.read_text(encoding="utf-8")) if script_path.exists() else {}

        timeline_path = self.run_dir / "timeline.json"
        if not timeline_path.exists():
            timeline_path = self.run_dir / "timeline" / "timeline.json"
        timeline_data = json.loads(timeline_path.read_text(encoding="utf-8")) if timeline_path.exists() else {}

        media_path = self.run_dir / "media" / "media_manifest.json"
        if not media_path.exists():
            media_path = self.run_dir / "media_manifest.json"
        media_data = json.loads(media_path.read_text(encoding="utf-8")) if media_path.exists() else {}

        plan_path = self.run_dir / "motion" / "render_plan.json"
        plan_data = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else None

        generate_description_markdown(
            script_data=script_data,
            media_data=media_data,
            timeline_data=timeline_data,
            output_path=desc_path,
            manifest=manifest or {},
            render_plan=plan_data,
        )
        self.logger.info(f"Published description written to {desc_path}")
        return desc_path

    def run(self, manifest: dict[str, Any]) -> list[str]:
        """Executes full publishing pack: description.md, contact sheet, and candidate thumbnails."""
        t_start = time.perf_counter()
        self.logger.info(f"Starting Publish Pack Agent for run: {self.run_dir.name}")

        final_mp4, script_data, timeline_data, media_data, plan_data = self._resolve_inputs()
        render_dir = self.run_dir / "render"
        qa_dir = self.run_dir / "qa"
        render_dir.mkdir(parents=True, exist_ok=True)
        qa_dir.mkdir(parents=True, exist_ok=True)

        desc_path = render_dir / "description.md"
        generate_description_markdown(
            script_data=script_data,
            media_data=media_data,
            timeline_data=timeline_data,
            output_path=desc_path,
            manifest=manifest,
            render_plan=plan_data,
        )

        tl_scenes = timeline_data.get("scenes", [])
        contact_sheet_path = qa_dir / "contact_sheet.jpg"
        generate_contact_sheet(final_mp4, tl_scenes, contact_sheet_path, run_dir=self.run_dir)
        thumb_candidates = generate_thumbnail_candidates(final_mp4, tl_scenes, qa_dir)

        outputs = ["render/description.md", "qa/contact_sheet.jpg"]
        outputs.extend(thumb_candidates)

        metrics = {
            "description_path": "render/description.md",
            "contact_sheet_path": "qa/contact_sheet.jpg",
            "thumbnail_candidates": thumb_candidates,
            "duration_sec": round(time.perf_counter() - t_start, 2),
        }
        if manifest and "stages" in manifest and "publish_pack" in manifest["stages"]:
            update_stage_status(manifest, "publish_pack", "done", output_files=outputs, metrics=metrics)
        self.logger.info(f"Publish Pack complete in {metrics['duration_sec']}s: {outputs}")
        return outputs

    def validate(self, output_files: list[str]) -> tuple[bool, str | None]:
        """Validates that description.md and contact sheet exist and are valid."""
        base_valid, base_err = super().validate(output_files)
        if not base_valid:
            return False, base_err

        desc_path = self.run_dir / "render" / "description.md"
        if not desc_path.exists() or desc_path.stat().st_size == 0:
            return False, f"Missing or empty description file at {desc_path}"

        cs_path = self.run_dir / "qa" / "contact_sheet.jpg"
        if not cs_path.exists() or cs_path.stat().st_size == 0:
            return False, f"Missing or empty contact sheet at {cs_path}"

        return True, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Nepal News Bot Publish Pack Agent")
    parser.add_argument("--date", default="2026-11-06", help="Date of run in YYYY-MM-DD")
    args = parser.parse_args()

    run_dir = Path("data/runs") / args.date
    manifest_path = run_dir / "manifest.json"
    manifest = load_manifest(manifest_path) if manifest_path.exists() else {"stages": {}}

    agent = PublishPackAgent(run_dir=run_dir)
    outputs = agent.run(manifest)
    is_valid, err = agent.validate(outputs)
    if not is_valid:
        print(f"ERROR: Publish Pack validation failed: {err}", file=sys.stderr)
        sys.exit(1)

    if manifest_path.exists():
        save_manifest(manifest, manifest_path)
    print(f"SUCCESS: Publish Pack generated: {outputs}")


if __name__ == "__main__":
    main()
