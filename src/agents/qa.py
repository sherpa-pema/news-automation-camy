"""QA Agent: automated pre-publish inspection of final.mp4 and pipeline artifacts.

Coordinates the deterministic QA check battery, generates visual contact sheets,
extracts candidate thumbnails, builds the interactive HTML storyboard, and writes
qa_report.json. Delegated check implementations reside in src.utils.qa_checks.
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
from src.utils.logging import setup_logger
from src.utils.manifest import load_manifest, save_manifest
from src.utils.publish_pack import generate_contact_sheet, generate_thumbnail_candidates
from src.utils.qa_checks import (
    check_faststart,
    probe_file,
    run_all_qa_checks,
)
from src.utils.storyboard import generate_storyboard

logger = logging.getLogger("qa")

# Re-exports for backwards compatibility with tests and callers
__all__ = [
    "QAAgent",
    "check_faststart",
    "probe_file",
]


class QAAgent(BaseAgent):
    """QA Agent validates final video quality, synchronization, loudness, attribution, and generates contact sheet."""

    def __init__(self, run_dir: Path, config: dict[str, Any] | None = None) -> None:
        super().__init__(run_dir, config)
        self.logger = setup_logger("qa_agent", self.run_dir / "run.log")
        self.style_config = self._load_style_config()
        self.channel_config = self._load_channel_config()

    def _load_style_config(self) -> dict[str, Any]:
        p = Path("config/style.yaml")
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    def _load_channel_config(self) -> dict[str, Any]:
        p = Path("config/channel.yaml")
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    @property
    def name(self) -> str:
        return "qa"

    @property
    def schema_contract_path(self) -> str | None:
        return "contracts/qa_report.schema.json"

    def _generate_contact_sheet(
        self,
        final_mp4: Path,
        timeline_scenes: list[dict[str, Any]],
        output_path: Path,
    ) -> None:
        """Extracts representative frames from each scene and stitches into qa/contact_sheet.jpg."""
        generate_contact_sheet(final_mp4, timeline_scenes, output_path, run_dir=self.run_dir)

    def _generate_thumbnail_candidates(
        self,
        final_mp4: Path,
        timeline_scenes: list[dict[str, Any]],
        qa_dir: Path,
    ) -> list[str]:
        """Saves 3 high-res candidate frames (thumb_01.jpg - thumb_03.jpg) from title card and top stories."""
        return generate_thumbnail_candidates(final_mp4, timeline_scenes, qa_dir)

    def _resolve_media_inputs(self) -> tuple[Path, Path]:
        """Resolves required final.mp4 and narration.wav input paths or raises FileNotFoundError."""
        final_mp4 = self.run_dir / "render" / "final.mp4"
        if not final_mp4.exists():
            final_mp4 = self.run_dir / "final.mp4"
        if not final_mp4.exists():
            raise FileNotFoundError(f"Missing required video file: {final_mp4}")

        narration_wav = self.run_dir / "audio" / "narration.wav"
        if not narration_wav.exists():
            raise FileNotFoundError(f"Missing required reference audio: {narration_wav}")

        return final_mp4, narration_wav

    def _load_timeline_scenes(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Loads timeline.json and returns timeline data dict and scenes list."""
        timeline_file = self.run_dir / "timeline" / "timeline.json"
        if not timeline_file.exists():
            timeline_file = self.run_dir / "timeline.json"
        tl_data: dict[str, Any] = {}
        if timeline_file.exists():
            try:
                with open(timeline_file, "r", encoding="utf-8") as tf:
                    tl_data = json.load(tf)
            except Exception:
                pass
        return tl_data, tl_data.get("scenes", [])

    def _write_qa_reports(self, qa_report: dict[str, Any], qa_dir: Path) -> None:
        """Persists qa_report.json both in the qa/ directory and at run_dir root."""
        report_path = qa_dir / "qa_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(qa_report, f, indent=2)

        root_report = self.run_dir / "qa_report.json"
        with open(root_report, "w", encoding="utf-8") as f:
            json.dump(qa_report, f, indent=2)

    def _build_storyboard(
        self,
        final_mp4: Path,
        qa_dir: Path,
        timeline_data: dict[str, Any],
        qa_report: dict[str, Any],
    ) -> None:
        """Generates self-contained HTML storyboard package."""
        def _safe_load_json(p: Path, default: Any) -> Any:
            if p.exists():
                try:
                    return json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    return default
            return default

        render_plan_file = self.run_dir / "motion" / "render_plan.json"
        if not render_plan_file.exists():
            render_plan_file = self.run_dir / "render_plan.json"
        script_file = self.run_dir / "script" / "script.json"
        captions_file = self.run_dir / "timeline" / "captions.json"
        if not captions_file.exists():
            captions_file = self.run_dir / "captions.json"
        media_file = self.run_dir / "media" / "media_manifest.json"

        generate_storyboard(
            final_mp4=final_mp4,
            qa_dir=qa_dir,
            script_data=_safe_load_json(script_file, {}),
            timeline_data=timeline_data,
            media_data=_safe_load_json(media_file, {}),
            render_plan=_safe_load_json(render_plan_file, {}),
            captions_data=_safe_load_json(captions_file, []),
            qa_report=qa_report,
        )

    def _record_manifest_metrics(
        self,
        manifest: dict[str, Any] | None,
        overall_passed: bool,
        checks: list[dict[str, Any]],
        warnings: list[str],
        redo_stage: str | None,
    ) -> None:
        """Records QA execution summary metrics into manifest dictionary."""
        if not manifest:
            return
        stage_meta = manifest.setdefault("stages", {}).setdefault("qa", {})
        stage_meta.setdefault("metrics", {})
        stage_meta["metrics"]["passed"] = overall_passed
        stage_meta["metrics"]["checks_count"] = len(checks)
        stage_meta["metrics"]["warnings_count"] = len(warnings)
        stage_meta["metrics"]["redo_stage"] = redo_stage

    def run(self, manifest: dict[str, Any] | None = None, skip_publish_pack: bool = False) -> list[str]:
        """Runs the deterministic QA check battery on final video and outputs qa_report.json."""
        self.logger.info(f"Starting QA Agent run in: {self.run_dir}")
        if manifest is None:
            manifest_file = self.run_dir / "manifest.json"
            manifest = load_manifest(manifest_file) if manifest_file.exists() else {}

        qa_dir = self.run_dir / "qa"
        qa_dir.mkdir(parents=True, exist_ok=True)

        final_mp4, narration_wav = self._resolve_media_inputs()
        tl_data, tl_scenes = self._load_timeline_scenes()

        # Run modular check battery
        qa_report, redo_stage, metrics, checks = run_all_qa_checks(
            run_dir=self.run_dir,
            final_mp4=final_mp4,
            narration_wav=narration_wav,
            manifest=manifest,
            style_config=self.style_config,
            channel_config=self.channel_config,
            qa_config=self.config,
        )

        # Contact sheet & thumbnail candidate generation (optional when handled by PublishPackAgent)
        thumb_candidates: list[str] = []
        if not skip_publish_pack:
            contact_sheet_path = qa_dir / "contact_sheet.jpg"
            self._generate_contact_sheet(final_mp4, tl_scenes, contact_sheet_path)
            thumb_candidates = self._generate_thumbnail_candidates(final_mp4, tl_scenes, qa_dir)

        # Persist report artifacts
        self._write_qa_reports(qa_report, qa_dir)

        # Storyboard generation
        self._build_storyboard(final_mp4, qa_dir, tl_data, qa_report)

        outputs = [
            "qa/qa_report.json",
            "qa/storyboard.html",
            "qa_report.json",
        ]
        if not skip_publish_pack:
            outputs.append("qa/contact_sheet.jpg")
            outputs.extend(thumb_candidates)

        # Update manifest metrics
        overall_passed = bool(qa_report.get("passed", False))
        warnings = qa_report.get("warnings", [])
        self._record_manifest_metrics(manifest, overall_passed, checks, warnings, redo_stage)

        self.logger.info(
            f"QA Agent completed: passed={overall_passed}, checks={len(checks)}, "
            f"warnings={len(warnings)}, redo_stage={redo_stage}"
        )

        if not overall_passed:
            failed_checks = [c["name"] for c in checks if not c["passed"]]
            raise ValueError(
                f"QA inspection failed on checks: {failed_checks}. Recommended redo stage: {redo_stage}"
            )

        return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Nepal News Bot QA Agent.")
    parser.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"), help="Run date in YYYY-MM-DD")
    parser.add_argument("--runs-dir", default="data/runs", help="Base runs directory")
    args = parser.parse_args()

    run_dir = Path(args.runs_dir) / args.date
    if not run_dir.exists():
        print(f"Error: Run directory not found: {run_dir}", file=sys.stderr)
        sys.exit(1)

    agent = QAAgent(run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = load_manifest(manifest_path) if manifest_path.exists() else {}

    outputs = agent.run(manifest)
    if manifest:
        save_manifest(manifest, manifest_path)
    print(f"QA Agent completed successfully. Passed. Outputs: {outputs}")


if __name__ == "__main__":
    main()
