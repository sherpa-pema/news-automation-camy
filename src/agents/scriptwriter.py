"""Scriptwriter Agent for Nepal News Bot.

Responsible for Steps 2 & 3 of editorial pipeline:
- Validates draft_script.json against schema, length, and content constraints
- Stales old drafts and formats failure preview markdown on validation error
- Enriches scene duration estimates and produces script.json + script_preview.md
- Cryptographically approves scripts with approval.json via approval_gate.py
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil
from typing import Any
import yaml

from src.agents.base import BaseAgent
from src.utils.approval_gate import (
    compute_validator_fingerprint,
    extract_script_validation_fingerprint,
)
from src.utils.daily_ops import write_status_md
from src.utils.editor_budget import (
    calculate_words_per_second_details,
    compute_word_budget,
    estimate_scene_duration_sec,
)
from src.utils.editor_validator import (
    load_editor_config,
    validate_script_draft,
    write_script_preview_markdown,
)
from src.utils.logging import setup_logger
from src.utils.manifest import (
    reconcile_manifest_status,
    save_manifest,
    update_stage_status,
)
from src.utils.office_events import emit_office_event

logger = setup_logger("scriptwriter")


class ScriptwriterAgent(BaseAgent):
    """Scriptwriter Agent validates draft scripts and issues cryptographic approvals."""

    def __init__(
        self,
        run_dir: Path | str,
        config: dict[str, Any] | None = None,
        editor_mode: str = "ide_agent",
    ) -> None:
        super().__init__(run_dir, config)
        self.script_dir = self.run_dir / "script"
        self.script_dir.mkdir(parents=True, exist_ok=True)
        self.editor_cfg, self.whitelist = load_editor_config()
        self.editor_mode = editor_mode

    @property
    def name(self) -> str:
        return "scriptwriter"

    @property
    def schema_contract_path(self) -> str | None:
        return "contracts/script.schema.json"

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

    def _resolve_budget_for_validation(self) -> dict[str, Any]:
        """Resolves frozen word budget or recomputes baseline speech-rate budget."""
        budget_path = self.script_dir / "budget.json"
        if budget_path.exists():
            frozen = json.loads(budget_path.read_text(encoding="utf-8"))
            budget = compute_word_budget(float(frozen["words_per_second"]), sps=float(frozen.get("syllables_per_second", 3.3)))
            for k, v in frozen.items():
                if k not in ("words_per_second", "syllables_per_second"):
                    budget[k] = v
            return budget

        details = calculate_words_per_second_details(self.run_dir.parent)
        return compute_word_budget(
            float(details["words_per_second"]),
            sps=float(details.get("syllables_per_second", 3.3)),
            comma_pause_sec=float(details.get("comma_pause_sec", 0.25)),
            period_pause_sec=float(details.get("period_pause_sec", 0.55)),
        )

    def _handle_failed_validation(
        self,
        errors: list[str],
        warnings: list[str],
        report_path: Path,
        draft_path: Path,
        manifest: dict[str, Any],
    ) -> list[str]:
        """Archives stale script files and updates manifest to needs_revision."""
        logger.warning(f"Validation FAILED with {len(errors)} errors and {len(warnings)} warnings.")
        stale_dir = self.script_dir / "_stale"
        stale_dir.mkdir(parents=True, exist_ok=True)

        for fname in ("script.json", "script_preview.md"):
            p = self.script_dir / fname
            if p.exists():
                shutil.move(str(p), str(stale_dir / fname))

        failed_lines = ["# VALIDATION FAILED", "", f"Validation failed with {len(errors)} error(s):"]
        failed_lines.extend(f"- [FAIL] {err}" for err in errors)
        if warnings:
            failed_lines.extend(["", "## Warnings:"])
            failed_lines.extend(f"- [WARN] {w}" for w in warnings)
        (self.script_dir / "script_preview.md").write_text("\n".join(failed_lines), encoding="utf-8")

        mf_path = self.run_dir / "manifest.json"
        if mf_path.exists():
            update_stage_status(manifest, "editor", "needs_revision", output_files=["script/validation_report.json", "script/script_preview.md"], error_message=f"Validation failed: {len(errors)} errors found.")
            reconcile_manifest_status(manifest, run_dir=self.run_dir, active_process=False)
            save_manifest(manifest, mf_path)
            write_status_md(self.run_dir, manifest)

        print(f"\n[VALIDATION FAILED] {len(errors)} error(s) must be resolved:\n" + "\n".join(f"  [FAIL] {e}" for e in errors))
        print(f"\nNext action: Fix errors in {draft_path} and re-run:\n  python -m src.agents.editor validate --date {self.run_dir.name}\n")
        return [str(report_path), str(self.script_dir / "script_preview.md")]

    def _handle_successful_validation(
        self,
        draft_path: Path,
        budget: dict[str, Any],
        report: dict[str, Any],
        warnings: list[str],
        manifest: dict[str, Any],
        auto_approve: bool | None,
    ) -> list[str]:
        """Writes validated script.json, script_preview.md, and advances stage to awaiting_approval or done."""
        draft_data = json.loads(draft_path.read_text(encoding="utf-8"))
        for sc in draft_data.get("scenes", []):
            sc["est_duration_sec"] = estimate_scene_duration_sec(sc.get("narration", ""), budget)
        total_duration = round(sum(float(sc.get("est_duration_sec", 0.0)) for sc in draft_data.get("scenes", [])), 1)

        rk = draft_data.get("run_kind") or manifest.get("run_kind") or self._get_default_run_kind()
        final_script = {
            "language": draft_data.get("language", "English"),
            "origin": "editor",
            "run_kind": rk,
            "editor_mode": self.editor_mode,
            "draft_sha256": hashlib.sha256(draft_path.read_bytes()).hexdigest(),
            "validator_fingerprint": report.get("validator_fingerprint"),
            "validated_at": datetime.now(timezone.utc).isoformat(),
            "date": self.run_dir.name,
            "total_estimated_duration_sec": total_duration,
            "warnings": warnings,
            "scenes": draft_data.get("scenes", []),
        }

        script_path = self.script_dir / "script.json"
        script_path.write_text(json.dumps(final_script, indent=2), encoding="utf-8")
        preview_path = self.script_dir / "script_preview.md"
        write_script_preview_markdown(final_script, report, preview_path)

        preview_text = preview_path.read_text(encoding="utf-8")
        if "- **Run Kind**:" not in preview_text:
            orig_line = f"- **Origin**: `{final_script.get('origin', 'editor')}` (Mode: `{final_script.get('editor_mode', 'ide_agent')}`)"
            preview_path.write_text(preview_text.replace(orig_line, f"{orig_line}\n- **Run Kind**: `{final_script.get('run_kind', 'test')}`"), encoding="utf-8")

        self._record_validation_success_manifest(manifest, final_script, report, total_duration, warnings)
        logger.info(f"Validation PASSED. Wrote {script_path} and {preview_path}.")

        should_auto = auto_approve is True or (auto_approve is None and rk == "test" and bool(self.editor_cfg.get("auto_approve_test_runs", False)))
        if should_auto:
            logger.info("Auto-approving validated draft (auto_approve enabled).")
            self.approve(manifest)
            return [str(script_path), str(preview_path), str(self.script_dir / "validation_report.json"), str(self.script_dir / "approval.json")]

        print(f"\n[VALIDATION PASSED] Status: awaiting_approval.\nNext action: Review {preview_path} and run:\n  python -m src.agents.editor approve --date {self.run_dir.name}\n")
        return [str(script_path), str(preview_path), str(self.script_dir / "validation_report.json")]

    def _record_validation_success_manifest(self, manifest: dict[str, Any], final_script: dict[str, Any], report: dict[str, Any], duration: float, warnings: list[str]) -> None:
        mf_path = self.run_dir / "manifest.json"
        if not mf_path.exists():
            return
        manifest["run_kind"] = final_script.get("run_kind", "test")
        outs = ["script/script.json", "script/script_preview.md", "script/validation_report.json"]
        metrics = {"total_words": report["metrics"]["total_words"], "estimated_duration_sec": duration, "warnings_count": len(warnings), "draft_sha256": final_script["draft_sha256"]}
        update_stage_status(manifest, "editor", "awaiting_approval", output_files=outs, error_message=None, metrics=metrics)
        reconcile_manifest_status(manifest, run_dir=self.run_dir, active_process=False)
        save_manifest(manifest, mf_path)
        write_status_md(self.run_dir, manifest)
        emit_office_event(self.run_dir, "packet_handoff", stage="editor", from_station="editor", to_station="boss", artifact="script/script_preview.md", label="script_preview.md (Sign-Off)")
        emit_office_event(self.run_dir, "boss_alert", stage="editor", status="awaiting_approval", message="Script validated — awaiting Boss approval.")

    def validate_draft(self, manifest: dict[str, Any], auto_approve: bool | None = None) -> list[str]:
        if manifest.get("status") == "abandoned":
            raise RuntimeError(f"Run '{self.run_dir.name}' is abandoned. No stage may run on it.")

        logger.info(f"Validating draft script for run {self.run_dir.name}...")
        draft_path = self.script_dir / "draft_script.json"
        shortlist_path = self.script_dir / "shortlist.json"
        report_path = self.script_dir / "validation_report.json"

        budget = self._resolve_budget_for_validation()
        is_valid, errors, warnings, report = validate_script_draft(draft_path=draft_path, shortlist_path=shortlist_path, budget=budget)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        if not is_valid:
            return self._handle_failed_validation(errors, warnings, report_path, draft_path, manifest)
        return self._handle_successful_validation(draft_path, budget, report, warnings, manifest, auto_approve)

    def _verify_approval_invariants(self, manifest: dict[str, Any], script_path: Path, report_path: Path) -> tuple[str, str]:
        if not script_path.exists():
            raise FileNotFoundError(f"Missing validated script.json at {script_path}. Run validate first.")
        if not report_path.exists():
            raise FileNotFoundError(f"Missing validation_report.json at {report_path}. Run validate first.")
        report_data = json.loads(report_path.read_text(encoding="utf-8"))
        if not report_data.get("is_valid", False) or report_data.get("errors"):
            raise ValueError(f"Cannot approve script: latest validation failed with {len(report_data.get('errors', []))} error(s).")
        if manifest.get("stages", {}).get("editor", {}).get("status") == "needs_revision":
            raise ValueError("Cannot approve script: stage is in 'needs_revision' state.")

        rec_fp = extract_script_validation_fingerprint(report_data.get("validator_fingerprint"))
        cur_fp = extract_script_validation_fingerprint(compute_validator_fingerprint())
        if rec_fp != cur_fp:
            raise ValueError(f"Validator fingerprint mismatch!\nRecorded: {rec_fp}\nCurrent:  {cur_fp}\nRe-run validate before approving.")

        draft_path = self.script_dir / "draft_script.json"
        if draft_path.exists():
            cur_d_sha = hashlib.sha256(draft_path.read_bytes()).hexdigest()
            rec_d_sha = json.loads(script_path.read_text(encoding="utf-8")).get("draft_sha256")
            if rec_d_sha and rec_d_sha != cur_d_sha:
                raise ValueError("draft_script.json was modified after script.json was generated. Re-run validate before approving.")
        return hashlib.sha256(script_path.read_bytes()).hexdigest(), cur_fp

    def approve(self, manifest: dict[str, Any]) -> list[str]:
        if manifest.get("status") == "abandoned":
            raise RuntimeError(f"Run '{self.run_dir.name}' is abandoned. No stage may run on it.")

        logger.info(f"Approving script for run {self.run_dir.name}...")
        script_path = self.script_dir / "script.json"
        report_path = self.script_dir / "validation_report.json"
        script_sha256, current_fp = self._verify_approval_invariants(manifest, script_path, report_path)

        app_data = {"approved_at": datetime.now(timezone.utc).isoformat(), "script_sha256": script_sha256, "approved_by": "user", "validator_fingerprint": current_fp}
        app_path = self.script_dir / "approval.json"
        app_path.write_text(json.dumps(app_data, indent=2), encoding="utf-8")

        mf_path = self.run_dir / "manifest.json"
        if mf_path.exists():
            update_stage_status(manifest, "editor", "done", output_files=["script/script.json", "script/approval.json"], metrics={"approved_script_sha256": script_sha256})
            reconcile_manifest_status(manifest, run_dir=self.run_dir, active_process=False)
            save_manifest(manifest, mf_path)
            write_status_md(self.run_dir, manifest)

        logger.info(f"Script approved successfully. Hash: {script_sha256}")
        emit_office_event(self.run_dir, "packet_handoff", stage="editor", from_station="boss", to_station="editor", artifact="script/approval.json", label="approval.json (SIGNED)")
        emit_office_event(self.run_dir, "stage_status", stage="editor", status="done", message="Boss approved script.")
        print(f"\n[OK] Script approved. Stage 'editor' marked as done.")
        return [str(script_path), str(app_path)]

    def run(self, manifest: dict[str, Any]) -> list[str]:
        draft_path = self.script_dir / "draft_script.json"
        if draft_path.exists():
            return self.validate_draft(manifest)
        script_path = self.script_dir / "script.json"
        if script_path.exists():
            return self.approve(manifest)
        return []
