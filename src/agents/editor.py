"""Editor Agent facade for Nepal News Bot.

Coordinates the editorial pipeline by delegating to:
- CuratorAgent (Step 1: clustering, category filtering, speech budget, editor briefing)
- ScriptwriterAgent (Steps 2 & 3: validation, preview formatting, cryptographic approval)
Maintains 100% backwards compatibility with existing orchestrator stages, tests, and CLI.
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

import argparse
from datetime import date
import json
import logging
from pathlib import Path
import sys
from typing import Any

from src.agents.base import BaseAgent
from src.agents.curator import CuratorAgent
from src.agents.scriptwriter import ScriptwriterAgent
from src.utils.logging import setup_logger
from src.utils.manifest import load_manifest

logger = setup_logger("editor")

__all__ = [
    "CuratorAgent",
    "EditorAgent",
    "ScriptwriterAgent",
]


class EditorAgent(BaseAgent):
    """Editor Agent handles clustering, briefing, validation, and approval of broadcast scripts."""

    def __init__(
        self,
        run_dir: Path | str,
        config: dict[str, Any] | None = None,
        editor_mode: str = "ide_agent",
        categories: list[str] | str | None = None,
    ) -> None:
        super().__init__(run_dir, config)
        self.curator = CuratorAgent(run_dir, config=config, categories=categories)
        self.scriptwriter = ScriptwriterAgent(run_dir, config=config, editor_mode=editor_mode)
        self.script_dir = self.curator.script_dir
        self.editor_cfg = self.curator.editor_cfg
        self.whitelist = self.curator.whitelist
        self.editor_mode = editor_mode
        self.categories = categories

    @property
    def name(self) -> str:
        return "editor"

    @property
    def schema_contract_path(self) -> str | None:
        return "contracts/script.schema.json"

    def prepare(self, manifest: dict[str, Any]) -> list[str]:
        """Step 1 (prepare): Clusters raw articles, calculates budget, generates shortlist and editor_brief.md."""
        return self.curator.prepare(manifest)

    def validate_draft(self, manifest: dict[str, Any], auto_approve: bool | None = None) -> list[str]:
        """Step 2 (validate): Validates draft_script.json. On pass, writes script.json and script_preview.md."""
        return self.scriptwriter.validate_draft(manifest, auto_approve=auto_approve)

    def approve(self, manifest: dict[str, Any]) -> list[str]:
        """Step 3 (approve): Writes approval.json and sets manifest status to done."""
        return self.scriptwriter.approve(manifest)

    def run(self, manifest: dict[str, Any]) -> list[str]:
        """Coordinates prepare, validate, or status reporting based on manifest state."""
        if manifest.get("status") == "abandoned":
            raise RuntimeError(f"Run '{self.run_dir.name}' is abandoned. No stage may run on it.")

        stage_meta = manifest.get("stages", {}).get("editor", {})
        status = stage_meta.get("status", "pending")
        draft_path = self.script_dir / "draft_script.json"

        if status == "pending":
            return self.prepare(manifest)

        if draft_path.exists() and status in ("prepared", "needs_revision"):
            logger.info("Draft script detected. Running deterministic validation...")
            return self.validate_draft(manifest)

        if status == "prepared":
            next_action = (
                f"Next action: Read {self.script_dir / 'editor_brief.md'}, "
                f"write draft_script.json and selection.json, then run:\n"
                f"  python -m src.agents.editor validate --date {self.run_dir.name}"
            )
            print(f"\n[PAUSED: PREPARED]\n{next_action}\n")
            return [str(self.script_dir / "editor_brief.md"), str(self.script_dir / "shortlist.json")]

        if status == "needs_revision":
            next_action = (
                f"Next action: Review errors in {self.script_dir / 'validation_report.json'}, "
                f"fix draft_script.json, then run:\n"
                f"  python -m src.agents.editor validate --date {self.run_dir.name}"
            )
            print(f"\n[PAUSED: NEEDS REVISION]\n{next_action}\n")
            return [str(self.script_dir / "validation_report.json")]

        if status == "awaiting_approval":
            next_action = (
                f"Next action: Review {self.script_dir / 'script_preview.md'} and run:\n"
                f"  python -m src.agents.editor approve --date {self.run_dir.name}"
            )
            print(f"\n[PAUSED: AWAITING APPROVAL]\n{next_action}\n")
            return [str(self.script_dir / "script.json"), str(self.script_dir / "script_preview.md")]

        if status == "done":
            return [str(self.script_dir / "script.json")]

        return self.prepare(manifest)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Editor Agent CLI.")
    parser.add_argument("action", choices=["prepare", "validate", "approve", "write"], help="Action to execute")
    parser.add_argument("--date", default=date.today().isoformat(), help="Run date (YYYY-MM-DD)")
    parser.add_argument("--provider", default=None, help="Optional LLM provider (gemini, anthropic, openai, ollama)")
    parser.add_argument("--categories", default=None, help="Optional comma-separated categories (e.g. sports, headlines)")
    parser.add_argument("--auto-approve", action="store_true", help="Automatically approve validated draft if validation passes cleanly")
    parser.add_argument("--fresh", action="store_true", help="Discard existing draft and regenerate from scratch instead of resuming surgical repairs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = Path("data/runs") / args.date
    if not run_dir.exists():
        print(f"[ERROR] Run directory not found: {run_dir}")
        return 1

    manifest_path = run_dir / "manifest.json"
    manifest = load_manifest(manifest_path) if manifest_path.exists() else {"stages": {}}
    agent = EditorAgent(run_dir, categories=args.categories)

    if args.action == "prepare":
        agent.prepare(manifest)
        return 0
    elif args.action == "write":
        from src.utils.llm_writer import generate_and_validate_draft

        res = generate_and_validate_draft(
            run_dir,
            provider=args.provider,
            categories=args.categories,
            fresh=args.fresh,
        )
        if res.get("ok") and args.auto_approve:
            manifest = load_manifest(manifest_path) if manifest_path.exists() else {"stages": {}}
            agent.approve(manifest)
            res["auto_approved"] = True
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    elif args.action == "validate":
        agent.validate_draft(manifest, auto_approve=True if args.auto_approve else None)
        stage_status = manifest.get("stages", {}).get("editor", {}).get("status")
        return 0 if stage_status in ("awaiting_approval", "done") else 1
    elif args.action == "approve":
        agent.approve(manifest)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
