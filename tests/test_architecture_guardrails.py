"""Unit tests for architecture guardrails and approval gate exports."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

import pytest

import src.utils.approval_gate as approval_gate
import src.utils.editor_validator as editor_validator
from tools.check_architecture import (
    check_cross_agent_imports,
    check_downstream_editor_coupling,
    check_syntax,
    collect_agent_metrics,
    run_all_checks,
)


def test_check_architecture_passes_on_current_repo() -> None:
    """The architecture guardrail checker must pass cleanly on the active repository."""
    repo_root = Path(__file__).resolve().parent.parent
    passed = run_all_checks(repo_root)
    assert passed is True, "Architecture guardrail check failed on current repository"


def test_check_architecture_cli_exit_code_zero() -> None:
    """Running tools/check_architecture.py via CLI must exit with code 0."""
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "tools" / "check_architecture.py"
    proc = subprocess.run([sys.executable, str(script_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"check_architecture.py failed with stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert "[PASS] All architecture guardrail checks passed successfully!" in proc.stdout


def test_approval_gate_exports_match_editor_validator() -> None:
    """Verify that approval_gate exports are 100% backwards-compatible and identical in editor_validator."""
    exported_symbols = [
        "compute_downstream_contracts_hash",
        "compute_script_sha256",
        "compute_script_validation_fingerprint",
        "compute_validator_fingerprint",
        "extract_script_validation_fingerprint",
        "get_imported_src_files",
        "verify_script_approval_gate",
    ]

    for sym in exported_symbols:
        assert hasattr(approval_gate, sym), f"approval_gate missing {sym}"
        assert hasattr(editor_validator, sym), f"editor_validator missing re-export of {sym}"
        gate_obj = getattr(approval_gate, sym)
        val_obj = getattr(editor_validator, sym)
        assert gate_obj is val_obj, f"Symbol {sym} in editor_validator is not the identical re-exported object"


def test_fingerprint_parity_between_approval_gate_and_editor_validator() -> None:
    """Both modules must produce the exact same fingerprint structure and values."""
    fp_gate = approval_gate.compute_validator_fingerprint()
    fp_validator = editor_validator.compute_validator_fingerprint()

    assert fp_gate == fp_validator
    assert "script_validation_fingerprint" in fp_gate
    assert "contracts_hash" in fp_gate
    assert len(fp_gate["script_validation_fingerprint"]["validator_sha256"]) == 64


def test_syntax_checker_flags_invalid_syntax(tmp_path: Path) -> None:
    """check_syntax must detect and report syntax errors in Python files."""
    test_src = tmp_path / "src"
    test_src.mkdir(parents=True)
    bad_file = test_src / "bad_syntax.py"
    bad_file.write_text("def broken_syntax(:\n    pass\n", encoding="utf-8")

    errors = check_syntax(tmp_path)
    assert any("bad_syntax.py" in err for err in errors)


def test_cross_agent_checker_flags_unauthorized_imports(tmp_path: Path) -> None:
    """check_cross_agent_imports must flag any new cross-agent import not in the legacy allowlist."""
    agents_dir = tmp_path / "src" / "agents"
    agents_dir.mkdir(parents=True)

    # Valid agent importing base
    (agents_dir / "base.py").write_text("class BaseAgent: pass\n", encoding="utf-8")
    (agents_dir / "voice.py").write_text("from src.agents.base import BaseAgent\n", encoding="utf-8")

    # Invalid agent importing another agent without allowlist
    (agents_dir / "timeline.py").write_text("from src.agents.voice import VoiceAgent\n", encoding="utf-8")

    errors = check_cross_agent_imports(tmp_path)
    assert len(errors) == 1
    assert "timeline.py" in errors[0]
    assert "src.agents.voice" in errors[0]


def test_downstream_coupling_checker_flags_editor_validator_imports(tmp_path: Path) -> None:
    """check_downstream_editor_coupling must flag any non-editor agent importing editor_validator."""
    agents_dir = tmp_path / "src" / "agents"
    agents_dir.mkdir(parents=True)

    # Allowed: editor.py importing editor_validator
    (agents_dir / "editor.py").write_text("from src.utils.editor_validator import validate_script_draft\n", encoding="utf-8")

    # Disallowed: voice.py importing editor_validator
    (agents_dir / "voice.py").write_text("from src.utils.editor_validator import compute_validator_fingerprint\n", encoding="utf-8")

    errors = check_downstream_editor_coupling(tmp_path)
    assert len(errors) == 1
    assert "voice.py" in errors[0]
    assert "editor_validator" in errors[0]


def test_agent_metrics_collection(tmp_path: Path) -> None:
    """collect_agent_metrics must calculate LOC, max function length, and complexity."""
    agents_dir = tmp_path / "src" / "agents"
    agents_dir.mkdir(parents=True)
    code = (
        "def sample_func(x):\n"
        "    if x > 0:\n"
        "        return 1\n"
        "    elif x < 0:\n"
        "        return -1\n"
        "    return 0\n"
    )
    (agents_dir / "test_agent.py").write_text(code, encoding="utf-8")

    metrics = collect_agent_metrics(tmp_path)
    assert len(metrics) == 1
    m = metrics[0]
    assert m.filename == "test_agent.py"
    assert m.loc == 6
    assert m.max_func_loc == 6
    assert m.max_complexity == 3
    assert m.max_func_name == "sample_func"
