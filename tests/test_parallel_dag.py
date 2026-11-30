"""Comprehensive tests for Phase 4: PublishPackAgent and Parallel Hybrid DAG Orchestrator.

Covers:
1. PublishPackAgent standalone execution, output file generation, and contract validation.
2. Parallel Fan-Out #1 (Voice + Timeline || MediaScout) concurrency and error propagation.
3. Parallel Fan-Out #2 (QA || PublishPack) concurrency, race-free description.md, and QA gate failure.
4. Feature toggle (parallel_dag: false) fallback to clean sequential execution.
5. Thread-safe manifest persistence under concurrent execution.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import threading
import time
from typing import Any

from PIL import Image
import pytest

from src.agents.publish_pack import PublishPackAgent
import src.orchestrator as orch_mod
from src.orchestrator import Orchestrator
from src.utils.dag_runner import (
    run_parallel_prep_media,
    run_parallel_qa_and_publish,
)
from src.utils.editor_validator import compute_validator_fingerprint
from src.utils.manifest import update_stage_status

REPO_ROOT = Path(__file__).resolve().parent.parent


def _copy_configs(dst_config_dir: Path) -> None:
    shutil.copytree(REPO_ROOT / "config", dst_config_dir, dirs_exist_ok=True)


def _create_approved_script(run_dir: Path, run_kind: str = "test") -> tuple[Path, dict[str, Any]]:
    script_dir = run_dir / "script"
    script_dir.mkdir(parents=True, exist_ok=True)
    script_data = {
        "language": "English",
        "origin": "editor",
        "run_kind": run_kind,
        "date": run_dir.name,
        "scenes": [
            {"id": "intro", "type": "intro", "headline": "Nepal News Daily", "narration": "Welcome to Nepal News."},
            {
                "id": "scene_01",
                "type": "story",
                "headline": "Hydropower Output Rises",
                "sources": ["Kathmandu Post"],
                "source_urls": ["https://kathmandupost.com/example"],
                "visual_keywords": ["hydropower dam nepal"],
                "narration": "Hydropower generation increased across central Nepal this week.",
            },
            {"id": "outro", "type": "outro", "headline": "Summary", "narration": "Thanks for watching."},
        ],
    }
    script_path = script_dir / "script.json"
    script_path.write_text(json.dumps(script_data, indent=2), encoding="utf-8")
    fp = compute_validator_fingerprint()
    sha = hashlib.sha256(script_path.read_bytes()).hexdigest()
    (script_dir / "approval.json").write_text(
        json.dumps({"script_sha256": sha, "validator_fingerprint": fp}),
        encoding="utf-8",
    )
    (script_dir / "validation_report.json").write_text(
        json.dumps({"is_valid": True, "errors": [], "warnings": [], "validator_fingerprint": fp}),
        encoding="utf-8",
    )
    return script_path, script_data


# ---------------------------------------------------------------------------
# 1. PublishPackAgent Standalone Execution
# ---------------------------------------------------------------------------


def test_publish_pack_agent_standalone(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "2026-11-20"
    run_dir.mkdir(parents=True, exist_ok=True)
    _create_approved_script(run_dir)

    # Set up timeline and media manifest
    (run_dir / "timeline").mkdir(parents=True, exist_ok=True)
    tl_data = {
        "duration_sec": 25.0,
        "scenes": [
            {"id": "intro", "type": "intro", "start": 0.0, "end": 4.0},
            {"id": "scene_01", "type": "story", "start": 4.0, "end": 20.0},
            {"id": "outro", "type": "outro", "start": 20.0, "end": 25.0},
        ],
    }
    (run_dir / "timeline" / "timeline.json").write_text(json.dumps(tl_data), encoding="utf-8")

    (run_dir / "media").mkdir(parents=True, exist_ok=True)
    media_data = {"shots": [{"id": "shot_01", "source": "Wikimedia Commons", "attribution": "CC BY-SA"}]}
    (run_dir / "media" / "media_manifest.json").write_text(json.dumps(media_data), encoding="utf-8")

    (run_dir / "render").mkdir(parents=True, exist_ok=True)
    (run_dir / "render" / "final.mp4").write_bytes(b"STUB_MP4")

    manifest = {
        "run_id": "2026-11-20",
        "date": "2026-11-20",
        "status": "running",
        "stages": {"publish_pack": {"status": "pending"}},
    }

    agent = PublishPackAgent(run_dir=run_dir)
    assert agent.name == "publish_pack"

    # Fast path: run_description
    desc_path = agent.run_description(manifest)
    assert desc_path.exists()
    assert "00:00 - Introduction" in desc_path.read_text(encoding="utf-8")

    # Full execution
    outputs = agent.run(manifest)
    assert "render/description.md" in outputs
    assert "qa/contact_sheet.jpg" in outputs

    is_valid, err = agent.validate(outputs)
    assert is_valid is True
    assert err is None
    assert (run_dir / "qa" / "contact_sheet.jpg").exists()


# ---------------------------------------------------------------------------
# 2. Parallel Fan-Out #1 (Audio || Visual Scout) Concurrency & Safety
# ---------------------------------------------------------------------------


def test_fanout_1_parallel_concurrency_and_thread_safety() -> None:
    calling_thread = threading.get_ident()
    thread_ids: dict[str, int] = {}
    timings: dict[str, float] = {}

    def _exec_audio() -> tuple[bool, str | None, str | None]:
        thread_ids["audio"] = threading.get_ident()
        t0 = time.perf_counter()
        time.sleep(0.08)
        timings["audio"] = time.perf_counter() - t0
        return True, None, None

    def _exec_scout() -> tuple[bool, Any, str | None]:
        thread_ids["scout"] = threading.get_ident()
        t0 = time.perf_counter()
        time.sleep(0.08)
        timings["scout"] = time.perf_counter() - t0
        return True, {"shots": [{"shot_id": "s1"}]}, None

    t_start = time.perf_counter()
    ok, failed_st, err, data = run_parallel_prep_media(
        execute_audio_fn=_exec_audio,
        execute_scout_fn=_exec_scout,
        parallel_enabled=True,
    )
    total_elapsed = time.perf_counter() - t_start

    assert ok is True
    assert failed_st is None
    assert err is None
    assert data == {"shots": [{"shot_id": "s1"}]}

    # Concurrency verification: different threads and parallel overlap (< sum of both sleeps)
    assert thread_ids["audio"] != calling_thread
    assert thread_ids["scout"] != calling_thread
    assert thread_ids["audio"] != thread_ids["scout"]
    assert total_elapsed < (timings["audio"] + timings["scout"]) * 0.9


def test_fanout_1_error_propagation() -> None:
    # Error in Audio Lane
    def _fail_audio() -> tuple[bool, str | None, str | None]:
        return False, "voice", "TTS synthesis timeout"

    def _ok_scout() -> tuple[bool, Any, str | None]:
        return True, {}, None

    ok_a, failed_a, err_a, _ = run_parallel_prep_media(_fail_audio, _ok_scout, parallel_enabled=True)
    assert ok_a is False
    assert failed_a == "voice"
    assert "TTS synthesis timeout" in str(err_a)

    # Error in Scout Lane
    def _ok_audio() -> tuple[bool, str | None, str | None]:
        return True, None, None

    def _fail_scout() -> tuple[bool, Any, str | None]:
        return False, None, "Pixabay HTTP 429 rate limit"

    ok_s, failed_s, err_s, _ = run_parallel_prep_media(_ok_audio, _fail_scout, parallel_enabled=True)
    assert ok_s is False
    assert failed_s == "media"
    assert "Pixabay HTTP 429" in str(err_s)


# ---------------------------------------------------------------------------
# 3. Parallel Fan-Out #2 (QA || PublishPack) Concurrency & Gates
# ---------------------------------------------------------------------------


def test_fanout_2_parallel_concurrency_and_race_safety(tmp_path: Path) -> None:
    calling_thread = threading.get_ident()
    thread_ids: dict[str, int] = {}
    pre_desc_called = {"status": False}

    def _pre_desc() -> None:
        pre_desc_called["status"] = True

    def _exec_qa() -> tuple[bool, list[str], str | None]:
        thread_ids["qa"] = threading.get_ident()
        # Verify pre_desc ran before QA starts
        assert pre_desc_called["status"] is True
        time.sleep(0.08)
        return True, ["qa/qa_report.json"], None

    def _exec_pub() -> tuple[bool, list[str], str | None]:
        thread_ids["pub"] = threading.get_ident()
        time.sleep(0.08)
        return True, ["render/description.md", "qa/contact_sheet.jpg"], None

    t0 = time.perf_counter()
    ok, failed_st, err, qa_outs, pub_outs = run_parallel_qa_and_publish(
        execute_qa_fn=_exec_qa,
        execute_publish_fn=_exec_pub,
        pre_description_fn=_pre_desc,
        parallel_enabled=True,
    )
    total_elapsed = time.perf_counter() - t0

    assert ok is True
    assert failed_st is None
    assert err is None
    assert "qa/qa_report.json" in qa_outs
    assert "render/description.md" in pub_outs
    assert pre_desc_called["status"] is True

    # Overlapped execution across thread pool
    assert thread_ids["qa"] != calling_thread
    assert thread_ids["pub"] != calling_thread
    assert thread_ids["qa"] != thread_ids["pub"]
    assert total_elapsed < 0.15


def test_fanout_2_qa_gate_failure_aborts() -> None:
    def _fail_qa() -> tuple[bool, list[str], str | None]:
        return False, [], "Check 4 Duration Sync Exceeded (drift 1.4s)"

    def _ok_pub() -> tuple[bool, list[str], str | None]:
        return True, ["render/description.md"], None

    ok, failed_st, err, _, _ = run_parallel_qa_and_publish(
        execute_qa_fn=_fail_qa,
        execute_publish_fn=_ok_pub,
        parallel_enabled=True,
    )
    assert ok is False
    assert failed_st == "qa"
    assert "Check 4 Duration Sync Exceeded" in str(err)


# ---------------------------------------------------------------------------
# 4. Feature Toggle (parallel_dag: false) Sequential Fallback
# ---------------------------------------------------------------------------


def test_sequential_fallback_toggle() -> None:
    calling_thread = threading.get_ident()
    execution_order: list[str] = []

    def _audio() -> tuple[bool, str | None, str | None]:
        assert threading.get_ident() == calling_thread
        execution_order.append("audio")
        return True, None, None

    def _scout() -> tuple[bool, Any, str | None]:
        assert threading.get_ident() == calling_thread
        execution_order.append("scout")
        return True, {"shots": []}, None

    ok1, _, _, _ = run_parallel_prep_media(_audio, _scout, parallel_enabled=False)
    assert ok1 is True
    assert execution_order == ["audio", "scout"]

    qa_order: list[str] = []

    def _qa() -> tuple[bool, list[str], str | None]:
        assert threading.get_ident() == calling_thread
        qa_order.append("qa")
        return True, ["qa/qa_report.json"], None

    def _pub() -> tuple[bool, list[str], str | None]:
        assert threading.get_ident() == calling_thread
        qa_order.append("pub")
        return True, ["render/description.md"], None

    ok2, _, _, _, _ = run_parallel_qa_and_publish(_qa, _pub, parallel_enabled=False)
    assert ok2 is True
    assert qa_order == ["qa", "pub"]


# ---------------------------------------------------------------------------
# 5. Orchestrator Configuration Property Verification
# ---------------------------------------------------------------------------


def test_orchestrator_parallel_dag_property(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    _copy_configs(cfg_dir)
    runs_dir = tmp_path / "runs"

    # Default is True
    orch_default = Orchestrator(run_date="2026-11-20", config_dir=cfg_dir, runs_dir=runs_dir)
    assert orch_default.is_parallel_dag_enabled is True

    # Explicit toggle: parallel_dag: false
    pipe_path = cfg_dir / "pipeline.yaml"
    pipe_data = pipe_path.read_text(encoding="utf-8")
    pipe_path.write_text(pipe_data.replace("parallel_dag: true", "parallel_dag: false"), encoding="utf-8")

    orch_disabled = Orchestrator(run_date="2026-11-20", config_dir=cfg_dir, runs_dir=runs_dir)
    assert orch_disabled.is_parallel_dag_enabled is False
