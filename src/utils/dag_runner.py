"""Parallel Hybrid DAG Runner for Nepal News Bot Orchestrator.

Provides thread-safe parallel fan-out primitives for:
1. Fan-Out #1: Sound & Timeline (GPU Lane) || Media Scout (Network I/O Lane)
2. Fan-Out #2: QA Verification (Verify Lane) || Publish Pack Assembly (Publish Lane)

Guarantees thread-safe manifest persistence, deterministic error propagation,
and graceful sequential fallback when parallel execution is disabled.
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
from typing import Any, Callable

logger = logging.getLogger("dag_runner")


def run_parallel_prep_media(
    execute_audio_fn: Callable[[], tuple[bool, str | None, str | None]],
    execute_scout_fn: Callable[[], tuple[bool, Any, str | None]],
    parallel_enabled: bool = True,
) -> tuple[bool, str | None, str | None, Any]:
    """Executes Fan-Out #1: Audio (voice -> timeline) in parallel with Visual Scouting.

    Args:
        execute_audio_fn: Callable executing voice -> timeline sequentially.
                          Returns (success, failed_stage, error_reason).
        execute_scout_fn: Callable executing media candidate discovery.
                          Returns (success, candidates_data, error_reason).
        parallel_enabled: Feature toggle (from execution.parallel_dag).

    Returns:
        tuple of (overall_success, failed_stage_name, error_reason, candidates_data)
    """
    if not parallel_enabled:
        logger.info("[DAG] Parallel DAG disabled: running audio and media scout sequentially.")
        audio_ok, failed_st, audio_err = execute_audio_fn()
        if not audio_ok:
            return False, failed_st, audio_err, None

        scout_ok, c_data, scout_err = execute_scout_fn()
        if not scout_ok:
            return False, "media", scout_err, None

        return True, None, None, c_data

    logger.info("[DAG] Parallel DAG Fan-Out #1: launching GPU Lane (voice->timeline) || Network Lane (media_scout)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="dag_prep") as executor:
        fut_audio = executor.submit(execute_audio_fn)
        fut_scout = executor.submit(execute_scout_fn)

        audio_ok, failed_st, audio_err = fut_audio.result()
        scout_ok, c_data, scout_err = fut_scout.result()

    if not audio_ok:
        logger.error(f"[DAG] Audio lane failed at stage '{failed_st}': {audio_err}")
        return False, failed_st, audio_err, c_data

    if not scout_ok:
        logger.error(f"[DAG] Media scout lane failed: {scout_err}")
        return False, "media", scout_err, None

    logger.info("[DAG] Parallel Fan-Out #1 joined successfully.")
    return True, None, None, c_data


def run_parallel_qa_and_publish(
    execute_qa_fn: Callable[[], tuple[bool, list[str], str | None]],
    execute_publish_fn: Callable[[], tuple[bool, list[str], str | None]],
    pre_description_fn: Callable[[], None] | None = None,
    parallel_enabled: bool = True,
) -> tuple[bool, str | None, str | None, list[str], list[str]]:
    """Executes Fan-Out #2: QA Verification in parallel with Publish Pack Assembly.

    Args:
        execute_qa_fn: Callable executing QA agent (with skip_publish_pack=True).
                       Returns (success, qa_outputs, error_reason).
        execute_publish_fn: Callable executing PublishPackAgent.
                            Returns (success, publish_outputs, error_reason).
        pre_description_fn: Optional fast synchronous callable to generate description.md
                            before QA checks run, avoiding race conditions on Check 9.
        parallel_enabled: Feature toggle (from execution.parallel_dag).

    Returns:
        tuple of (overall_success, failed_stage_name, error_reason, qa_outputs, publish_outputs)
    """
    if pre_description_fn is not None:
        try:
            pre_description_fn()
        except Exception as exc:
            logger.warning(f"[DAG] Pre-generating description.md raised warning: {exc}")

    if not parallel_enabled:
        logger.info("[DAG] Parallel DAG disabled: running QA and PublishPack sequentially.")
        qa_ok, qa_outs, qa_err = execute_qa_fn()
        if not qa_ok:
            return False, "qa", qa_err, qa_outs, []

        pub_ok, pub_outs, pub_err = execute_publish_fn()
        if not pub_ok:
            return False, "publish_pack", pub_err, qa_outs, pub_outs

        return True, None, None, qa_outs, pub_outs

    logger.info("[DAG] Parallel DAG Fan-Out #2: launching Verify Lane (qa) || Publish Lane (publish_pack)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="dag_publish") as executor:
        fut_qa = executor.submit(execute_qa_fn)
        fut_pub = executor.submit(execute_publish_fn)

        qa_ok, qa_outs, qa_err = fut_qa.result()
        pub_ok, pub_outs, pub_err = fut_pub.result()

    if not qa_ok:
        logger.error(f"[DAG] QA verification lane failed: {qa_err}")
        return False, "qa", qa_err, qa_outs, pub_outs

    if not pub_ok:
        logger.error(f"[DAG] Publish pack lane failed: {pub_err}")
        return False, "publish_pack", pub_err, qa_outs, pub_outs

    logger.info("[DAG] Parallel Fan-Out #2 joined successfully.")
    return True, None, None, qa_outs, pub_outs
