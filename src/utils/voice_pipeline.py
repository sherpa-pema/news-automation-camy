"""Voice pipeline and audio synthesis operations for Nepal News Bot.

Provides standalone audio normalization, sentence preparation, caching,
loudness mastering, acoustic validation, and voice reporting functions
to keep VoiceAgent compact and focused purely on coordination.
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import time
from typing import Any
import wave
import numpy as np
import yaml

from src.utils.logging import setup_logger
from src.utils.office_events import emit_office_event
from src.utils.text_normalizer import (
    get_unverified_pronunciations_applied,
    load_pronunciations,
    normalize_for_speech,
    split_into_sentences,
)
from src.utils.tts import (
    assemble_scene_audio,
    compute_voice_quality_index,
    concatenate_scenes,
    get_scene_padding,
    master_audio_loudnorm,
    measure_wav_artifacts,
    read_wav_info,
)

logger = setup_logger("voice_pipeline")


def clean_narration_text(text: str, pronunciations: dict[str, str] | None = None) -> str:
    """Cleans and normalizes script text for broadcast narration."""
    return normalize_for_speech(text, pronunciations)


def _compute_file_sha256(path: Path) -> str:
    """Returns SHA-256 hex digest of a file, or 'missing' if absent."""
    if not path.exists() or not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_scene_cache_key(
    cleaned_text: str,
    engine_name: str,
    voice: str,
    task: str,
    language_id: str,
    chunk_mode: str,
    ref_sha256: str,
    ref_txt_sha256: str,
    engine_settings: dict[str, Any],
    padding_policy: str = "broadcast",
    pad_before: float = 0.0,
    pad_after: float = 0.0,
    target_scene_rms_dbfs: float | None = None,
) -> str:
    """Computes deterministic cache key for a scene's synthesized audio."""
    payload = {
        "v": 3,
        "text": cleaned_text,
        "engine": engine_name,
        "voice": voice,
        "task": task,
        "language_id": language_id,
        "chunk_mode": chunk_mode,
        "ref_sha256": ref_sha256,
        "ref_txt_sha256": ref_txt_sha256,
        "model_path": engine_settings.get("model_path"),
        "base_seed": engine_settings.get("seed"),
        "padding_policy": padding_policy,
        "pad_before": pad_before,
        "pad_after": pad_after,
        "target_scene_rms_dbfs": target_scene_rms_dbfs,
        "n_candidates": engine_settings.get("n_candidates"),
        "f0_anchor": engine_settings.get("f0_anchor"),
        "speed": engine_settings.get("speed"),
        "cfg": engine_settings.get("cfg"),
        "sigma": engine_settings.get("sigma"),
        "temperature": engine_settings.get("temperature"),
        "max_length": engine_settings.get("max_length"),
        "crossfade_ms": engine_settings.get("crossfade_ms"),
        "text_normalization": engine_settings.get("text_normalization"),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _create_scene_aliases(scene_id: str, scene_wav_path: Path, audio_dir: Path) -> None:
    """Creates audio/scene_<id>.wav and audio/<id>.wav aliases using hardlinks (fallback to copyfile)."""
    alias_path = audio_dir / f"scene_{scene_id}.wav"
    try:
        if alias_path.exists():
            alias_path.unlink()
        os.link(scene_wav_path, alias_path)
    except Exception:
        shutil.copyfile(scene_wav_path, alias_path)

    if scene_id.startswith("scene_"):
        id_alias = audio_dir / f"{scene_id}.wav"
        try:
            if id_alias.exists():
                id_alias.unlink()
            os.link(scene_wav_path, id_alias)
        except Exception:
            shutil.copyfile(scene_wav_path, id_alias)


def extract_pending_proper_nouns(
    scenes: list[dict[str, Any]],
    pronunciations_file: Path | str = "config/pronunciations.yaml",
    whitelist_file: Path | str = "config/editor_whitelist.yaml",
) -> list[str]:
    """Identifies unmapped proper nouns across scenes absent from pronunciations and whitelist."""
    known_words: set[str] = set()
    p_path = Path(pronunciations_file)
    if p_path.exists():
        try:
            with open(p_path, "r", encoding="utf-8") as f:
                p_data = yaml.safe_load(f) or {}
            for w in p_data.get("pronunciations", {}).keys():
                for tok in re.findall(r"\b[a-zA-Z]+\b", w):
                    known_words.add(tok.lower())
        except Exception:
            pass

    w_path = Path(whitelist_file)
    if w_path.exists():
        try:
            with open(w_path, "r", encoding="utf-8") as f:
                w_data = yaml.safe_load(f) or {}
            for item in w_data.get("proper_nouns", []):
                for tok in re.findall(r"\b[a-zA-Z]+\b", item):
                    known_words.add(tok.lower())
        except Exception:
            pass

    pending: set[str] = set()
    for sc in scenes:
        narration = sc.get("narration", "")
        sentences = re.split(r"(?<=[.!?])\s+", narration)
        for sent in sentences:
            tokens = sent.strip().split()
            for idx, tok in enumerate(tokens):
                if idx == 0:
                    continue
                clean = re.sub(r"['’]s$", "", tok, flags=re.IGNORECASE)
                clean = re.sub(r"[^a-zA-Z]", "", clean)
                if len(clean) >= 2 and clean[0].isupper() and clean.lower() not in known_words:
                    pending.add(clean)

    return sorted(pending)


def check_audio_silence_gaps(wav_path: Path | str, threshold_db: float = -45.0) -> float:
    """Measures maximum internal silence gap in seconds inside a WAV file (format-aware, vectorized)."""
    p = Path(wav_path)
    if not p.exists() or p.stat().st_size == 0:
        return 0.0

    try:
        import soundfile as sf
        arr, sr = sf.read(str(p), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr == 0 or len(arr) == 0:
            return 0.0
        win_size = int(sr * 0.05)
        if win_size == 0:
            return 0.0
        thresh_sq = (10.0 ** (threshold_db / 20.0)) ** 2
        total_wins = len(arr) // win_size
        if total_wins == 0:
            return 0.0
        win_blocks = arr[: total_wins * win_size].reshape(total_wins, win_size)
        mean_sq = np.mean(win_blocks ** 2, axis=1)
        is_silent = mean_sq < thresh_sq
        if not np.any(is_silent):
            return 0.0
        padded = np.pad(is_silent.astype(np.int8), (1, 1), mode="constant")
        diffs = np.diff(padded)
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        max_streak = int(np.max(ends - starts)) if len(starts) > 0 else 0
        return round(max_streak * 0.05, 3)
    except Exception:
        pass

    try:
        with wave.open(str(p), "rb") as wf:
            sr, n_frames, ch, sw = wf.getframerate(), wf.getnframes(), max(1, wf.getnchannels()), wf.getsampwidth()
            raw = wf.readframes(n_frames)
        if sr == 0 or len(raw) == 0:
            return 0.0
        thresh_lin = 10.0 ** (threshold_db / 20.0)
        win_size = int(sr * 0.05)
        if win_size == 0:
            return 0.0
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.float32).copy()
        elif sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raw_b = np.frombuffer(raw, dtype=np.uint8)
            samples_24 = raw_b[: len(raw_b) - (len(raw_b) % 3)].reshape(-1, 3)
            padded_24 = np.pad(samples_24, ((0, 0), (1, 0)), mode="constant")
            arr = padded_24.view(dtype="<i4").squeeze(-1).astype(np.float32) / 2147483648.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        total_wins = len(arr) // win_size
        if total_wins == 0:
            return 0.0
        win_blocks = arr[: total_wins * win_size].reshape(total_wins, win_size)
        is_silent = np.mean(win_blocks ** 2, axis=1) < (thresh_lin ** 2)
        if not np.any(is_silent):
            return 0.0
        diffs = np.diff(np.pad(is_silent.astype(np.int8), (1, 1), mode="constant"))
        starts, ends = np.where(diffs == 1)[0], np.where(diffs == -1)[0]
        max_streak = int(np.max(ends - starts)) if len(starts) > 0 else 0
        return round(max_streak * 0.05, 3)
    except Exception:
        return 0.0


def extract_engine_settings(voice_cfg: dict[str, Any], engine_name: str) -> tuple[dict[str, Any], str, str]:
    """Extracts normalized engine settings and reference checksums."""
    engine_settings = {
        "model_path": voice_cfg.get("model_path", "models/Ming-3.0-tts-0.5b"),
        "task": voice_cfg.get("task", "TTS"),
        "voice": voice_cfg.get("voice", "NP_lemi"),
        "language_id": voice_cfg.get("language_id", "en"),
        "instruction_schema": voice_cfg.get("instruction_schema", "en"),
        "device": voice_cfg.get("device", "cuda:0"),
        "dtype": voice_cfg.get("dtype", "bfloat16"),
        "speed": voice_cfg.get("speed"),
        "cfg": float(voice_cfg.get("cfg", 2.0)),
        "sigma": float(voice_cfg.get("sigma", 0.25)),
        "temperature": float(voice_cfg.get("temperature", 0.0)),
        "max_length": int(voice_cfg.get("max_length", 24)),
        "crossfade_ms": float(voice_cfg.get("crossfade_ms", 12.0)),
        "daemon_url": voice_cfg.get("daemon_url"),
        "text_normalization": voice_cfg.get("text_normalization", False),
        "reference_wav": voice_cfg.get("reference_wav", "config/voice/reference.wav"),
        "reference_txt": voice_cfg.get("reference_txt", "config/voice/reference.txt"),
        "similarity_threshold": float(voice_cfg.get("similarity_threshold", 0.72)),
        "f0_tolerance_pct": float(voice_cfg.get("f0_tolerance_pct", 0.15)),
        "n_candidates": int(voice_cfg.get("n_candidates", 1)),
        "f0_anchor": str(voice_cfg.get("f0_anchor", "running_median")).strip().lower(),
        "ranker_weights": voice_cfg.get("ranker_weights", {"cosine": 1.0, "f0": 0.6, "duration": 0.2, "artifacts": 0.2}),
        "seed": int(voice_cfg.get("base_seed", 1895)),
        "max_retries": int(voice_cfg.get("max_retries", 2)),
    }
    ref_sha = _compute_file_sha256(Path(engine_settings["reference_wav"])) if engine_name != "fake" else "fake"
    ref_txt_sha = _compute_file_sha256(Path(engine_settings["reference_txt"])) if engine_name != "fake" and engine_settings["reference_txt"] else "fake"
    return engine_settings, ref_sha, ref_txt_sha


def _check_scene_disk_cache(
    scene_id: str,
    scene_wav_path: Path,
    scene_meta_path: Path,
    cache_key: str,
    is_semantic_hit: bool,
    scene_consistency_map: dict[str, Any],
) -> tuple[bool, float]:
    """Checks if valid pre-existing WAV and metadata exist matching cache key."""
    if not (scene_wav_path.exists() and scene_meta_path.exists() and scene_wav_path.stat().st_size > 1000):
        return False, 0.0
    try:
        meta_data = json.loads(scene_meta_path.read_text(encoding="utf-8"))
        info = read_wav_info(scene_wav_path)
        passes_cons = is_semantic_hit or all(m.get("passes_gate", True) for m in meta_data.get("consistency", {}).values())
        if (meta_data.get("cache_key") == cache_key or is_semantic_hit) and info["duration_sec"] > 0.1 and passes_cons:
            for k_id, k_metrics in meta_data.get("consistency", {}).items():
                c_copy = dict(k_metrics)
                c_copy["cached"] = True
                scene_consistency_map[k_id] = c_copy
            ref_f0 = float(meta_data.get("reference_f0_hz", 0.0))
            return True, ref_f0
    except Exception:
        pass
    return False, 0.0


def prepare_scene_audio_plan(
    target_scenes: list[dict[str, Any]],
    pronunciations: dict[str, str],
    engine_name: str,
    engine_settings: dict[str, Any],
    ref_sha: str,
    ref_txt_sha: str,
    voice_cfg: dict[str, Any],
    only_scene: str | None,
    scenes_dir: Path,
    temp_sentences_dir: Path,
    manifest: dict[str, Any],
    persistent_dir: Path,
    logger_instance: logging.Logger,
) -> tuple[list[dict[str, Any]], dict[str, list[Path]], dict[str, str], set[str], dict[str, Any], float, list[dict[str, Any]]]:
    """Plans scene chunks, checks persistent/local disk cache, and filters items needing synthesis."""
    all_items: list[dict[str, Any]] = []
    scene_items_map: dict[str, list[Path]] = {}
    scene_cache_keys: dict[str, str] = {}
    cached_scenes: set[str] = set()
    scene_consistency_map: dict[str, Any] = {}
    reference_f0_hz = 0.0

    voice, task, lang_id = engine_settings["voice"], engine_settings["task"], engine_settings["language_id"]
    chunk_mode = voice_cfg.get("chunk_mode", "scene").lower().strip()
    padding_policy = str(voice_cfg.get("padding_policy", "fixed")).strip().lower()
    pad_before, pad_after = float(voice_cfg.get("pad_before", 0.4)), float(voice_cfg.get("pad_after", 0.6))
    raw_scene_rms = voice_cfg.get("target_scene_rms_dbfs", -23.0)
    target_rms = float(raw_scene_rms) if raw_scene_rms is not None else None

    for idx, scene in enumerate(target_scenes):
        scene_id = scene["id"]
        cleaned_text = clean_narration_text(scene.get("narration", ""), pronunciations)
        s_pad_before, s_pad_after = get_scene_padding(scene_id=scene_id, scene_idx=idx, total_scenes=len(target_scenes), padding_policy=padding_policy, pad_before_fallback=pad_before, pad_after_fallback=pad_after)
        cache_key = _compute_scene_cache_key(cleaned_text, engine_name, voice, task, lang_id, chunk_mode, ref_sha, ref_txt_sha, engine_settings, padding_policy, s_pad_before, s_pad_after, target_rms)
        scene_cache_keys[scene_id] = cache_key
        scene_wav_path, scene_meta_path = scenes_dir / f"{scene_id}.wav", scenes_dir / f"{scene_id}.meta.json"
        force_regen = (only_scene is not None and scene_id == only_scene)

        is_semantic_hit = False
        if not force_regen and scene_id == "intro" and (not scene_wav_path.exists() or scene_wav_path.stat().st_size <= 1000):
            is_semantic_hit = check_persistent_intro_cache(scene_id, scene, manifest, cache_key, scene_wav_path, scene_meta_path, persistent_dir, logger_instance)

        if not force_regen:
            is_hit, hit_f0 = _check_scene_disk_cache(scene_id, scene_wav_path, scene_meta_path, cache_key, is_semantic_hit, scene_consistency_map)
            if is_hit:
                cached_scenes.add(scene_id)
                if not reference_f0_hz and hit_f0:
                    reference_f0_hz = hit_f0
                logger_instance.info(f"Reusing cached scene audio (hash match): {scene_id}")
                continue

        if chunk_mode == "scene":
            s_path = temp_sentences_dir / f"{scene_id}_raw.wav"
            all_items.append({"id": scene_id, "text": cleaned_text, "out_path": str(s_path), "scene_id": scene_id})
            scene_items_map[scene_id] = [s_path]
        else:
            scene_items_map[scene_id] = []
            for s_idx, sent in enumerate(split_into_sentences(cleaned_text)):
                s_id = f"{scene_id}_s{s_idx}"
                s_path = temp_sentences_dir / f"{s_id}.wav"
                all_items.append({"id": s_id, "text": sent, "out_path": str(s_path), "scene_id": scene_id})
                scene_items_map[scene_id].append(s_path)

    items_to_synth = []
    for item in all_items:
        s_path = Path(item["out_path"])
        scene_id = item.get("scene_id") or item["id"].split("_s")[0]
        force_regen = (only_scene is not None and scene_id == only_scene)
        is_valid = s_path.exists() and s_path.stat().st_size > 1000 and not force_regen and read_wav_info(s_path).get("duration_sec", 0.0) > 0.1
        if not is_valid:
            if s_path.exists(): s_path.unlink()
            items_to_synth.append(item)
        else:
            logger_instance.info(f"Using existing cached chunk audio: {item['id']}")

    return all_items, scene_items_map, scene_cache_keys, cached_scenes, scene_consistency_map, reference_f0_hz, items_to_synth


def verify_voice_provenance_gate(run_dir: Path, script_path: Path, script_data: dict[str, Any]) -> None:
    """Verifies that script.json approval and validator fingerprints remain uncorrupted."""
    origin = script_data.get("origin", "editor")
    if origin == "fixture":
        return

    approval_file = run_dir / "script" / "approval.json"
    if not approval_file.exists():
        raise ValueError("script changed after approval, re-run validate and approve")
    app_data = json.loads(approval_file.read_text(encoding="utf-8"))
    curr_hash = hashlib.sha256(script_path.read_bytes()).hexdigest()
    if app_data.get("script_sha256") != curr_hash:
        raise ValueError("script changed after approval, re-run validate and approve")

    from src.utils.approval_gate import compute_validator_fingerprint, extract_script_validation_fingerprint
    curr_fp = extract_script_validation_fingerprint(compute_validator_fingerprint())
    app_fp = extract_script_validation_fingerprint(app_data.get("validator_fingerprint"))
    if app_fp and app_fp != curr_fp:
        raise ValueError("validator or editor config changed after approval, re-run validate and approve")

    rep_file = run_dir / "script" / "validation_report.json"
    if rep_file.exists():
        rep_data = json.loads(rep_file.read_text(encoding="utf-8"))
        rep_fp = extract_script_validation_fingerprint(rep_data.get("validator_fingerprint"))
        if rep_fp and rep_fp != curr_fp:
            raise ValueError("validator or editor config changed since validation, re-run validate and approve")


def check_persistent_intro_cache(
    scene_id: str,
    scene_dict: dict[str, Any],
    manifest: dict[str, Any],
    cache_key: str,
    scene_wav_path: Path,
    scene_meta_path: Path,
    persistent_dir: Path,
    logger_instance: logging.Logger,
) -> bool:
    """Checks persistent intro audio cache across runs, copying matching assets if valid."""
    if scene_id != "intro":
        return False
    from src.utils.category_intro import get_intro_cache_filenames, identify_category_from_intro
    cat_key = identify_category_from_intro(scene_dict, manifest)
    if not cat_key:
        return False

    sem_wav, sem_meta = get_intro_cache_filenames(cat_key)
    p_wav, p_meta = persistent_dir / sem_wav, persistent_dir / sem_meta

    if not (p_wav.exists() and p_meta.exists() and p_wav.stat().st_size > 1000):
        p_wav_h, p_meta_h = persistent_dir / f"intro_{cache_key}.wav", persistent_dir / f"intro_{cache_key}.meta.json"
        if p_wav_h.exists() and p_meta_h.exists() and p_wav_h.stat().st_size > 1000:
            p_wav, p_meta = p_wav_h, p_meta_h

    if p_wav.exists() and p_meta.exists() and p_wav.stat().st_size > 1000:
        try:
            p_meta_data = json.loads(p_meta.read_text(encoding="utf-8"))
            if p_meta_data.get("cache_key") == cache_key:
                shutil.copyfile(p_wav, scene_wav_path)
                shutil.copyfile(p_meta, scene_meta_path)
                logger_instance.info(f"[PERSISTENT CACHE HIT] Reusing cached intro audio across runs: {p_wav.name}")
                return True
            logger_instance.info(f"[PERSISTENT CACHE STALE] Narration or settings changed for {p_wav.name}, re-synthesizing...")
        except Exception as exc:
            logger_instance.warning(f"Failed copying persistent cached intro: {exc}")
    return False


def save_persistent_intro_cache(
    scene_dict: dict[str, Any],
    manifest: dict[str, Any],
    scene_wav_path: Path,
    scene_meta_path: Path,
    persistent_dir: Path,
    logger_instance: logging.Logger,
) -> None:
    """Saves assembled intro audio to persistent category intro cache directory."""
    try:
        from src.utils.category_intro import get_intro_cache_filenames, identify_category_from_intro
        cat_key = identify_category_from_intro(scene_dict, manifest)
        if cat_key:
            sem_wav, sem_meta = get_intro_cache_filenames(cat_key)
            persistent_dir.mkdir(parents=True, exist_ok=True)
            p_wav, p_meta = persistent_dir / sem_wav, persistent_dir / sem_meta
            shutil.copyfile(scene_wav_path, p_wav)
            shutil.copyfile(scene_meta_path, p_meta)
            logger_instance.info(f"[PERSISTENT CACHE SAVED] Cached intro audio for future runs: {p_wav.name}")
    except Exception as exc:
        logger_instance.warning(f"Failed saving persistent cached intro audio: {exc}")


def synthesize_chunk_items(
    items_to_synthesize: list[dict[str, Any]],
    tts_engine: Any,
    engine_settings: dict[str, Any],
    batching: int,
    chunk_mode: str,
    cached_scenes: set[str],
    all_items_count: int,
    target_scenes_count: int,
    run_dir: Path,
    logger_instance: logging.Logger,
) -> tuple[float, float, dict[str, float], float, int, dict[str, Any]]:
    """Synthesizes batch items using TTS engine and gathers timing, consistency metrics."""
    if not items_to_synthesize:
        logger_instance.info(f"All {target_scenes_count} scene(s) already synthesized and valid on disk.")
        return 0.0, 0.0, {"model_load": 0.0}, 0.0, 0, {}

    step_size = batching if batching > 0 else len(items_to_synthesize)
    logger_instance.info(
        f"Synthesizing {len(items_to_synthesize)} {chunk_mode}(s) "
        f"({len(cached_scenes)} scene(s) cached, {all_items_count - len(items_to_synthesize)} chunk(s) cached) "
        f"across {target_scenes_count} scene(s)..."
    )
    t0 = time.time()
    total_model_load = 0.0
    total_retries = 0
    reference_f0_hz = 0.0
    stage_breakdown: dict[str, float] = {"model_load": 0.0, "prefill": 0.0, "ar_step": 0.0, "cfm": 0.0, "vae_decode": 0.0, "qc": 0.0, "write": 0.0}
    scene_consistency_map: dict[str, Any] = {}
    base_seed = int(engine_settings.get("seed", 1895))

    for b_idx in range(0, len(items_to_synthesize), step_size):
        b_items = items_to_synthesize[b_idx : b_idx + step_size]
        cur_done = min(b_idx + len(b_items), len(items_to_synthesize))
        emit_office_event(run_dir, "substage_progress", stage="voice", current=cur_done, total=len(items_to_synthesize), message=f"Synthesizing voice chunk {cur_done}/{len(items_to_synthesize)}")
        b_settings = dict(engine_settings)
        b_settings["seed"] = base_seed + (b_idx * 100)
        batch_result = tts_engine.synthesize_batch(b_items, b_settings)
        total_model_load += batch_result.get("model_load_time_sec", 0.0)
        if "stage_breakdown_sec" in batch_result:
            for k, v in batch_result["stage_breakdown_sec"].items():
                stage_breakdown[k] = round(stage_breakdown.get(k, 0.0) + v, 3)
        if batch_result.get("reference_f0_hz"):
            reference_f0_hz = float(batch_result["reference_f0_hz"])

        for res_item in batch_result.get("results", []):
            total_retries += res_item.get("retries", 0)
            r_id = res_item.get("id", "")
            scene_consistency_map[r_id] = {
                "cosine_sim": res_item.get("cosine_sim", 1.0), "f0_median_hz": res_item.get("f0_median_hz", 0.0),
                "target_f0_hz": res_item.get("target_f0_hz", 0.0), "retries": res_item.get("retries", 0),
                "passes_gate": res_item.get("passes_gate", True), "selected_candidate_idx": res_item.get("selected_candidate_idx", 0),
                "seed_used": res_item.get("seed_used", base_seed), "ranker_score": res_item.get("ranker_score"),
                "ranker_breakdown": res_item.get("ranker_breakdown"), "candidates_evaluated": res_item.get("candidates_evaluated"),
            }
            if res_item.get("status") == "failed":
                raise RuntimeError(f"Failed to synthesize {chunk_mode} {r_id}: {res_item.get('error', 'Unknown error')}")

    total_synth_time = time.time() - t0
    stage_breakdown["model_load"] = round(total_model_load, 2)
    return total_synth_time, total_model_load, stage_breakdown, reference_f0_hz, total_retries, scene_consistency_map


def assemble_all_scenes(
    target_scenes: list[dict[str, Any]],
    scenes_dir: Path,
    audio_dir: Path,
    scene_items_map: dict[str, list[Path]],
    cached_scenes: set[str],
    scene_cache_keys: dict[str, str],
    scene_consistency_map: dict[str, Any],
    reference_f0_hz: float,
    voice_cfg: dict[str, Any],
    persistent_dir: Path,
    manifest: dict[str, Any],
    run_dir: Path,
    logger_instance: logging.Logger,
) -> float:
    """Assembles audio chunks for each scene with padding and active RMS leveling."""
    t_start = time.time()
    chunk_mode = voice_cfg.get("chunk_mode", "scene").lower().strip()
    pause_between_sentences = float(voice_cfg.get("pause_between_sentences", 0.25))
    padding_policy = str(voice_cfg.get("padding_policy", "fixed")).strip().lower()
    pad_before = float(voice_cfg.get("pad_before", 0.4))
    pad_after = float(voice_cfg.get("pad_after", 0.6))
    raw_rms = voice_cfg.get("target_scene_rms_dbfs", -23.0)
    target_scene_rms_dbfs = float(raw_rms) if raw_rms is not None else None
    pause_to_use = 0.0 if chunk_mode == "scene" else pause_between_sentences

    for idx, scene in enumerate(target_scenes):
        scene_id = scene["id"]
        scene_wav_path = scenes_dir / f"{scene_id}.wav"
        emit_office_event(run_dir, "substage_progress", stage="voice", current=idx + 1, total=len(target_scenes), message=f"Voice scene {idx + 1}/{len(target_scenes)} ({scene_id})", extra={"scene_id": scene_id})
        if scene_id in cached_scenes:
            _create_scene_aliases(scene_id, scene_wav_path, audio_dir)
            continue

        wav_paths = scene_items_map[scene_id]
        s_pad_before, s_pad_after = get_scene_padding(
            scene_id=scene_id, scene_idx=idx, total_scenes=len(target_scenes),
            padding_policy=padding_policy, pad_before_fallback=pad_before, pad_after_fallback=pad_after,
        )
        scene_dur = assemble_scene_audio(
            wav_paths, scene_wav_path, pause_sec=pause_to_use, pad_before=s_pad_before,
            pad_after=s_pad_after, target_sample_rate=44100, target_rms_dbfs=target_scene_rms_dbfs,
        )
        scene_meta_path = scenes_dir / f"{scene_id}.meta.json"
        scene_cons = {k: v for k, v in scene_consistency_map.items() if k == scene_id or k.startswith(f"{scene_id}_s")}
        scene_meta_path.write_text(json.dumps({"cache_key": scene_cache_keys[scene_id], "reference_f0_hz": reference_f0_hz, "consistency": scene_cons}, indent=2), encoding="utf-8")

        if scene_id == "intro":
            save_persistent_intro_cache(scene, manifest, scene_wav_path, scene_meta_path, persistent_dir, logger_instance)

        _create_scene_aliases(scene_id, scene_wav_path, audio_dir)
        logger_instance.info(f"Scene '{scene_id}' assembled: duration = {scene_dur:.2f}s")

    return time.time() - t_start


def master_narration_audio(
    scenes: list[dict[str, Any]],
    scenes_dir: Path,
    audio_dir: Path,
    target_lufs: float,
    limiter_ceiling_dbfs: float,
    output_sample_rate: int,
    highpass_hz: float,
    compressor: bool,
    limiter: bool,
    loudness_strategy: str,
    logger_instance: logging.Logger,
) -> tuple[Path, dict[str, Any], float, float, int, int]:
    """Concatenates scenes and applies two-pass loudnorm mastering to output master narration."""
    scene_files = [scenes_dir / f"{s['id']}.wav" for s in scenes]
    for sf in scene_files:
        if not sf.exists():
            raise FileNotFoundError(f"Missing assembled scene audio: {sf}")

    raw_concat_path = audio_dir / "raw_concat.wav"
    concatenate_scenes(scene_files, raw_concat_path)

    master_narration_path = audio_dir / "narration.wav"
    logger_instance.info(f"Mastering narration with FFmpeg two-pass loudnorm (target={target_lufs} LUFS)...")
    t0 = time.time()
    master_stats = master_audio_loudnorm(
        raw_concat_path, master_narration_path, target_lufs=target_lufs, true_peak=limiter_ceiling_dbfs,
        sample_rate=output_sample_rate, highpass_hz=highpass_hz, compressor=compressor, limiter=limiter,
        limiter_ceiling_dbfs=limiter_ceiling_dbfs, loudness_strategy=loudness_strategy,
    )
    mastering_time_sec = time.time() - t0
    raw_concat_path.unlink(missing_ok=True)

    master_info = read_wav_info(master_narration_path)
    final_dur = master_info["duration_sec"]
    total_frames = master_info.get("frames", 0)
    master_sr = master_info.get("sample_rate", output_sample_rate) or 48000
    if total_frames == 0 and final_dur > 0:
        total_frames = int(round(final_dur * master_sr))

    return master_narration_path, master_stats, mastering_time_sec, final_dur, total_frames, master_sr


def compute_scene_durations_and_16k(
    scenes: list[dict[str, Any]],
    scenes_dir: Path,
    audio_dir: Path,
    master_narration_path: Path,
    total_master_samples: int,
    master_sr: int,
    padding_policy: str,
    pad_before: float,
    pad_after: float,
    logger_instance: logging.Logger,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Computes sample-exact scene boundaries anchored to master track and resamples 16kHz slices."""
    raw_frames_list = [read_wav_info(scenes_dir / f"{s['id']}.wav").get("frames", 0) for s in scenes]
    total_raw_frames = sum(raw_frames_list)
    all_scene_durations: list[dict[str, Any]] = []
    scene_metrics: list[dict[str, Any]] = []
    current_sample = 0

    for idx, scene in enumerate(scenes):
        s_id = scene["id"]
        s_frames = raw_frames_list[idx]
        start_samp = current_sample
        if idx == len(scenes) - 1:
            end_samp = total_master_samples
        else:
            share = (s_frames / total_raw_frames) if total_raw_frames > 0 else (1.0 / len(scenes))
            end_samp = min(total_master_samples, current_sample + int(round(total_master_samples * share)))
        current_sample = end_samp

        start_sec = round(start_samp / master_sr, 4)
        end_sec = round(end_samp / master_sr, 4)
        dur_sec = round((end_samp - start_samp) / master_sr, 4)
        s_pad_before, s_pad_after = get_scene_padding(scene_id=s_id, scene_idx=idx, total_scenes=len(scenes), padding_policy=padding_policy, pad_before_fallback=pad_before, pad_after_fallback=pad_after)

        all_scene_durations.append({
            "id": s_id, "file": f"audio/scenes/{s_id}.wav", "start_sec": start_sec, "end_sec": end_sec,
            "duration_sec": dur_sec, "start_sample": start_samp, "end_sample": end_samp,
            "mastered_16k_path": f"audio/scenes_mastered_16k/{s_id}.wav", "pad_before": s_pad_before, "pad_after": s_pad_after,
        })
        scene_metrics.append({
            "id": s_id, "estimated_duration_sec": scene.get("estimated_duration_sec", 0.0),
            "actual_duration_sec": dur_sec, "pad_before": s_pad_before, "pad_after": s_pad_after, "file": f"audio/scenes/{s_id}.wav",
        })

    # Resample to 16kHz and slice
    try:
        mastered_16k_dir = audio_dir / "scenes_mastered_16k"
        mastered_16k_dir.mkdir(parents=True, exist_ok=True)
        narration_16k_path = audio_dir / "narration_16k.wav"
        cmd_16k = ["ffmpeg", "-y", "-i", str(master_narration_path), "-af", "aresample=resampler=soxr:osr=16000", "-ac", "1", "-c:a", "pcm_s16le", str(narration_16k_path)]
        subprocess.run(cmd_16k, capture_output=True, check=True)
        with wave.open(str(narration_16k_path), "rb") as wf_16k:
            n_16k = wf_16k.getnframes()
            bytes_16k = wf_16k.readframes(n_16k)
        for d_item in all_scene_durations:
            s_id = d_item["id"]
            st_16k = d_item["start_sample"] // 3
            end_16k = n_16k if d_item["end_sample"] == total_master_samples else d_item["end_sample"] // 3
            sc_16k_path = mastered_16k_dir / f"{s_id}.wav"
            with wave.open(str(sc_16k_path), "wb") as sc_wf:
                sc_wf.setnchannels(1)
                sc_wf.setsampwidth(2)
                sc_wf.setframerate(16000)
                sc_wf.writeframes(bytes_16k[st_16k * 2 : end_16k * 2])
    except Exception as e:
        logger_instance.warning(f"Could not produce 16k mastered audio: {e}")

    (audio_dir / "scene_durations.json").write_text(json.dumps(all_scene_durations, indent=2), encoding="utf-8")
    return all_scene_durations, scene_metrics


def validate_voice_outputs(run_dir: Path, output_files: list[str], voice_cfg: dict[str, Any]) -> tuple[bool, str | None]:
    """Validates acoustic, duration, and gating contracts for voice deliverables."""
    master_path = run_dir / "audio" / "narration.wav"
    if not master_path.exists():
        return False, "Master narration file not found: audio/narration.wav"
    if master_path.stat().st_size < 1000:
        return False, "Master narration file is suspiciously small or empty: audio/narration.wav"

    try:
        info = read_wav_info(master_path)
    except Exception as exc:
        return False, f"Failed to read master narration WAV: {exc}"

    if info["sample_rate"] != 48000:
        return False, f"Master sample rate must be 48000 Hz, got {info['sample_rate']} Hz"
    if info["channels"] != 1:
        return False, f"Master audio must be mono, got {info['channels']} channels"

    only_scene = voice_cfg.get("only_scene")
    if not only_scene:
        min_dur = float(voice_cfg.get("min_duration_sec", 60.0))
        max_dur = float(voice_cfg.get("max_duration_sec", 240.0))
        total_dur = info["duration_sec"]
        if total_dur < min_dur or total_dur > max_dur:
            return False, f"Total narration duration {total_dur:.1f}s outside valid window ({min_dur}s - {max_dur}s)"

    scenes_dir = run_dir / "audio" / "scenes"
    if not scenes_dir.exists():
        return False, "audio/scenes directory does not exist"
    scene_files = list(scenes_dir.glob("*.wav"))
    if not scene_files:
        return False, "No scene WAV files found in audio/scenes"

    for sf in scene_files:
        if sf.stat().st_size < 1000:
            return False, f"Scene audio {sf.name} is empty or too small"
        max_silence = check_audio_silence_gaps(sf)
        if max_silence > 1.5:
            return False, f"Scene audio {sf.name} contains internal silence gap of {max_silence:.2f}s > 1.5s"

    meas_cmd = ["ffmpeg", "-i", str(master_path), "-filter_complex", "ebur128=peak=true", "-f", "null", "-"]
    try:
        meas = subprocess.run(meas_cmd, capture_output=True, text=True, check=True)
        out_tp_match = re.search(r"Peak:\s*(-?[\d\.]+)\s*dBFS", meas.stderr)
        if out_tp_match and float(out_tp_match.group(1)) > -0.05:
            return False, f"Digital clipping detected in narration.wav: True Peak = {float(out_tp_match.group(1)):.2f} dBFS >= 0 dBFS"
    except Exception as exc:
        return False, f"Failed to run audio loudness validation: {exc}"

    return _validate_voice_report_gates(run_dir, voice_cfg)


def measure_scene_metrics_and_vqi(
    scenes: list[dict[str, Any]],
    scene_metrics: list[dict[str, Any]],
    all_scene_durations: list[dict[str, Any]],
    master_narration_path: Path,
    audio_dir: Path,
    final_duration_sec: float,
    scene_consistency_map: dict[str, Any],
    reference_f0_hz: float,
) -> dict[str, Any]:
    """Measures per-scene loudness, true peak, audio artifacts, and builds Voice Quality Index."""
    words_map = {sc["id"]: len(sc.get("narration", "").split()) for sc in scenes}
    master_data, master_sr = None, 48000
    try:
        import soundfile as sf
        master_data, master_sr = sf.read(str(master_narration_path), dtype="float32")
        if master_data.ndim > 1:
            master_data = master_data.mean(axis=1)
    except Exception:
        pass

    for sm in scene_metrics:
        s_file = audio_dir / f"scenes/{sm['id']}.wav"
        dur_info = next((d for d in all_scene_durations if d["id"] == sm["id"]), None)
        start_t = dur_info["start_sec"] if dur_info else 0.0
        dur_t = dur_info["duration_sec"] if dur_info else sm["actual_duration_sec"]

        sc_lufs, sc_tp = -70.0, -99.0
        if s_file.exists() and s_file.stat().st_size > 0:
            try:
                import soundfile as sf
                s_arr, _ = sf.read(str(s_file), dtype="float32")
                if s_arr.ndim > 1:
                    s_arr = s_arr.mean(axis=1)
                if len(s_arr) > 0:
                    s_rms = float(np.sqrt(np.mean(s_arr ** 2)))
                    s_peak = float(np.max(np.abs(s_arr)))
                    sc_lufs = round(20.0 * np.log10(max(1e-9, s_rms)) - 0.691, 2)
                    sc_tp = round(20.0 * np.log10(max(1e-9, s_peak)), 2)
            except Exception:
                pass

        m_lufs, m_tp = -70.0, -99.0
        if master_data is not None and len(master_data) > 0 and master_sr > 0:
            start_samp = int(max(0.0, start_t) * master_sr)
            end_samp = int(min(len(master_data), (start_t + max(0.01, dur_t)) * master_sr))
            if end_samp > start_samp:
                seg = master_data[start_samp:end_samp]
                seg_rms = float(np.sqrt(np.mean(seg ** 2)))
                seg_peak = float(np.max(np.abs(seg)))
                m_lufs = round(20.0 * np.log10(max(1e-9, seg_rms)) - 0.691, 2)
                m_tp = round(20.0 * np.log10(max(1e-9, seg_peak)), 2)

        sm["lufs"] = sc_lufs
        sm["true_peak_db"] = sc_tp
        sm["mastered_lufs"] = m_lufs
        sm["mastered_true_peak_db"] = m_tp
        sm["word_count"] = words_map.get(sm["id"], 0)

    artifact_flags = measure_wav_artifacts(master_narration_path)
    unverified_applied = get_unverified_pronunciations_applied(scenes)
    total_pad = sum(sm.get("pad_before", 0.0) + sm.get("pad_after", 0.0) for sm in scene_metrics)
    avg_pad = total_pad / max(1, len(scene_metrics))
    quality_block = compute_voice_quality_index(
        consistency_metrics=scene_consistency_map,
        reference_f0_hz=reference_f0_hz,
        scenes_info=scene_metrics,
        total_duration_sec=final_duration_sec,
        pad_per_scene_sec=round(avg_pad, 2),
        artifact_flags=artifact_flags,
        unverified_pronunciations=unverified_applied,
    )
    return quality_block


def save_voice_reports_and_manifest(
    run_dir: Path,
    manifest: dict[str, Any],
    audio_dir: Path,
    engine_name: str,
    voice_cfg: dict[str, Any],
    final_duration_sec: float,
    rtf: float,
    total_model_load_time: float,
    total_synthesis_time: float,
    total_retries: int,
    master_stats: dict[str, Any],
    quality_block: dict[str, Any],
    perf_block: dict[str, Any],
    scene_consistency_map: dict[str, Any],
    reference_f0_hz: float,
    scenes: list[dict[str, Any]],
    scene_metrics: list[dict[str, Any]],
    logger_instance: logging.Logger,
) -> list[str]:
    """Generates voice_report.json, updates manifest.json with voice stage outputs and metrics."""
    from src.utils.manifest import update_stage_status

    model_path = voice_cfg.get("model_path", "models/Ming-3.0-tts-0.5b")
    voice = voice_cfg.get("voice", "NP_lemi")
    task = voice_cfg.get("task", "TTS")
    chunk_mode = voice_cfg.get("chunk_mode", "scene").lower().strip()
    device = voice_cfg.get("device", "cuda:0")
    dtype = voice_cfg.get("dtype", "bfloat16")
    disclose_voice = bool(voice_cfg.get("disclose_synthetic_voice", True))

    speaker_consistency_payload: dict[str, Any] = {
        "reference_wav": str(voice_cfg.get("reference_wav", "config/voice/reference.wav")),
        "similarity_threshold": float(voice_cfg.get("similarity_threshold", 0.72)),
        "f0_tolerance_pct": float(voice_cfg.get("f0_tolerance_pct", 0.15)),
        "n_candidates": int(voice_cfg.get("n_candidates", 1)),
        "f0_anchor": str(voice_cfg.get("f0_anchor", "running_median")).strip().lower(),
        "padding_policy": str(voice_cfg.get("padding_policy", "fixed")).strip().lower(),
        "ranker_weights": voice_cfg.get("ranker_weights", {"cosine": 1.0, "f0": 0.6, "duration": 0.2, "artifacts": 0.2}),
        "base_seed": int(voice_cfg.get("base_seed", 1895)),
        "metrics": scene_consistency_map,
    }
    if reference_f0_hz > 0.0:
        speaker_consistency_payload["reference_f0_hz"] = reference_f0_hz

    unverified_applied = get_unverified_pronunciations_applied(scenes)
    pending_proper_nouns = extract_pending_proper_nouns(scenes)

    voice_report = {
        "engine": engine_name, "model": model_path, "voice": voice, "task": task, "chunk_mode": chunk_mode,
        "device": device, "dtype": dtype, "disclose_synthetic_voice": disclose_voice,
        "model_load_time_sec": round(total_model_load_time, 2), "synthesis_wall_time_sec": round(total_synthesis_time, 2),
        "total_audio_duration_sec": final_duration_sec, "real_time_factor": rtf, "retries": total_retries,
        "loudness_after_lufs": master_stats.get("after_lufs"), "true_peak_after_db": master_stats.get("after_true_peak"),
        "speaker_consistency": speaker_consistency_payload, "loudnorm": master_stats, "scenes": scene_metrics,
        "unverified_pronunciations_applied": unverified_applied, "pending_proper_nouns": pending_proper_nouns,
        "quality": quality_block, "perf": perf_block,
    }
    (audio_dir / "voice_report.json").write_text(json.dumps(voice_report, indent=2), encoding="utf-8")

    output_files = ["audio/narration.wav", "audio/scene_durations.json", "audio/voice_report.json"]
    for s in scenes:
        output_files.append(f"audio/scenes/{s['id']}.wav")

    metrics = {
        "engine": engine_name, "model": model_path, "voice": voice, "total_duration_sec": final_duration_sec,
        "real_time_factor": rtf, "model_load_time_sec": round(total_model_load_time, 2), "retries": total_retries,
        "disclose_synthetic_voice": disclose_voice, "loudnorm_mode": master_stats.get("loudnorm_mode"),
        "loudness_after_lufs": master_stats.get("after_lufs"), "true_peak_after_db": master_stats.get("after_true_peak"),
        "quality": quality_block, "perf": perf_block, "warnings": [],
    }
    if master_stats.get("fallback_used"):
        metrics["warnings"].append("Loudnorm fell back to -18 LUFS to avoid dynamic compression")

    update_stage_status(manifest, "voice", "done", output_files=output_files, metrics=metrics)
    logger_instance.info(
        f"Voice Agent completed: {final_duration_sec:.2f}s audio synthesized at RTF={rtf}. "
        f"Loudness: {master_stats['after_lufs']} LUFS, True Peak: {master_stats['after_true_peak']} dBFS"
    )
    return output_files


def execute_mastering_and_qc(
    scenes: list[dict[str, Any]],
    scenes_dir: Path,
    audio_dir: Path,
    voice_cfg: dict[str, Any],
    padding_policy: str,
    pad_before: float,
    pad_after: float,
    tot_synth_t: float,
    tot_load_t: float,
    assembly_t: float,
    stage_breakdown: dict[str, float],
    scene_consistency_map: dict[str, Any],
    reference_f0_hz: float,
    logger_instance: logging.Logger,
) -> tuple[float, float, dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Masters audio, slices 16k tracks, evaluates quality metrics and performance blocks."""
    target_lufs = float(voice_cfg.get("target_lufs", -16.0))
    limiter_ceiling_dbfs = float(voice_cfg.get("limiter_ceiling_dbfs", -1.5))
    output_sample_rate = int(voice_cfg.get("output_sample_rate", 48000))
    highpass_hz = float(voice_cfg.get("highpass_hz", 80.0))
    compressor = bool(voice_cfg.get("compressor", True))
    limiter = bool(voice_cfg.get("limiter", True))
    loudness_strategy = str(voice_cfg.get("loudness_strategy", "linear_strict")).strip().lower()

    master_path, master_stats, mastering_t, final_dur, total_master_samples, master_sr = master_narration_audio(
        scenes, scenes_dir, audio_dir, target_lufs, limiter_ceiling_dbfs, output_sample_rate, highpass_hz, compressor, limiter, loudness_strategy, logger_instance
    )

    all_durations, scene_metrics = compute_scene_durations_and_16k(
        scenes, scenes_dir, audio_dir, master_path, total_master_samples, master_sr, padding_policy, pad_before, pad_after, logger_instance
    )

    rtf = round(tot_synth_t / final_dur, 2) if final_dur > 0 else 0.0
    quality_block = measure_scene_metrics_and_vqi(
        scenes, scene_metrics, all_durations, master_path, audio_dir, final_dur, scene_consistency_map, reference_f0_hz
    )
    pure_synth_t = max(0.0, tot_synth_t - tot_load_t)
    perf_block = {
        "model_load_time_sec": round(tot_load_t, 2), "synthesis_wall_time_sec": round(pure_synth_t, 2),
        "assembly_time_sec": round(assembly_t, 2), "mastering_time_sec": round(mastering_t, 2),
        "total_wall_time_sec": round(tot_load_t + pure_synth_t + assembly_t + mastering_t, 2),
        "real_time_factor": rtf, "stage_breakdown_sec": stage_breakdown,
    }
    return final_dur, rtf, master_stats, quality_block, perf_block, scene_metrics


def _validate_voice_report_gates(run_dir: Path, voice_cfg: dict[str, Any]) -> tuple[bool, str | None]:
    """Validates speaker consistency and pronunciation verification gates."""
    rep_path = run_dir / "audio" / "voice_report.json"
    if not rep_path.exists():
        return True, None

    try:
        rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
        spk_data = rep_data.get("speaker_consistency", {})
        threshold = float(spk_data.get("similarity_threshold", 0.72))
        tol_pct = float(spk_data.get("f0_tolerance_pct", 0.15))
        metrics_map = spk_data.get("metrics", {})

        for item_id, m in metrics_map.items():
            if m.get("cached"):
                continue
            sim = float(m.get("cosine_sim", 1.0))
            f0 = float(m.get("f0_median_hz", 0.0))
            if sim < threshold:
                return False, f"Speaker consistency gate failed for item '{item_id}': similarity {sim:.4f} < threshold {threshold:.4f}"
            target_f0 = float(m.get("target_f0_hz") or spk_data.get("reference_f0_hz", 0.0))
            if target_f0 > 0.0 and f0 > 0.0:
                diff = abs(f0 - target_f0) / target_f0
                if diff > tol_pct:
                    return False, f"Speaker pitch gate failed for item '{item_id}': F0 {f0:.1f}Hz differs from reference {target_f0:.1f}Hz by {diff*100:.1f}% > {tol_pct*100:.1f}%"
            elif not m.get("passes_gate", True):
                return False, f"Speaker consistency gate failed for item '{item_id}': failed gate checks"

        allow_unverified = bool(voice_cfg.get("allow_unverified_pronunciations", False))
        unverified_applied = rep_data.get("unverified_pronunciations_applied", [])
        if unverified_applied and not allow_unverified:
            unverified_words = [item.get("word") for item in unverified_applied]
            return False, f"Unverified pronunciation gate failed: unverified entries applied {unverified_words}. All applied pronunciations must have verified: true in config/pronunciations.yaml or allow_unverified_pronunciations enabled in pipeline config."
    except Exception as exc:
        return False, f"Failed to validate speaker consistency or pronunciation gate: {exc}"

    return True, None
