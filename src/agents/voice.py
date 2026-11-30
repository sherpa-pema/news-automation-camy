"""Voice Agent implementation.

Synthesizes natural broadcast speech from script.json using an open-source TTS
engine (Ming-3.0-tts-0.5b via isolated worker, or FakeTTS for tests).
Masters the master narration to broadcast loudness (-16 LUFS / -1.5 dB True Peak).
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import shutil
import sys
from typing import Any
import yaml

from src.agents.base import BaseAgent
from src.utils.logging import setup_logger
from src.utils.manifest import load_manifest, save_manifest
from src.utils.text_normalizer import (
    get_unverified_pronunciations_applied as get_unverified_pronunciations_applied,
    load_pronunciations as load_pronunciations,
    load_pronunciations_with_metadata as load_pronunciations_with_metadata,
    split_into_sentences as split_into_sentences,
)
from src.utils.tts import (
    FakeTTS as FakeTTS,
    MingEngine as MingEngine,
    get_tts_engine as get_tts_engine,
    unload_tts_daemon,
)
from src.utils.voice_pipeline import (
    _compute_scene_cache_key as _compute_scene_cache_key,
    assemble_all_scenes,
    check_audio_silence_gaps as check_audio_silence_gaps,
    clean_narration_text as clean_narration_text,
    compute_scene_durations_and_16k,
    execute_mastering_and_qc,
    extract_engine_settings,
    extract_pending_proper_nouns as extract_pending_proper_nouns,
    master_narration_audio,
    measure_scene_metrics_and_vqi,
    prepare_scene_audio_plan,
    save_voice_reports_and_manifest,
    synthesize_chunk_items,
    validate_voice_outputs,
    verify_voice_provenance_gate,
)

__all__ = [
    "FakeTTS",
    "MingEngine",
    "VoiceAgent",
    "_compute_scene_cache_key",
    "check_audio_silence_gaps",
    "clean_narration_text",
    "extract_pending_proper_nouns",
    "get_tts_engine",
    "get_unverified_pronunciations_applied",
    "load_pronunciations",
    "load_pronunciations_with_metadata",
    "split_into_sentences",
]


class VoiceAgent(BaseAgent):
    """Voice Agent synthesizes broadcast speech from script.json narration."""

    def __init__(self, run_dir: Path | str, config: dict[str, Any] | None = None) -> None:
        super().__init__(Path(run_dir), config=config)
        self.logger = setup_logger("VoiceAgent", log_file=self.run_dir / "run.log")

    @property
    def name(self) -> str:
        return "voice"

    @property
    def schema_contract_path(self) -> str | None:
        return None

    def _get_voice_stage_config(self) -> dict[str, Any]:
        """Extracts the voice stage configuration block from the pipeline config."""
        cfg = self.config
        if not cfg:
            cfg_path = Path("config/pipeline.yaml")
            if cfg_path.exists():
                try:
                    with open(cfg_path, "r", encoding="utf-8") as f:
                        cfg = yaml.safe_load(f) or {}
                except Exception:
                    cfg = {}
        stages = cfg.get("stages", [])
        if isinstance(stages, dict):
            return stages.get("voice", {})
        return next((s for s in stages if isinstance(s, dict) and s.get("id") == "voice"), {})

    def run(
        self,
        manifest: dict[str, Any],
        only_scene: str | None = None,
        engine_override: str | None = None,
        dry_run: bool = False,
    ) -> list[str]:
        """Synthesizes broadcast speech from script.json narration."""
        self.logger.info(f"Starting Voice Agent run in {self.run_dir}...")
        voice_cfg = self._get_voice_stage_config()
        engine_name = "fake" if dry_run else (engine_override or voice_cfg.get("engine", "ming"))

        script_path = self.run_dir / "script" / "script.json"
        if not script_path.exists():
            raise FileNotFoundError(f"Missing required script file: {script_path}")
        script_data = json.loads(script_path.read_text(encoding="utf-8"))
        verify_voice_provenance_gate(self.run_dir, script_path, script_data)

        scenes = script_data.get("scenes", [])
        if not scenes:
            raise ValueError("script.json contains no scenes to synthesize")

        target_scenes = [s for s in scenes if s["id"] == only_scene] if only_scene else scenes
        if not target_scenes:
            raise ValueError(f"Specified scene '{only_scene}' not found in script.json")

        audio_dir = self.run_dir / "audio"
        scenes_dir, temp_sentences_dir = audio_dir / "scenes", audio_dir / "temp_sentences"
        audio_dir.mkdir(parents=True, exist_ok=True)
        scenes_dir.mkdir(parents=True, exist_ok=True)
        temp_sentences_dir.mkdir(parents=True, exist_ok=True)

        engine_settings, ref_sha, ref_txt_sha = extract_engine_settings(voice_cfg, engine_name)
        pronunciations = load_pronunciations()
        persistent_dir = Path("data/cache/voice")

        all_items, scene_items_map, scene_cache_keys, cached_scenes, scene_consistency_map, reference_f0_hz, items_to_synth = prepare_scene_audio_plan(
            target_scenes, pronunciations, engine_name, engine_settings, ref_sha, ref_txt_sha, voice_cfg, only_scene,
            scenes_dir, temp_sentences_dir, manifest, persistent_dir, self.logger
        )

        tts_engine = get_tts_engine(engine_name, voice_cfg)
        batching = int(voice_cfg.get("batching", 0) or 0)
        chunk_mode = voice_cfg.get("chunk_mode", "scene").lower().strip()

        tot_synth_t, tot_load_t, stage_breakdown, ref_f0_new, tot_retries, new_cons = synthesize_chunk_items(
            items_to_synth, tts_engine, engine_settings, batching, chunk_mode, cached_scenes, len(all_items), len(target_scenes), self.run_dir, self.logger
        )
        if ref_f0_new > 0.0:
            reference_f0_hz = ref_f0_new
        scene_consistency_map.update(new_cons)

        assembly_t = assemble_all_scenes(
            target_scenes, scenes_dir, audio_dir, scene_items_map, cached_scenes, scene_cache_keys, scene_consistency_map,
            reference_f0_hz, voice_cfg, persistent_dir, manifest, self.run_dir, self.logger
        )
        shutil.rmtree(temp_sentences_dir, ignore_errors=True)

        final_dur, rtf, master_stats, quality_block, perf_block, scene_metrics = execute_mastering_and_qc(
            scenes, scenes_dir, audio_dir, voice_cfg, str(voice_cfg.get("padding_policy", "fixed")).strip().lower(),
            float(voice_cfg.get("pad_before", 0.4)), float(voice_cfg.get("pad_after", 0.6)),
            tot_synth_t, tot_load_t, assembly_t, stage_breakdown, scene_consistency_map, reference_f0_hz, self.logger
        )

        output_files = save_voice_reports_and_manifest(
            self.run_dir, manifest, audio_dir, engine_name, voice_cfg, final_dur, rtf, tot_load_t, tot_synth_t, tot_retries,
            master_stats, quality_block, perf_block, scene_consistency_map, reference_f0_hz, scenes, scene_metrics, self.logger
        )

        daemon_url = voice_cfg.get("daemon_url", "http://127.0.0.1:8766")
        if daemon_url and engine_name == "ming":
            try:
                if unload_tts_daemon(daemon_url=daemon_url):
                    self.logger.info("TTS daemon VRAM unloaded successfully.")
            except Exception as e:
                self.logger.warning(f"Could not unload TTS daemon: {e}")

        return output_files

    def validate(self, output_files: list[str]) -> tuple[bool, str | None]:
        """Validates all voice outputs against acoustic and duration requirements."""
        base_valid, base_err = super().validate(output_files)
        if not base_valid:
            return False, base_err
        return validate_voice_outputs(self.run_dir, output_files, self._get_voice_stage_config())

    def prewarm_intro_cache(self, engine_override: str | None = None, dry_run: bool = False) -> list[str]:
        """Pre-synthesizes and caches intro voice audio for all canonical categories into data/cache/voice/."""
        import tempfile
        from src.utils.category_intro import DEFAULT_CATEGORY_INTROS, resolve_category_intro

        prewarmed: list[str] = []
        for cat_key in DEFAULT_CATEGORY_INTROS:
            intro_data = resolve_category_intro(cat_key)
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_run = Path(tmp_dir)
                (tmp_run / "script").mkdir(parents=True, exist_ok=True)
                dummy_script = {
                    "language": "English", "origin": "fixture", "date": "2026-11-21",
                    "scenes": [{"id": "intro", "type": "intro", "headline": intro_data["headline"], "narration": intro_data["narration"], "category": cat_key, "sensitive": False, "source": "Nepal News Desk", "source_urls": [], "visual_keywords": intro_data["visual_keywords"], "evidence": []}],
                }
                (tmp_run / "script" / "script.json").write_text(json.dumps(dummy_script), encoding="utf-8")
                dummy_manifest = {"run_id": f"prewarm_{cat_key}", "date": "2026-11-21", "status": "running", "selected_categories": [cat_key], "stages": {"voice": {"status": "pending"}}}
                tmp_agent = VoiceAgent(run_dir=tmp_run, config=self.config)
                try:
                    tmp_agent.run(dummy_manifest, engine_override=engine_override, dry_run=dry_run)
                    prewarmed.append(cat_key)
                finally:
                    for h in list(tmp_agent.logger.handlers):
                        if isinstance(h, logging.FileHandler):
                            h.close()
                            tmp_agent.logger.removeHandler(h)
        return prewarmed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Nepal News Bot Voice Agent")
    parser.add_argument("--date", default="2026-11-06", help="Date of run in YYYY-MM-DD")
    parser.add_argument("--dry-run", action="store_true", help="Run with FakeTTS engine")
    parser.add_argument("--engine", default=None, help="TTS engine override (e.g. fake, ming)")
    parser.add_argument("--scene", default=None, help="Re-synthesize only a single scene")
    parser.add_argument("--prewarm-intros", action="store_true", help="Pre-synthesize and cache intro voice audio for all canonical categories")
    args = parser.parse_args()

    run_dir = Path("data/runs") / args.date
    manifest_path = run_dir / "manifest.json"
    run_dir.mkdir(parents=True, exist_ok=True)

    pipeline_cfg_path = Path("config/pipeline.yaml")
    pipeline_cfg = {}
    if pipeline_cfg_path.exists():
        with open(pipeline_cfg_path, "r", encoding="utf-8") as f:
            pipeline_cfg = yaml.safe_load(f) or {}

    if manifest_path.exists():
        manifest = load_manifest(manifest_path)
    else:
        from src.utils.manifest import create_initial_manifest
        manifest = create_initial_manifest(f"run_{args.date}", args.date, pipeline_cfg)

    agent = VoiceAgent(run_dir=run_dir, config=pipeline_cfg)
    if args.prewarm_intros:
        cats = agent.prewarm_intro_cache(engine_override=args.engine, dry_run=args.dry_run)
        print(f"SUCCESS: Pre-warmed intro voice cache for {len(cats)} categories: {cats}")
        return

    output_files = agent.run(manifest, only_scene=args.scene, engine_override=args.engine, dry_run=args.dry_run)
    is_valid, err = agent.validate(output_files)
    if not is_valid:
        print(f"ERROR: Voice Agent validation failed: {err}", file=sys.stderr)
        save_manifest(manifest, manifest_path)
        sys.exit(1)

    save_manifest(manifest, manifest_path)
    print(f"SUCCESS: Voice Agent finished successfully. Output files: {output_files}")


if __name__ == "__main__":
    main()
