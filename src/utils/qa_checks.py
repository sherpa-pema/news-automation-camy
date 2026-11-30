"""Modular QA Check Battery and Registry.

Evaluates video streams, audio loudness, black/freeze frames, overlays, captions,
and publish metadata using isolated, single-purpose check functions.
Zero imports from src.agents.*.
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
import logging
from pathlib import Path
import re
import struct
import subprocess
from typing import Any

from PIL import Image, ImageStat

from src.utils.approval_gate import (
    compute_validator_fingerprint,
    extract_script_validation_fingerprint,
)
from src.utils.overlay_plan import STOCK_SOURCES, validate_layout
from src.utils.timeline import audit_captions

logger = logging.getLogger("qa_checks")


@dataclass
class QACheckResult:
    """Individual QA check result container."""
    name: str
    passed: bool
    severity: str = "error"  # "error" or "warning"
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    recommended_redo: str | None = None

    def to_report_dict(self) -> dict[str, Any]:
        """Converts to qa_report.schema.json format."""
        return {
            "name": self.name,
            "passed": self.passed,
            "detail": self.message,
        }


def probe_file(file_path: Path) -> dict[str, Any]:
    """Inspects media file container and stream properties using ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {file_path}: {res.stderr}")
    return json.loads(res.stdout)


def check_faststart(mp4_path: Path) -> bool:
    """Verifies that moov atom precedes mdat atom in MP4 file for web streaming."""
    try:
        with open(mp4_path, "rb") as f:
            moov_pos = -1
            mdat_pos = -1
            offset = 0
            file_size = mp4_path.stat().st_size
            while offset < file_size:
                f.seek(offset)
                header = f.read(8)
                if len(header) < 8:
                    break
                size, box_type = struct.unpack(">I4s", header)
                box_name = box_type.decode("latin1", errors="ignore")
                if box_name == "moov" and moov_pos == -1:
                    moov_pos = offset
                elif box_name == "mdat" and mdat_pos == -1:
                    mdat_pos = offset
                if moov_pos != -1 and mdat_pos != -1:
                    break
                if size == 1:
                    ext = f.read(8)
                    if len(ext) < 8:
                        break
                    ext_size = struct.unpack(">Q", ext)[0]
                    offset += ext_size
                elif size == 0:
                    break
                else:
                    offset += size
            if moov_pos != -1 and mdat_pos != -1:
                return moov_pos < mdat_pos
            return True
    except Exception:
        return True


def check_provenance(run_dir: Path, script_file: Path, s_data: dict[str, Any]) -> QACheckResult:
    """Check 1: Provenance and approval fingerprint verification."""
    provenance_passed = True
    prov_detail = "Script origin editor, approval SHA-256 and validator fingerprint match."
    try:
        if s_data.get("origin") != "fixture":
            app_file = run_dir / "script" / "approval.json"
            if not app_file.exists():
                provenance_passed = False
                prov_detail = "Missing approval.json for editor script"
            else:
                with open(app_file, "r", encoding="utf-8") as af:
                    app_data = json.load(af)
                cur_h = hashlib.sha256(script_file.read_bytes()).hexdigest()
                if app_data.get("script_sha256") != cur_h:
                    provenance_passed = False
                    prov_detail = f"Script SHA-256 mismatch (approval: {app_data.get('script_sha256')[:8]}, current: {cur_h[:8]})"
                cur_fp = extract_script_validation_fingerprint(compute_validator_fingerprint())
                app_fp = extract_script_validation_fingerprint(app_data.get("validator_fingerprint"))
                if app_fp != cur_fp:
                    provenance_passed = False
                    prov_detail = "Validator fingerprint mismatch between approval and environment"
    except Exception as e:
        provenance_passed = False
        prov_detail = f"Provenance check exception: {e}"

    return QACheckResult(
        name="provenance",
        passed=provenance_passed,
        message=prov_detail,
        recommended_redo="editor" if not provenance_passed else None,
    )


def _parse_fr(fr_str: str) -> float:
    if not fr_str:
        return 0.0
    if "/" in fr_str:
        parts = fr_str.split("/")
        if len(parts) == 2:
            try:
                den = float(parts[1])
                return float(parts[0]) / den if den > 0 else 0.0
            except (ValueError, TypeError):
                return 0.0
    try:
        return float(fr_str)
    except (ValueError, TypeError):
        return 0.0


def _resolve_expected_video_spec(render_plan_file: Path, media_file: Path) -> tuple[int, int, int]:
    expected_w, expected_h, expected_fps = 1920, 1080, 30
    if render_plan_file.exists():
        try:
            with open(render_plan_file, "r", encoding="utf-8") as rpf:
                rp_json = json.load(rpf)
            rp_res = rp_json.get("resolution")
            if rp_res and isinstance(rp_res, str) and "x" in rp_res:
                p = [int(x) for x in rp_res.split("x")]
                expected_w, expected_h = p[0], p[1]
            expected_fps = int(rp_json.get("fps", 30))
        except Exception:
            pass
    elif media_file.exists():
        try:
            with open(media_file, "r", encoding="utf-8") as mf:
                m_json = json.load(mf)
            m_res = m_json.get("resolution")
            if m_res and isinstance(m_res, (list, tuple)) and len(m_res) >= 2:
                expected_w, expected_h = int(m_res[0]), int(m_res[1])
        except Exception:
            pass
    return expected_w, expected_h, expected_fps


def check_stream_metadata(
    final_mp4: Path,
    narration_wav: Path,
    render_plan_file: Path,
    media_file: Path,
    metrics: dict[str, Any],
) -> tuple[QACheckResult, list[Any], list[Any]]:
    """Check 2: Final MP4 stream metadata, codecs, resolution, FPS, and duration sync."""
    expected_w, expected_h, expected_fps = _resolve_expected_video_spec(render_plan_file, media_file)
    stream_passed = True
    stream_details: list[str] = []
    v_streams: list[Any] = []
    a_streams: list[Any] = []

    try:
        probe_vid = probe_file(final_mp4)
        probe_aud = probe_file(narration_wav)

        v_streams = [s for s in probe_vid.get("streams", []) if s.get("codec_type") == "video"]
        a_streams = [s for s in probe_vid.get("streams", []) if s.get("codec_type") == "audio"]

        if not v_streams:
            stream_passed = False
            stream_details.append("No video stream found in final.mp4")
        else:
            vs = v_streams[0]
            codec_v = vs.get("codec_name")
            w, h = int(vs.get("width", 0)), int(vs.get("height", 0))
            pix_fmt = vs.get("pix_fmt")
            avg_fr = vs.get("avg_frame_rate", "")
            r_fr = vs.get("r_frame_rate", "")
            v_bitrate = int(vs.get("bit_rate") or probe_vid.get("format", {}).get("bit_rate") or 0)

            if codec_v != "h264":
                stream_passed = False
                stream_details.append(f"Expected H.264 video, got {codec_v}")
            if w != expected_w or h != expected_h:
                stream_passed = False
                stream_details.append(f"Expected {expected_w}x{expected_h} resolution, got {w}x{h}")
            if pix_fmt != "yuv420p":
                stream_passed = False
                stream_details.append(f"Expected yuv420p pixel format, got {pix_fmt}")

            fps_nominal_ok = (r_fr == f"{expected_fps}/1")
            fps_avg_val = _parse_fr(avg_fr)
            fps_avg_ok = (avg_fr == f"{expected_fps}/1") or (abs(fps_avg_val - expected_fps) <= 0.05)
            if not (fps_nominal_ok and fps_avg_ok):
                stream_passed = False
                stream_details.append(f"Expected constant {expected_fps}/1 frame rate, got r_fr='{r_fr}', avg_fr='{avg_fr}'")
            if v_bitrate <= 0:
                stream_passed = False
                stream_details.append(f"Expected non-zero video bitrate, got {v_bitrate}")

        if not a_streams:
            stream_passed = False
            stream_details.append("No audio stream found in final.mp4")
        else:
            as_ = a_streams[0]
            codec_a = as_.get("codec_name")
            ar = int(as_.get("sample_rate", 0))
            ch = int(as_.get("channels", 0))
            if codec_a != "aac":
                stream_passed = False
                stream_details.append(f"Expected AAC audio, got {codec_a}")
            if ar != 48000:
                stream_passed = False
                stream_details.append(f"Expected 48000 Hz sample rate, got {ar}")
            if ch != 2:
                stream_passed = False
                stream_details.append(f"Expected 2 audio channels (stereo), got {ch}")

        v_dur = float(v_streams[0].get("duration") or probe_vid.get("format", {}).get("duration", 0.0)) if v_streams else 0.0
        a_dur = float(a_streams[0].get("duration") or probe_vid.get("format", {}).get("duration", 0.0)) if a_streams else 0.0
        aud_dur = float(probe_aud.get("format", {}).get("duration", 0.0))

        av_diff_ms = abs(v_dur - a_dur) * 1000.0
        narration_diff_ms = abs(v_dur - aud_dur) * 1000.0

        metrics["video_duration_sec"] = round(v_dur, 3)
        metrics["audio_duration_sec"] = round(a_dur, 3)
        metrics["duration_diff_ms"] = round(av_diff_ms, 1)

        if av_diff_ms > 50.0:
            stream_passed = False
            stream_details.append(f"A/V stream duration mismatch in final.mp4: video {v_dur:.3f}s vs audio {a_dur:.3f}s (diff: {av_diff_ms:.1f}ms > 50ms limit)")
        elif narration_diff_ms > 50.0:
            stream_passed = False
            stream_details.append(f"Duration mismatch: video {v_dur:.3f}s vs narration {aud_dur:.3f}s (diff: {narration_diff_ms:.1f}ms > 50ms limit)")
        else:
            stream_details.append(f"Duration sync within 50ms (diff: {av_diff_ms:.1f}ms, video: {v_dur:.3f}s, audio: {a_dur:.3f}s)")

        if not check_faststart(final_mp4):
            stream_passed = False
            stream_details.append("MP4 missing +faststart (moov atom does not precede mdat atom)")

    except Exception as e:
        stream_passed = False
        stream_details.append(f"Stream inspection error: {e}")

    result = QACheckResult(
        name="final_mp4_streams",
        passed=stream_passed,
        message="; ".join(stream_details) if stream_details else "All stream checks passed",
        recommended_redo="render" if not stream_passed else None,
    )
    return result, v_streams, a_streams


def run_signal_analysis(final_mp4: Path, a_streams: list[Any]) -> tuple[str, str | None]:
    """Runs single-pass ffmpeg analysis for EBU R128 loudness, blackdetect, and freezedetect."""
    qa_cmd = [
        "ffmpeg", "-nostats", "-i", str(final_mp4),
        "-vf", "blackdetect=d=0.5:pic_th=0.98,freezedetect=n=0.003:d=3.0",
    ]
    if a_streams:
        qa_cmd.extend(["-af", "ebur128=peak=true"])
    qa_cmd.extend(["-f", "null", "-"])

    try:
        qa_res = subprocess.run(qa_cmd, capture_output=True, text=True)
        return qa_res.stderr or "", None
    except Exception as e:
        return "", f"QA single-pass signal analysis failed to execute: {e}"


def check_loudness(
    qa_res_stderr: str,
    voice_report_file: Path,
    metrics: dict[str, Any],
) -> tuple[QACheckResult, list[str]]:
    """Check 3: Audio loudness compliance (EBU R128 target and true-peak)."""
    warnings: list[str] = []
    loudness_passed = True
    loudness_detail = ""
    try:
        m_i = re.search(r"Integrated loudness:\s+I:\s+([-\d.]+|-\s*inf|\+?\w+)\s+LUFS", qa_res_stderr)
        m_tp = re.search(r"True peak:\s+Peak:\s+([-\d.]+|-\s*inf|\+?\w+)\s+dBFS", qa_res_stderr)

        if m_i and m_tp:
            val_i = m_i.group(1).strip()
            val_tp = m_tp.group(1).strip()
            meas_lufs = -70.0 if "inf" in val_i else float(val_i)
            meas_tp = -99.0 if "inf" in val_tp else float(val_tp)
            metrics["integrated_loudness_lufs"] = meas_lufs
            metrics["true_peak_db"] = meas_tp

            if voice_report_file.exists():
                target_lufs = -18.0
                try:
                    with open(voice_report_file, "r", encoding="utf-8") as vf:
                        v_rep = json.load(vf)
                    target_lufs = float(v_rep.get("loudness_after_lufs", -18.0))
                except Exception:
                    pass

                lufs_diff = abs(meas_lufs - target_lufs)
                if lufs_diff > 1.5:
                    loudness_passed = False
                    loudness_detail = f"Integrated loudness {meas_lufs:.1f} LUFS exceeds target {target_lufs:.1f} by {lufs_diff:.1f} LU (> 1.5 LU limit)"
                elif meas_tp > -1.0:
                    loudness_passed = False
                    loudness_detail = f"True peak {meas_tp:.1f} dBTP exceeds ceiling -1.0 dBTP"
                else:
                    loudness_detail = f"Integrated loudness {meas_lufs:.1f} LUFS (target: {target_lufs:.1f}), True peak {meas_tp:.1f} dBTP (<= -1.0 dBTP)"
            else:
                warnings.append("Voice report audio/voice_report.json missing; skipped loudness target comparison")
                if meas_tp > -1.0:
                    loudness_passed = False
                    loudness_detail = f"True peak {meas_tp:.1f} dBTP exceeds ceiling -1.0 dBTP (voice_report.json missing)"
                else:
                    loudness_passed = True
                    loudness_detail = f"Measured {meas_lufs:.1f} LUFS, True peak {meas_tp:.1f} dBTP (skipped target check: missing voice_report.json)"
        else:
            loudness_passed = False
            loudness_detail = "Failed to parse EBU R128 loudness metrics from ffmpeg output"
    except Exception as e:
        loudness_passed = False
        loudness_detail = f"Loudness inspection error: {e}"

    voice_was_ok = False
    if not loudness_passed and voice_report_file.exists():
        try:
            with open(voice_report_file, "r", encoding="utf-8") as vf:
                v_rep = json.load(vf)
            v_lufs = float(v_rep.get("loudness_after_lufs", -99.0))
            v_target = float(v_rep.get("loudnorm", {}).get("target_lufs", v_rep.get("target_lufs", -16.0)))
            if abs(v_lufs - v_target) <= 1.5:
                voice_was_ok = True
        except Exception:
            pass

    return QACheckResult(
        name="loudness",
        passed=loudness_passed,
        message=loudness_detail,
        recommended_redo=("render" if voice_was_ok else "voice") if not loudness_passed else None,
    ), warnings


def check_blackdetect(qa_res_stderr: str, metrics: dict[str, Any]) -> QACheckResult:
    """Check 4: Detection of unintended black frame segments."""
    black_passed = True
    black_detail = ""
    try:
        black_hits = re.findall(r"black_start:([-\d.]+)\s+black_end:([-\d.]+)\s+black_duration:([-\d.]+)", qa_res_stderr)
        violating_black = []
        vid_end = metrics.get("video_duration_sec", 120.0)

        for b_start_s, b_end_s, b_dur_s in black_hits:
            b_start = float(b_start_s)
            b_end = float(b_end_s)
            b_dur = float(b_dur_s)
            if (b_start > 0.5 and b_end < (vid_end - 0.5)) or b_dur > 1.0:
                violating_black.append((b_start, b_end, b_dur))

        if violating_black:
            black_passed = False
            black_detail = f"Detected unexpected black stretches: {violating_black}"
        else:
            black_detail = f"No unintended black segments > 0.5s detected ({len(black_hits)} intentional cuts/boundaries)"
    except Exception as e:
        black_passed = False
        black_detail = f"Blackdetect error: {e}"

    return QACheckResult(
        name="blackdetect",
        passed=black_passed,
        message=black_detail,
        recommended_redo="render" if not black_passed else None,
    )


def check_freezedetect(qa_res_stderr: str, metrics: dict[str, Any]) -> list[str]:
    """Check 5: Freeze detection (reported as advisory warnings)."""
    warnings: list[str] = []
    freeze_events: list[dict[str, float]] = []
    try:
        freeze_starts = re.findall(r"lavfi\.freezedetect\.freeze_start:\s+([-\d.]+)", qa_res_stderr)
        freeze_ends = re.findall(r"lavfi\.freezedetect\.freeze_end:\s+([-\d.]+)", qa_res_stderr)
        freeze_durs = re.findall(r"lavfi\.freezedetect\.freeze_duration:\s+([-\d.]+)", qa_res_stderr)
        vid_dur_val = float(metrics.get("video_duration_sec", 0.0))
        for i, f_start_s in enumerate(freeze_starts):
            f_start = float(f_start_s)
            f_end = float(freeze_ends[i]) if i < len(freeze_ends) else vid_dur_val
            f_dur = float(freeze_durs[i]) if i < len(freeze_durs) else max(0.0, f_end - f_start)
            freeze_events.append({"start": round(f_start, 3), "end": round(f_end, 3), "duration": round(f_dur, 3)})
        if freeze_starts:
            warnings.append(f"Detected {len(freeze_starts)} frozen video stretch(es) > 3.0s (e.g. at {freeze_starts[:3]}s)")
    except Exception:
        pass
    metrics["freeze_events"] = freeze_events
    return warnings


def check_story_lower_thirds(
    render_plan_file: Path,
    script_file: Path,
    channel_config: dict[str, Any],
) -> QACheckResult:
    """Check 6: Story lower thirds, source attribution, and illustrative tags."""
    attr_passed = True
    attr_details: list[str] = []
    try:
        with open(render_plan_file, "r", encoding="utf-8") as pf:
            plan_data = json.load(pf)
        with open(script_file, "r", encoding="utf-8") as sf:
            script_data = json.load(sf)

        plan_scenes = {sc["id"]: sc for sc in plan_data.get("scenes", [])}

        for sc_script in script_data.get("scenes", []):
            sc_id = sc_script["id"]
            if sc_script.get("type") == "story":
                sc_plan = plan_scenes.get(sc_id)
                if not sc_plan:
                    attr_passed = False
                    attr_details.append(f"Scene '{sc_id}' missing in render plan")
                    continue

                lt = sc_plan.get("lower_third")
                if not lt or not lt.get("headline") or not lt.get("source_credit"):
                    attr_passed = False
                    attr_details.append(f"Scene '{sc_id}' lower-third missing headline or source credit")

                script_src = sc_script.get("source") or sc_script.get("sources")
                if script_src and lt:
                    lt_credit = lt.get("source_credit", "")
                    raw_parts = [script_src] if isinstance(script_src, str) else script_src
                    script_outlets = []
                    for p in raw_parts:
                        for sub in re.split(r",|\band\b", p):
                            c = sub.strip().strip(". ,;:")
                            c = re.sub(r"^source:\s*", "", c, flags=re.IGNORECASE).strip()
                            if c:
                                script_outlets.append(c)

                    channel_fallback = channel_config.get("channel_name", "Nepal Daily Briefing")
                    if lt_credit == channel_fallback or "Verified Outlets" in lt_credit:
                        attr_passed = False
                        attr_details.append(f"Scene '{sc_id}' source_credit fell back to channel '{lt_credit}' while script source exists ('{script_src}')")
                    elif script_outlets and not any(outlet.lower() in lt_credit.lower() for outlet in script_outlets):
                        attr_passed = False
                        attr_details.append(f"Scene '{sc_id}' source_credit '{lt_credit}' does not reflect script source '{script_src}'")

                sc_overlays = sc_plan.get("overlays", [])
                FEATURED_ATTR_TYPES = {"lower_third", "quote_card", "stat_callout", "headline_split"}
                if not any(ov.get("type") in FEATURED_ATTR_TYPES for ov in sc_overlays):
                    attr_passed = False
                    attr_details.append(f"Scene '{sc_id}' missing scheduled attribution overlay (lower_third or featured card)")

                if any(s.get("source") in STOCK_SOURCES for s in sc_plan.get("shots", [])):
                    if not any(ov.get("type") == "illustrative_tag" for ov in sc_overlays):
                        attr_passed = False
                        attr_details.append(f"Scene '{sc_id}' uses stock media but lacks illustrative tag")

    except Exception as e:
        attr_passed = False
        attr_details.append(f"Lower-third / attribution check error: {e}")

    return QACheckResult(
        name="story_lower_thirds",
        passed=attr_passed,
        message="; ".join(attr_details) if attr_details else "All story scenes contain lower-third attribution and required illustrative tags",
        recommended_redo="motion" if not attr_passed else None,
    )


def check_overlay_layout(render_plan_file: Path, style_config: dict[str, Any]) -> QACheckResult:
    """Check 7: Overlay layout safe zone compliance."""
    layout_passed = True
    layout_details: list[str] = []
    try:
        with open(render_plan_file, "r", encoding="utf-8") as pf:
            plan_data = json.load(pf)
        layout_details = validate_layout(plan_data, style_config)
        if layout_details:
            layout_passed = False
    except Exception as e:
        layout_passed = False
        layout_details.append(f"Overlay layout check error: {e}")

    return QACheckResult(
        name="overlay_layout",
        passed=layout_passed,
        message="; ".join(layout_details) if layout_details else "All overlays reside strictly within safe zones and clear caption bands",
        recommended_redo="motion" if not layout_passed else None,
    )


def _check_caption_burn_in(
    final_mp4: Path,
    json_caps: list[dict[str, Any]],
    style_config: dict[str, Any],
    manifest: dict[str, Any] | None,
    s_data: dict[str, Any],
    metrics: dict[str, Any],
) -> tuple[bool, str | None]:
    if not (json_caps and final_mp4.exists()):
        return True, None
    cb = style_config.get("layout_rectangles", {}).get("caption_band", {"x": 120, "y": 860, "w": 1680, "h": 160})
    sample_caps = [c for c in json_caps if float(c.get("end", 0)) - float(c.get("start", 0)) >= 0.3][:3] or json_caps[:2]
    burn_variances: list[float] = []

    for sc_cap in sample_caps:
        mid_t = (float(sc_cap.get("start", 0)) + float(sc_cap.get("end", 0))) / 2.0
        cmd_f = ["ffmpeg", "-nostats", "-y", "-ss", f"{mid_t:.3f}", "-i", str(final_mp4), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]
        try:
            p_f = subprocess.run(cmd_f, capture_output=True, check=True)
            if p_f.stdout:
                f_img = Image.open(io.BytesIO(p_f.stdout)).convert("L")
                img_w, img_h = f_img.size
                cx = min(max(0, cb.get("x", 120)), img_w - 1)
                cy = min(max(0, cb.get("y", 860)), img_h - 1)
                cw = min(cb.get("w", 1680), img_w - cx)
                ch = min(cb.get("h", 160), img_h - cy)
                crop_band = f_img.crop((cx, cy, cx + cw, cy + ch))
                st = ImageStat.Stat(crop_band)
                burn_variances.append(st.stddev[0] if st.stddev else 0.0)
        except Exception:
            pass

    if burn_variances:
        avg_var = sum(burn_variances) / len(burn_variances)
        metrics["subtitle_burn_stddev"] = round(avg_var, 2)
        is_fixture = bool(
            (manifest and (manifest.get("run_kind") == "fixture" or manifest.get("origin") == "fixture"))
            or s_data.get("origin") == "fixture"
            or s_data.get("run_kind") == "fixture"
        )
        if avg_var < 0.5 and not is_fixture:
            return False, f"Visual subtitle burn-in check failed: caption band pixel stddev is near-zero ({avg_var:.2f} < 0.5); subtitles failed to burn into final.mp4"
    return True, None


def check_captions(
    run_dir: Path,
    ass_file: Path,
    captions_file: Path,
    caption_audit_file: Path,
    timeline_file: Path,
    final_mp4: Path,
    metrics: dict[str, Any],
    qa_cfg: dict[str, Any],
    style_config: dict[str, Any],
    manifest: dict[str, Any] | None,
    s_data: dict[str, Any],
) -> tuple[QACheckResult, list[str]]:
    """Check 8: Subtitle captions presence, timing, visual burn-in, and sync audit."""
    warnings: list[str] = []
    captions_passed = True
    cap_details: list[str] = []
    json_caps: list[dict[str, Any]] = []

    try:
        if not ass_file.exists():
            captions_passed = False
            cap_details.append(f"Missing {ass_file}")
        else:
            if captions_file.exists():
                with open(captions_file, "r", encoding="utf-8") as cf:
                    json_caps = json.load(cf)
            ass_content = ass_file.read_text(encoding="utf-8")
            dialogue_lines = [l for l in ass_content.splitlines() if l.startswith("Dialogue:")]

            if json_caps and len(dialogue_lines) != len(json_caps):
                captions_passed = False
                cap_details.append(f"ASS dialogue count ({len(dialogue_lines)}) != captions.json count ({len(json_caps)})")

            vid_dur = metrics.get("video_duration_sec", 120.0)
            for cap in json_caps:
                if float(cap.get("end", 0.0)) > vid_dur + 0.1:
                    captions_passed = False
                    cap_details.append(f"Caption '{cap.get('id')}' ends past video duration ({cap.get('end')}s > {vid_dur}s)")
                    break

        if captions_passed:
            burn_ok, burn_err = _check_caption_burn_in(final_mp4, json_caps, style_config, manifest, s_data, metrics)
            if not burn_ok:
                captions_passed = False
                cap_details.append(burn_err or "Subtitle burn-in validation failed")

        audit_data = None
        if caption_audit_file.exists():
            try:
                with open(caption_audit_file, "r", encoding="utf-8") as caf:
                    audit_data = json.load(caf)
            except Exception:
                pass

        if not audit_data and json_caps:
            try:
                scenes_data = json.load(open(timeline_file, "r", encoding="utf-8")).get("scenes") if timeline_file.exists() else None
                audit_data = audit_captions(json_caps, scenes=scenes_data)
            except Exception:
                pass

        if audit_data:
            summary = audit_data.get("summary", {})
            metrics["caption_audit"] = {
                "total_captions": summary.get("total_captions", len(json_caps)),
                "max_late_ms": summary.get("max_late_ms", 0.0),
                "max_cps": summary.get("max_cps", 0.0),
                "median_cps": summary.get("median_cps", 0.0),
                "violations_count": summary.get("violations_count", 0),
                "passed": summary.get("passed", True),
            }

            if not summary.get("passed", True):
                violations = audit_data.get("violations", [])
                allow_soft = bool(qa_cfg.get("allow_soft_captions", False))
                max_allowed_cps = float(qa_cfg.get("max_cps_threshold", 26.0))
                max_allowed_late = float(qa_cfg.get("max_late_ms_threshold", 100.0))

                fatal_samples: list[str] = []
                advisory_samples: list[str] = []
                for v in violations:
                    vtype = v.get("type")
                    vdetail = v.get("detail", "")
                    if vtype in ("inverted_timing", "overlap", "word_cut_off", "word_conservation_mismatch", "line_count_exceeded", "line_length_exceeded"):
                        fatal_samples.append(f"{vtype}: {vdetail}")
                    elif vtype == "late_start" and float(v.get("late_ms", 0.0)) > max_allowed_late:
                        fatal_samples.append(f"{vtype}: {vdetail}")
                    elif vtype == "high_cps" and float(v.get("cps", 0.0)) > max_allowed_cps:
                        fatal_samples.append(f"{vtype}: {vdetail}")
                    elif not allow_soft:
                        fatal_samples.append(f"{vtype}: {vdetail}")
                    else:
                        advisory_samples.append(f"{vtype}: {vdetail}")
                        warnings.append(f"Caption advisory: {vdetail}")

                if fatal_samples:
                    captions_passed = False
                    cap_details.append(f"Caption audit failed with {len(fatal_samples)} fatal violation(s) (max late: {summary.get('max_late_ms', 0)}ms, max CPS: {summary.get('max_cps', 0)}): " + "; ".join(fatal_samples[:3]))
                elif advisory_samples:
                    cap_details.append(f"Caption audit has {len(advisory_samples)} advisory tolerance(s) permitted by QA config (max late: {summary.get('max_late_ms', 0)}ms, max CPS: {summary.get('max_cps', 0)})")

        if timeline_file.exists():
            try:
                tl_data = json.load(open(timeline_file, "r", encoding="utf-8"))
                if tl_data.get("degraded", False):
                    lc_scenes = tl_data.get("low_confidence_scenes", [])
                    msg = f"Timeline alignment degraded (low_confidence_scenes: {lc_scenes})"
                    if qa_cfg.get("allow_degraded_timeline", False):
                        warnings.append(msg)
                        cap_details.append(f"{msg} (advisory warning permitted by QA config)")
                    else:
                        captions_passed = False
                        cap_details.append(msg)
            except Exception:
                pass

    except Exception as e:
        captions_passed = False
        cap_details.append(f"Captions check error: {e}")

    return QACheckResult(
        name="captions",
        passed=captions_passed,
        message="; ".join(cap_details) if cap_details else f"Captions synchronized ({len(json_caps)} events within duration)",
        recommended_redo="timeline" if not captions_passed else None,
    ), warnings


def check_description_md(
    desc_file: Path,
    script_file: Path,
    media_file: Path,
    manifest: dict[str, Any] | None,
) -> QACheckResult:
    """Check 9: Publish pack description.md completeness."""
    desc_passed = True
    desc_details: list[str] = []
    try:
        if not desc_file.exists():
            desc_passed = False
            desc_details.append("Missing render/description.md")
        else:
            desc_text = desc_file.read_text(encoding="utf-8")
            s_data = json.load(open(script_file, "r", encoding="utf-8")) if script_file.exists() else {}
            effective_run_kind = (manifest.get("run_kind") if manifest else None) or s_data.get("run_kind")
            if effective_run_kind == "test" and "TEST RUN - DO NOT PUBLISH" not in desc_text:
                desc_passed = False
                desc_details.append("Missing 'TEST RUN - DO NOT PUBLISH' banner in test run description")

            chapter_matches = re.findall(r"^(\d{2}:\d{2}(?::\d{2})?)\s+-\s+(.+)$", desc_text, re.MULTILINE)
            if len(chapter_matches) < 3:
                desc_passed = False
                desc_details.append(f"Description contains {len(chapter_matches)} chapters (minimum 3 required)")
            elif chapter_matches[0][0] != "00:00":
                desc_passed = False
                desc_details.append(f"First chapter starts at {chapter_matches[0][0]}, expected 00:00")

            if "Narration audio was synthesized using an AI voice model." not in desc_text:
                desc_passed = False
                desc_details.append("Missing AI-voice disclosure in description")

            if media_file.exists():
                m_data = json.load(open(media_file, "r", encoding="utf-8"))
                missing_authors: list[str] = []
                for shot in m_data.get("shots", []):
                    if shot.get("attribution_required"):
                        auth = shot.get("author", "")
                        if auth and auth not in desc_text and auth not in missing_authors:
                            missing_authors.append(auth)
                if missing_authors:
                    desc_passed = False
                    desc_details.append(f"Required attribution author(s) missing in description.md: {', '.join(missing_authors)}")

    except Exception as e:
        desc_passed = False
        desc_details.append(f"Description check error: {e}")

    return QACheckResult(
        name="description_md",
        passed=desc_passed,
        message="; ".join(desc_details) if desc_details else "Publish pack description.md complete with valid chapters, disclosures, and credits",
        recommended_redo="render" if not desc_passed else None,
    )


def run_all_qa_checks(
    run_dir: Path,
    final_mp4: Path,
    narration_wav: Path,
    manifest: dict[str, Any] | None = None,
    style_config: dict[str, Any] | None = None,
    channel_config: dict[str, Any] | None = None,
    qa_config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str | None, dict[str, Any], list[dict[str, Any]]]:
    """Orchestrates all QA check functions and compiles the unified qa_report payload."""
    style_cfg = style_config or {}
    chan_cfg = channel_config or {}
    qa_cfg = qa_config or {}

    render_plan_file = run_dir / "motion" / "render_plan.json"
    if not render_plan_file.exists():
        render_plan_file = run_dir / "render_plan.json"

    script_file = run_dir / "script" / "script.json"
    timeline_file = run_dir / "timeline" / "timeline.json"
    if not timeline_file.exists():
        timeline_file = run_dir / "timeline.json"
    captions_file = run_dir / "timeline" / "captions.json"
    if not captions_file.exists():
        captions_file = run_dir / "captions.json"
    caption_audit_file = run_dir / "timeline" / "caption_audit.json"
    if not caption_audit_file.exists():
        caption_audit_file = run_dir / "caption_audit.json"
    ass_file = run_dir / "motion" / "captions.ass"
    media_file = run_dir / "media" / "media_manifest.json"
    desc_file = run_dir / "render" / "description.md"
    voice_report_file = run_dir / "audio" / "voice_report.json"

    checks: list[dict[str, Any]] = []
    warnings: list[str] = []
    redo_stage: str | None = None
    metrics: dict[str, Any] = {}

    s_data: dict[str, Any] = {}
    if script_file.exists():
        try:
            s_data = json.load(open(script_file, "r", encoding="utf-8"))
        except Exception:
            pass

    # Check 1: Provenance
    res_prov = check_provenance(run_dir, script_file, s_data)
    checks.append(res_prov.to_report_dict())
    if not res_prov.passed and not redo_stage:
        redo_stage = res_prov.recommended_redo

    # Check 2: Final MP4 stream metadata & durations
    res_stream, v_streams, a_streams = check_stream_metadata(final_mp4, narration_wav, render_plan_file, media_file, metrics)
    checks.append(res_stream.to_report_dict())
    if not res_stream.passed and not redo_stage:
        redo_stage = res_stream.recommended_redo

    # Single-pass signal analysis (EBU R128 + blackdetect + freezedetect)
    stderr_sig, sig_err = run_signal_analysis(final_mp4, a_streams)
    if sig_err:
        warnings.append(sig_err)

    # Check 3: Audio loudness
    res_loud, loud_warns = check_loudness(stderr_sig, voice_report_file, metrics)
    warnings.extend(loud_warns)
    checks.append(res_loud.to_report_dict())
    if not res_loud.passed and not redo_stage:
        redo_stage = res_loud.recommended_redo

    # Check 4: Black frame detection
    res_black = check_blackdetect(stderr_sig, metrics)
    checks.append(res_black.to_report_dict())
    if not res_black.passed and not redo_stage:
        redo_stage = res_black.recommended_redo

    # Check 5: Freeze detection (advisory)
    freeze_warns = check_freezedetect(stderr_sig, metrics)
    warnings.extend(freeze_warns)

    # Check 6: Story lower thirds & illustrative tags
    res_attr = check_story_lower_thirds(render_plan_file, script_file, chan_cfg)
    checks.append(res_attr.to_report_dict())
    if not res_attr.passed and not redo_stage:
        redo_stage = res_attr.recommended_redo

    # Check 7: Overlay layout safe zone compliance
    res_layout = check_overlay_layout(render_plan_file, style_cfg)
    checks.append(res_layout.to_report_dict())
    if not res_layout.passed and not redo_stage:
        redo_stage = res_layout.recommended_redo

    # Check 8: Captions presence, burn-in, and audit
    res_caps, cap_warns = check_captions(run_dir, ass_file, captions_file, caption_audit_file, timeline_file, final_mp4, metrics, qa_cfg, style_cfg, manifest, s_data)
    warnings.extend(cap_warns)
    checks.append(res_caps.to_report_dict())
    if not res_caps.passed and not redo_stage:
        redo_stage = res_caps.recommended_redo

    # Check 9: Publish pack description.md
    res_desc = check_description_md(desc_file, script_file, media_file, manifest)
    checks.append(res_desc.to_report_dict())
    if not res_desc.passed and not redo_stage:
        redo_stage = res_desc.recommended_redo

    overall_passed = all(c["passed"] for c in checks)
    if overall_passed:
        redo_stage = None

    qa_report = {
        "passed": overall_passed,
        "checks": checks,
        "warnings": warnings,
        "redo_stage": redo_stage,
        "metrics": metrics,
        "visual_quality_note": "Visual quality needs human watching",
    }

    return qa_report, redo_stage, metrics, checks
