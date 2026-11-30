"""Media conformity and asset normalization operations.

Extracted from MediaAgent to decouple asset processing, normalization,
manifest assembly, and delivery artifact generation.
Zero imports from src.agents.*.
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import time
from typing import Any

from src.utils.media_normalizer import (
    compute_sha256,
    normalize_image,
    normalize_video,
    probe_media,
)
from src.utils.media_review import (
    create_contact_sheet_for_scene,
    draw_card_image,
    generate_credits_markdown,
    generate_review_html,
)
from src.utils.render_plan_sync import sync_render_plan_with_media_manifest
from src.utils.schema_validate import validate_contract

logger = logging.getLogger("media_conform_ops")


def conform_card_shot(
    shot: Any,
    sc_id: str,
    sc_script: dict[str, Any],
    pick: dict[str, Any],
    scene_shots_dir: Path,
    target_res: tuple[int, int],
    is_sensitive: bool,
    is_default_card: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generates 1080p card image with card text and returns (manifest_entry, cards_created_entry)."""
    card_text = pick.get("card_text") or sc_script.get("headline", sc_id)
    out_filename = f"card_{shot.shot_index:02d}.png"
    out_path = scene_shots_dir / out_filename
    draw_card_image(card_text, out_path, width=target_res[0], height=target_res[1])
    card_sha256 = compute_sha256(out_path)

    cards_created = {
        "shot_id": f"{sc_id}_{shot.shot_index:02d}",
        "file": f"media/shots/{sc_id}/{out_filename}",
        "reason": "default_card" if is_default_card else "explicit_card",
        "card_text": card_text,
    }
    manifest_entry = {
        "scene_id": sc_id,
        "shot_index": shot.shot_index,
        "start": shot.start,
        "end": shot.end,
        "type": "card",
        "card_text": card_text,
        "file": f"media/shots/{sc_id}/{out_filename}",
        "source": "system",
        "origin_url": None,
        "license": "N/A",
        "license_url": None,
        "author": "System",
        "attribution_text": "Graphic card",
        "attribution_required": False,
        "width": target_res[0],
        "height": target_res[1],
        "duration_sec": round(shot.duration, 3),
        "sha256": card_sha256,
        "query": None,
        "motion": "zoom_in",
        "sensitive_scene": is_sensitive,
        "style": "card",
    }
    return manifest_entry, cards_created


def conform_pick_shot(
    shot: Any,
    sc_id: str,
    sc_script: dict[str, Any],
    pick: dict[str, Any],
    cand_info: dict[str, Any],
    scene_shots_dir: Path,
    target_res: tuple[int, int],
    fps: int,
    is_sensitive: bool,
    cache_mgr: Any,
    selector: Any,
    offline: bool,
    warnings: list[str],
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None, int]:
    """Downloads candidate media, normalizes, or falls back to card image if download/normalization fails."""
    shot_key = f"{sc_id}_{shot.shot_index:02d}"
    cand_id = pick.get("candidate_id")
    cand_license = cand_info.get("license", "")
    cand_source = cand_info.get("source", "")
    cand_page_url = cand_info.get("page_url")
    cand_down_url = cand_info.get("download_url") or cand_page_url

    if not selector.is_license_allowed(cand_license, source=cand_source):
        raise ValueError(f"Shot {shot_key} candidate {cand_id} has disallowed license: '{cand_license}'")

    if selector.is_domain_blocklisted(cand_page_url) or selector.is_domain_blocklisted(cand_down_url):
        raise ValueError(f"Shot {shot_key} uses blocklisted domain: {cand_page_url}")

    raw_path = cache_mgr.download_file(cand_down_url, offline=offline)
    download_err: str | None = None
    cand_kind = cand_info.get("kind", "video")
    total_download_bytes = 0

    if not raw_path or not raw_path.exists():
        download_err = f"Failed to download asset from {cand_down_url}"
    else:
        try:
            if cand_kind == "video":
                out_filename = f"shot_{shot.shot_index:02d}.mp4"
                out_path = scene_shots_dir / out_filename
                probe = normalize_video(
                    src_path=raw_path,
                    dest_path=out_path,
                    target_duration=shot.duration,
                    target_resolution=target_res,
                    fps=fps,
                    source_duration=cand_info.get("duration"),
                )
                total_download_bytes += raw_path.stat().st_size
                manifest_entry = {
                    "scene_id": sc_id,
                    "shot_index": shot.shot_index,
                    "start": shot.start,
                    "end": shot.end,
                    "type": "video",
                    "card_text": None,
                    "file": f"media/shots/{sc_id}/{out_filename}",
                    "source": cand_source,
                    "origin_url": cand_page_url,
                    "license": cand_license,
                    "license_url": cand_info.get("license_url"),
                    "author": cand_info.get("author", "Unknown"),
                    "attribution_text": cand_info.get("attribution_text") or f"Video by {cand_info.get('author')} via {cand_source}",
                    "attribution_required": cand_info.get("attribution_required", False),
                    "width": probe.get("width"),
                    "height": probe.get("height"),
                    "duration_sec": probe.get("duration"),
                    "sha256": probe.get("sha256"),
                    "query": cand_info.get("query"),
                    "motion": None,
                    "sensitive_scene": is_sensitive,
                    "style": None,
                }
            else:
                out_filename = f"shot_{shot.shot_index:02d}.jpg"
                out_path = scene_shots_dir / out_filename
                probe = normalize_image(
                    src_path=raw_path,
                    dest_path=out_path,
                    target_resolution=target_res,
                )
                total_download_bytes += raw_path.stat().st_size
                manifest_entry = {
                    "scene_id": sc_id,
                    "shot_index": shot.shot_index,
                    "start": shot.start,
                    "end": shot.end,
                    "type": "image",
                    "card_text": None,
                    "file": f"media/shots/{sc_id}/{out_filename}",
                    "source": cand_source,
                    "origin_url": cand_page_url,
                    "license": cand_license,
                    "license_url": cand_info.get("license_url"),
                    "author": cand_info.get("author", "Unknown"),
                    "attribution_text": cand_info.get("attribution_text") or f"Photo by {cand_info.get('author')} via {cand_source}",
                    "attribution_required": cand_info.get("attribution_required", False),
                    "width": probe.get("width"),
                    "height": probe.get("height"),
                    "duration_sec": round(shot.duration, 3),
                    "sha256": probe.get("sha256"),
                    "query": cand_info.get("query"),
                    "motion": "ken_burns",
                    "sensitive_scene": is_sensitive,
                    "style": None,
                }

            applied_entry = {
                "shot_id": shot_key,
                "candidate_id": cand_id,
                "source": cand_source,
                "kind": cand_kind,
                "file": f"media/shots/{sc_id}/{out_filename}",
                "sha256": probe.get("sha256"),
            }
            return manifest_entry, applied_entry, None, None, total_download_bytes
        except Exception as norm_exc:
            download_err = f"Failed to normalize downloaded asset from {cand_down_url}: {norm_exc}"

    # Error fallback to card
    warn_msg = f"Shot {shot_key} ({cand_id}): {download_err}. Created non-stock headline card instead."
    logger.warning(warn_msg)
    warnings.append(warn_msg)
    failed_entry = {
        "shot_id": shot_key,
        "scene_id": sc_id,
        "shot_index": shot.shot_index,
        "candidate_id": cand_id,
        "source": cand_source,
        "download_url": cand_down_url,
        "reason": download_err,
    }
    card_manifest, card_created = conform_card_shot(shot, sc_id, sc_script, pick, scene_shots_dir, target_res, is_sensitive)
    card_created["reason"] = "download_failed"
    return card_manifest, None, failed_entry, card_created, 0


def conform_own_file_shot(
    shot: Any,
    sc_id: str,
    pick: dict[str, Any],
    scene_shots_dir: Path,
    target_res: tuple[int, int],
    fps: int,
    is_sensitive: bool,
    run_dir: Path,
) -> dict[str, Any]:
    """Copies and normalizes local footage/upload file into shot manifest entry."""
    shot_key = f"{sc_id}_{shot.shot_index:02d}"
    file_val = pick.get("file_path", "")
    own_path = Path(file_val)
    if not own_path.exists():
        if (run_dir / file_val).exists():
            own_path = run_dir / file_val
        elif (run_dir / "media" / file_val).exists():
            own_path = run_dir / "media" / file_val
        else:
            raise FileNotFoundError(f"Own file not found for shot {shot_key}: {file_val}")

    is_video = own_path.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm", ".avi")
    out_filename = f"shot_{shot.shot_index:02d}.mp4" if is_video else f"shot_{shot.shot_index:02d}.jpg"
    out_path = scene_shots_dir / out_filename
    if is_video:
        probe = normalize_video(own_path, out_path, shot.duration, target_res, fps)
    else:
        probe = normalize_image(own_path, out_path, target_res)

    return {
        "scene_id": sc_id,
        "shot_index": shot.shot_index,
        "start": shot.start,
        "end": shot.end,
        "type": "video" if is_video else "image",
        "card_text": None,
        "file": f"media/shots/{sc_id}/{out_filename}",
        "source": "user-provided",
        "origin_url": "local",
        "license": pick.get("license", "user-provided"),
        "license_url": None,
        "author": pick.get("author", "User"),
        "attribution_text": pick.get("attribution", "User-provided media"),
        "attribution_required": False,
        "width": probe.get("width"),
        "height": probe.get("height"),
        "duration_sec": probe.get("duration", round(shot.duration, 3)),
        "sha256": probe.get("sha256"),
        "query": "user_upload" if pick.get("action") == "upload" else "own_file",
        "motion": None if is_video else "ken_burns",
        "sensitive_scene": is_sensitive,
        "style": None,
    }


def conform_link_shot(
    shot: Any,
    sc_id: str,
    sc_script: dict[str, Any],
    pick: dict[str, Any],
    scene_shots_dir: Path,
    target_res: tuple[int, int],
    fps: int,
    is_sensitive: bool,
    cache_mgr: Any,
    selector: Any,
    offline: bool,
    warnings: list[str],
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, int]:
    """Downloads linked web media, normalizes, or falls back to card image on download failure."""
    shot_key = f"{sc_id}_{shot.shot_index:02d}"
    media_url = (pick.get("url") or pick.get("link") or pick.get("file_path", "")).strip()
    if not media_url:
        raise ValueError(f"Shot {shot_key} link action specified but no URL provided.")

    if selector.is_domain_blocklisted(media_url):
        raise ValueError(f"Shot {shot_key} link uses blocklisted news domain: {media_url}")

    raw_path = cache_mgr.download_file(media_url, offline=offline)
    download_err: str | None = None
    total_download_bytes = 0

    if not raw_path or not raw_path.exists():
        download_err = f"Failed to download asset from {media_url}"
    else:
        try:
            try:
                probe_info = probe_media(raw_path)
                codec = str(probe_info.get("codec_name", "")).lower()
                dur = float(probe_info.get("duration", 0.0))
                fps_val = float(probe_info.get("fps", 0.0))
                is_still_codec = codec in ("mjpeg", "png", "webp", "bmp", "gif", "tiff")
                ext = raw_path.suffix.lower()
                is_video = not (is_still_codec or ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp") or dur <= 0.2) and (ext in (".mp4", ".mov", ".mkv", ".webm", ".avi") or (dur > 0.2 and fps_val > 0))
            except Exception:
                is_video = raw_path.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm", ".avi")

            out_filename = f"shot_{shot.shot_index:02d}.mp4" if is_video else f"shot_{shot.shot_index:02d}.jpg"
            out_path = scene_shots_dir / out_filename
            probe = normalize_video(raw_path, out_path, shot.duration, target_res, fps) if is_video else normalize_image(raw_path, out_path, target_res)
            total_download_bytes += raw_path.stat().st_size

            manifest_entry = {
                "scene_id": sc_id,
                "shot_index": shot.shot_index,
                "start": shot.start,
                "end": shot.end,
                "type": "video" if is_video else "image",
                "card_text": None,
                "file": f"media/shots/{sc_id}/{out_filename}",
                "source": "user-link",
                "origin_url": media_url,
                "license": "user-provided",
                "license_url": None,
                "author": pick.get("author", "User"),
                "attribution_text": pick.get("attribution", f"Media via {media_url}"),
                "attribution_required": False,
                "width": probe.get("width"),
                "height": probe.get("height"),
                "duration_sec": probe.get("duration", round(shot.duration, 3)),
                "sha256": probe.get("sha256"),
                "query": "user_link",
                "motion": None if is_video else "ken_burns",
                "sensitive_scene": is_sensitive,
                "style": None,
            }
            return manifest_entry, None, None, total_download_bytes
        except Exception as norm_exc:
            download_err = f"Failed to normalize linked asset from {media_url}: {norm_exc}"

    # Fallback to card
    warn_msg = f"Shot {shot_key} link ({media_url}): {download_err}. Created headline card instead."
    logger.warning(warn_msg)
    warnings.append(warn_msg)
    failed_entry = {
        "shot_id": shot_key,
        "scene_id": sc_id,
        "shot_index": shot.shot_index,
        "source": "user-link",
        "download_url": media_url,
        "reason": download_err,
    }
    card_manifest, card_created = conform_card_shot(shot, sc_id, sc_script, pick, scene_shots_dir, target_res, is_sensitive)
    card_created["reason"] = "link_download_failed"
    return card_manifest, failed_entry, card_created, 0


def validate_manifest_shots(manifest_shots: list[dict[str, Any]], planned_scenes: list[Any], selector: Any, run_dir: Path) -> None:
    """Validates shot tiling, durations, SHA256 hashes, licenses, and domain blocklists."""
    shots_by_scene: dict[str, list[dict[str, Any]]] = {}
    for s in manifest_shots:
        shots_by_scene.setdefault(s["scene_id"], []).append(s)

    for ps in planned_scenes:
        sc_id = ps.scene_id
        sc_shots = sorted(shots_by_scene.get(sc_id, []), key=lambda s: s["shot_index"])
        if not sc_shots:
            raise ValueError(f"No media shots fulfilled for scene {sc_id}")

        cur_t = ps.start
        for idx, s in enumerate(sc_shots):
            if abs(s["start"] - cur_t) > 0.05:
                raise ValueError(f"Shot timing gap/overlap in scene {sc_id}: expected start {cur_t}, got {s['start']}")
            cur_t = s["end"]
        if abs(cur_t - ps.end) > 0.05:
            raise ValueError(f"Shots in scene {sc_id} do not tile full scene duration: ends at {cur_t}, expected {ps.end}")

    for s in manifest_shots:
        p = run_dir / s["file"]
        if not p.exists():
            raise FileNotFoundError(f"Manifest shot file does not exist on disk: {p}")
        if not s.get("sha256"):
            raise ValueError(f"Manifest shot missing SHA-256 hash: {s['file']}")
        if s["type"] not in ("fallback", "card"):
            if not selector.is_license_allowed(s.get("license", ""), source=s.get("source", "")):
                raise ValueError(f"Shot has disallowed license: {s.get('license')}")


def write_conform_deliverables(
    run_dir: Path,
    manifest_payload: dict[str, Any],
    planned_scenes: list[Any],
    script_scenes: dict[str, Any],
    schema_contract_path: str | None,
    disclose_voice: bool,
    target_shot_sec: float,
    picks_log_data: dict[str, Any],
) -> list[str]:
    """Writes media_manifest.json, shot_plan.json, credits.md, contact sheets, and syncs render plan."""
    if schema_contract_path:
        is_valid, err = validate_contract(manifest_payload, schema_contract_path)
        if not is_valid:
            raise ValueError(f"media_manifest.json schema validation failed: {err}")

    media_dir = run_dir / "media"
    review_dir = media_dir / "review"

    # 1. media_manifest.json
    (media_dir / "media_manifest.json").write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    (run_dir / "media_manifest.json").write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    # 2. shot_plan.json
    shot_plan_data = {
        "date": run_dir.name,
        "scene_count": len(planned_scenes),
        "target_shot_sec": target_shot_sec,
        "provisional": False,
        "scenes": [
            {
                "scene_id": ps.scene_id,
                "start": ps.start,
                "end": ps.end,
                "duration": ps.duration,
                "shots": [
                    {
                        "shot_index": sh.shot_index,
                        "start": sh.start,
                        "end": sh.end,
                        "duration": sh.duration,
                        "snapped_to_sentence": sh.snapped_to_sentence,
                    }
                    for sh in ps.shots
                ],
            }
            for ps in planned_scenes
        ],
    }
    (media_dir / "shot_plan.json").write_text(json.dumps(shot_plan_data, indent=2), encoding="utf-8")

    # 3. credits.md
    generate_credits_markdown(manifest_payload["shots"], media_dir / "credits.md", disclose_synthetic_voice=disclose_voice)

    # 4. Review contact sheets and index.html
    shots_by_scene: dict[str, list[dict[str, Any]]] = {}
    for s in manifest_payload["shots"]:
        shots_by_scene.setdefault(s["scene_id"], []).append(s)
    for sc_id, sc_shots in shots_by_scene.items():
        create_contact_sheet_for_scene(sc_id, sc_shots, run_dir, review_dir / f"{sc_id}.jpg")
    generate_review_html(manifest_payload, list(script_scenes.values()), review_dir / "index.html")

    # 5. render_plan sync
    sync_render_plan_with_media_manifest(run_dir)

    # 6. picks_log.json
    (media_dir / "picks_log.json").write_text(json.dumps(picks_log_data, indent=2), encoding="utf-8")

    return ["media/media_manifest.json", "media/shot_plan.json", "media/credits.md", "media/picks_log.json"]
