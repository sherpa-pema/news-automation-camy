"""Publishing pack generators: contact sheets, thumbnails, and YouTube description/chapters.

Extracted from QA and Render agents to isolate publishing metadata workflows.
Zero imports from src.agents.*.
Enforces Rule 1 (Stage Isolation) and Rule 2 (Complexity ceilings).
"""

from __future__ import annotations

from datetime import datetime
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger("publish_pack")


def format_chapter_time(sec: float) -> str:
    """Formats seconds into YouTube chapter timestamp MM:SS or HH:MM:SS."""
    total_s = int(round(sec))
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def generate_contact_sheet(
    final_mp4: Path,
    timeline_scenes: list[dict[str, Any]],
    output_path: Path,
    run_dir: Path | None = None,
) -> None:
    """Extracts representative frames from each scene and stitches into qa/contact_sheet.jpg."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base_dir = run_dir or output_path.parent.parent
    tmp_dir = base_dir / "qa" / "_tmp_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    frame_paths: list[tuple[str, Path]] = []
    for sc in timeline_scenes:
        sc_id = sc.get("id", "scene")
        sc_start = float(sc.get("start", 0.0))
        sc_end = float(sc.get("end", sc_start + 1.0))

        # 1. Frame ~1s into scene
        t1 = round(sc_start + 1.0, 2)
        if t1 >= sc_end:
            t1 = round((sc_start + sc_end) / 2.0, 2)

        # 2. Frame near end of scene
        t2 = round(max(t1 + 0.5, sc_end - 0.5), 2)

        for label, t in [(f"{sc_id} @ {t1}s", t1), (f"{sc_id} @ {t2}s", t2)]:
            f_path = tmp_dir / f"frame_{sc_id}_{int(t*100):06d}.jpg"
            cmd = [
                "ffmpeg", "-y", "-ss", str(t), "-i", str(final_mp4),
                "-vframes", "1", "-q:v", "2", str(f_path),
            ]
            subprocess.run(cmd, capture_output=True)
            if f_path.exists():
                frame_paths.append((label, f_path))

    if not frame_paths:
        if not output_path.exists():
            sheet_img = Image.new("RGB", (640, 360), (11, 31, 58))
            sheet_img.save(str(output_path), "JPEG", quality=85)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return

    is_vert = False
    try:
        with Image.open(frame_paths[0][1]) as f_img:
            is_vert = f_img.height > f_img.width
    except Exception:
        pass

    if is_vert:
        thumb_w, thumb_h = 360, 640
        cols = 3
    else:
        thumb_w, thumb_h = 640, 360
        cols = 2
    rows = (len(frame_paths) + cols - 1) // cols
    sheet_w = cols * thumb_w + (cols + 1) * 20
    sheet_h = rows * (thumb_h + 30) + 40

    sheet_img = Image.new("RGB", (sheet_w, sheet_h), (11, 31, 58))
    draw = ImageDraw.Draw(sheet_img)
    font = ImageFont.load_default()

    for idx, (label, f_path) in enumerate(frame_paths):
        c = idx % cols
        r = idx // cols
        x = 20 + c * (thumb_w + 20)
        y = 20 + r * (thumb_h + 30)

        try:
            with Image.open(f_path) as im:
                im_thumb = im.resize((thumb_w, thumb_h))
                sheet_img.paste(im_thumb, (x, y))
        except Exception:
            pass

        draw.text((x + 6, y + thumb_h + 6), label, font=font, fill=(245, 166, 35))

    sheet_img.save(str(output_path), "JPEG", quality=85)
    shutil.rmtree(tmp_dir, ignore_errors=True)


def generate_thumbnail_candidates(
    final_mp4: Path,
    timeline_scenes: list[dict[str, Any]],
    qa_dir: Path,
) -> list[str]:
    """Saves 3 high-res candidate frames (thumb_01.jpg - thumb_03.jpg) from title card and top stories."""
    qa_dir.mkdir(parents=True, exist_ok=True)
    if not final_mp4.exists() or not timeline_scenes:
        return []

    intro_scene = next((sc for sc in timeline_scenes if sc.get("id") == "intro"), timeline_scenes[0])
    story_scenes = [sc for sc in timeline_scenes if sc.get("type") == "story"]

    timestamps: list[float] = []

    # 1. Title card / intro candidate
    i_start = float(intro_scene.get("start", 0.0))
    i_end = float(intro_scene.get("end", i_start + 4.0))
    t1 = round(i_start + min(1.2, max(0.5, (i_end - i_start) / 2.0)), 2)
    timestamps.append(t1)

    # 2. Top story 1 candidate
    if story_scenes:
        s1 = story_scenes[0]
        s1_start = float(s1.get("start", 0.0))
        s1_end = float(s1.get("end", s1_start + 5.0))
        t2 = round(s1_start + min(2.0, max(0.8, (s1_end - s1_start) / 2.0)), 2)
        timestamps.append(t2)
    else:
        timestamps.append(round(min(i_end + 2.0, i_end + 0.5), 2))

    # 3. Top story 2 (or story 1 alternative) candidate
    if len(story_scenes) >= 2:
        s2 = story_scenes[1]
        s2_start = float(s2.get("start", 0.0))
        s2_end = float(s2.get("end", s2_start + 5.0))
        t3 = round(s2_start + min(2.0, max(0.8, (s2_end - s2_start) / 2.0)), 2)
        timestamps.append(t3)
    elif story_scenes:
        s1 = story_scenes[0]
        s1_start = float(s1.get("start", 0.0))
        s1_end = float(s1.get("end", s1_start + 5.0))
        t3 = round(min(s1_start + 4.0, max(s1_start + 1.0, s1_end - 0.5)), 2)
        timestamps.append(t3)
    else:
        timestamps.append(round(t1 + 1.5, 2))

    saved: list[str] = []
    for idx, t in enumerate(timestamps[:3], 1):
        thumb_name = f"thumb_{idx:02d}.jpg"
        thumb_path = qa_dir / thumb_name
        cmd = [
            "ffmpeg", "-y", "-ss", str(t), "-i", str(final_mp4),
            "-vframes", "1", "-q:v", "2", str(thumb_path),
        ]
        try:
            subprocess.run(cmd, capture_output=True, timeout=15)
            if thumb_path.exists():
                saved.append(f"qa/{thumb_name}")
        except Exception:
            pass

    return saved


def _build_chapters(scenes: list[dict[str, Any]], script_scenes: dict[str, dict[str, Any]], total_duration: float) -> list[tuple[float, str]]:
    chapters: list[tuple[float, str]] = []
    last_ch_time = -100.0

    for sc in scenes:
        sc_id = sc.get("id", "")
        sc_start = float(sc.get("start", 0.0))
        sc_script = script_scenes.get(sc_id, {})
        title = sc_script.get("headline", "")
        if sc_id == "intro":
            title = "Introduction"
        elif sc_id == "outro":
            title = "Summary & Credits"
        elif not title:
            title = f"Story {sc_id}"

        min_ch_gap = 1.0 if (len(scenes) <= 4 or total_duration < 30.0) else 10.0
        if sc_id == "intro" or (sc_start - last_ch_time >= min_ch_gap):
            chapters.append((sc_start, title))
            last_ch_time = sc_start

    if not chapters or chapters[0][0] > 0.0:
        chapters.insert(0, (0.0, "Introduction"))
    return chapters


def _filter_used_shots(shots: list[dict[str, Any]], render_plan: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not render_plan:
        return shots
    used_file_names = set()
    for r_sc in render_plan.get("scenes", []):
        if r_sc.get("media"):
            used_file_names.add(Path(r_sc["media"]).name)
        for sh in r_sc.get("shots", []):
            if sh.get("file"):
                used_file_names.add(Path(sh["file"]).name)

    if not used_file_names:
        return shots

    return [
        s for s in shots
        if Path(s.get("file", "")).name in used_file_names
        or Path(s.get("media_path", "")).name in used_file_names
        or str(s.get("id")) in used_file_names
    ]


def generate_description_markdown(
    script_data: dict[str, Any],
    media_data: dict[str, Any],
    timeline_data: dict[str, Any],
    output_path: Path,
    channel_config: dict[str, Any] | None = None,
    manifest: dict[str, Any] | None = None,
    render_plan: dict[str, Any] | None = None,
    orientation: str | None = None,
    run_dir: Path | None = None,
) -> None:
    """Generates publish pack render/description.md with chapters, sources, and credits."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = channel_config or {}
    channel_name = cfg.get("channel_name", "Nepal Daily Briefing")

    run_kind = script_data.get("run_kind")
    if not run_kind and manifest:
        run_kind = manifest.get("run_kind")
    if not run_kind and run_dir:
        m_path = run_dir / "manifest.json"
        if m_path.exists():
            try:
                from src.utils.manifest import load_manifest
                run_kind = load_manifest(m_path).get("run_kind")
            except Exception:
                pass
    run_kind = run_kind or "production"
    date_str = script_data.get("date", datetime.now().strftime("%Y-%m-%d"))

    try:
        dt = datetime.fromisoformat(date_str)
        date_display = dt.strftime("%A, %B ") + str(dt.day) + dt.strftime(", %Y")
    except Exception:
        date_display = date_str

    lines: list[str] = []
    if run_kind == "test":
        lines.append("TEST RUN - DO NOT PUBLISH\n")

    lines.append(f"# {channel_name} | {date_display}\n")
    lines.append("## Chapters")

    scenes = timeline_data.get("scenes", [])
    script_scenes = {s["id"]: s for s in script_data.get("scenes", [])}
    total_dur = float(timeline_data.get("total_duration", 0.0))
    chapters = _build_chapters(scenes, script_scenes, total_dur)

    for ch_start, ch_title in chapters:
        lines.append(f"{format_chapter_time(ch_start)} - {ch_title}")
    lines.append("")

    lines.append("## News Sources")
    tl_scene_ids = {sc["id"] for sc in scenes}
    for sc in script_data.get("scenes", []):
        if sc.get("type") == "story":
            if tl_scene_ids and sc.get("id") not in tl_scene_ids:
                continue
            headline = sc.get("headline", "News Story")
            sources = sc.get("sources") or sc.get("source") or []
            src_label = ", ".join(sources) if isinstance(sources, list) else str(sources)
            paren = f" ({src_label})" if src_label else ""
            lines.append(f"- **{headline}**{paren}")
            for u in sc.get("source_urls", []):
                lines.append(f"  - [{u}]({u})")
    lines.append("")

    lines.append("## Visual Credits")
    shots = _filter_used_shots(media_data.get("shots", []), render_plan)
    cc_shots = [s for s in shots if s.get("attribution_required")]
    if cc_shots:
        seen_credits: set[tuple[str, str, str]] = set()
        for s in cc_shots:
            attr = s.get("attribution_text") or f"File by {s.get('author')} via {s.get('source')}"
            lic = s.get("license", "CC")
            lic_url = s.get("license_url", "")
            pg_url = s.get("origin_url", "")
            credit_key = (attr, lic, pg_url or "")
            if credit_key in seen_credits:
                continue
            seen_credits.add(credit_key)
            lines.append(f"- **{attr}** ([{lic}]({lic_url})) - [Source Page]({pg_url})")

    used_sources = {str(s.get("source", "")).lower().replace(" ", "_") for s in shots if s.get("source")}
    source_attribution_lines = {
        "pixabay": "- Stock video and imagery courtesy of [Pixabay](https://pixabay.com).",
        "pexels": "- Stock video and imagery courtesy of [Pexels](https://www.pexels.com).",
        "unsplash": "- Photography courtesy of [Unsplash](https://unsplash.com).",
        "nasa": "- Media and imagery courtesy of [NASA](https://images.nasa.gov).",
        "coverr": "- Footage courtesy of [Coverr](https://coverr.co).",
        "openverse": "- Open-licensed imagery sourced via [Openverse](https://openverse.org).",
        "internet_archive": "- Historical and archive footage courtesy of [Internet Archive](https://archive.org).",
        "wikimedia_commons": "- Media and imagery sourced via [Wikimedia Commons](https://commons.wikimedia.org).",
    }
    for k, text in source_attribution_lines.items():
        if k in used_sources:
            lines.append(text)
    if "user-provided" in used_sources or "local_library" in used_sources:
        lines.append("- Field footage and photography provided directly by the production team.")
    lines.append("")

    lines.append("## Disclaimers & Disclosures")
    lines.append("- Narration audio was synthesized using an AI voice model.")
    lines.append("- Stock and archive footage is illustrative.")
    lines.append("- Script is AI-assisted and based on the linked reports.\n")

    output_path.write_text("\n".join(lines), encoding="utf-8")

    is_vertical = (
        orientation == "vertical"
        or (render_plan and render_plan.get("settings", {}).get("resolution") == [1080, 1920])
        or (render_plan and render_plan.get("aspect_ratio") == "9:16")
    )
    if is_vertical:
        hook_line = ""
        for sc in script_data.get("scenes", []):
            if sc.get("type") == "story" and sc.get("headline"):
                hook_line = sc["headline"].strip()
                break
        if not hook_line:
            hook_line = script_data.get("scenes", [{}])[0].get("headline", "Today's Nepal News")

        shorts_tags = [
            "#NepalNews", "#Kathmandu", "#NepalUpdates", "#Shorts",
            "#नेपालसमाचार", "#काठमाडौं", "#ताजासमाचार", "#नेपाल"
        ]
        shorts_content = f"{hook_line}\n\n{' '.join(shorts_tags)}\n"
        shorts_path = output_path.parent / "shorts_caption.txt"
        shorts_path.write_text(shorts_content, encoding="utf-8")
