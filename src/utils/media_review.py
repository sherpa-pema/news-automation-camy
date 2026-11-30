"""Generates review contact sheets, review HTML, and visual credits."""
import html
import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger("media.review")


def generate_credits_markdown(
    shots: list[dict[str, Any]],
    output_path: Path,
    disclose_synthetic_voice: bool = True,
    stock_sources_used: set[str] | None = None,
) -> None:
    """Generates credits.md containing attributions, stock credits, and legal disclaimers."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    used_sources = stock_sources_used or set()

    lines = [
        "# Visual and Audio Credits",
        "",
        "## Creative Commons Attributions (CC BY)",
    ]

    cc_by_count = 0
    seen_attributions: set[str] = set()
    for s in shots:
        source = s.get("source", "")
        used_sources.add(source)
        attr = s.get("attribution_text")
        lic = s.get("license", "")
        is_cc_by = "by" in lic.lower() or s.get("attribution_required", False)

        if is_cc_by and attr and attr not in seen_attributions and s.get("type") != "fallback":
            seen_attributions.add(attr)
            cc_by_count += 1
            lic_url = s.get("license_url")
            origin = s.get("origin_url")
            entry = f"- **{attr}**"
            if lic_url:
                entry += f" ([License: {lic}]({lic_url}))"
            if origin and origin != "local":
                entry += f" - [Source Page]({origin})"
            lines.append(entry)

    if cc_by_count == 0:
        lines.append("- No Creative Commons BY assets required attribution in this broadcast.")

    lines.append("")
    lines.append("## Stock & Archive Providers")
    if "pixabay" in used_sources:
        lines.append("- Stock video and imagery courtesy of [Pixabay](https://pixabay.com).")
    if "pexels" in used_sources:
        lines.append("- Stock video and imagery courtesy of [Pexels](https://www.pexels.com).")
    if "unsplash" in used_sources:
        lines.append("- Photography courtesy of [Unsplash](https://unsplash.com).")
    if "nasa" in used_sources:
        lines.append("- Media and imagery courtesy of [NASA](https://images.nasa.gov).")
    if "coverr" in used_sources:
        lines.append("- Footage courtesy of [Coverr](https://coverr.co).")
    if "openverse" in used_sources:
        lines.append("- Open-licensed imagery sourced via [Openverse](https://openverse.org).")
    if "internet_archive" in used_sources:
        lines.append("- Historical and archive footage courtesy of [Internet Archive](https://archive.org).")
    if "wikimedia_commons" in used_sources:
        lines.append("- Media and imagery sourced via [Wikimedia Commons](https://commons.wikimedia.org).")
    if "user-provided" in used_sources or "local_library" in used_sources:
        lines.append("- Field footage and photography provided directly by the production team.")

    lines.append("")
    lines.append("## Editorial Disclaimers")
    lines.append("- Stock and archive footage is illustrative.")
    if disclose_synthetic_voice:
        lines.append("- Narration audio was synthesized using an AI voice model.")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"Credits generated at {output_path}")


def create_contact_sheet_for_scene(
    scene_id: str,
    scene_shots: list[dict[str, Any]],
    run_dir: Path,
    output_path: Path,
    orientation: str | None = None,
) -> None:
    """Creates a contact sheet JPEG showing the first frame of each shot in the scene with captions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    is_vertical = (orientation in ("vertical", "portrait"))
    if not is_vertical:
        mm_file = run_dir / "media" / "media_manifest.json"
        if mm_file.exists():
            try:
                import json
                with open(mm_file, "r", encoding="utf-8") as f:
                    mm = json.load(f)
                res = mm.get("resolution", {})
                if res.get("height", 0) > res.get("width", 0):
                    is_vertical = True
            except Exception:
                pass
    if not is_vertical:
        mf_file = run_dir / "manifest.json"
        if mf_file.exists():
            try:
                import json
                with open(mf_file, "r", encoding="utf-8") as f:
                    mf = json.load(f)
                if mf.get("orientation") == "vertical":
                    is_vertical = True
            except Exception:
                pass

    tile_w, tile_h = (270, 480) if is_vertical else (480, 270)
    n_shots = max(1, len(scene_shots))

    # Single row layout or multi-row if > 4 shots
    cols = min(n_shots, 4)
    rows = (n_shots + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), color=(20, 24, 30))
    draw = ImageDraw.Draw(sheet)

    for idx, shot in enumerate(scene_shots):
        row = idx // cols
        col = idx % cols
        x_offset = col * tile_w
        y_offset = row * tile_h

        shot_type = shot.get("type")
        file_rel = shot.get("file")
        tile_img = None

        if shot_type == "fallback" or not file_rel:
            # Fallback tile
            tile_img = Image.new("RGB", (tile_w, tile_h), color=(40, 44, 52))
            tdraw = ImageDraw.Draw(tile_img)
            tdraw.rectangle([10, 10, tile_w - 10, tile_h - 10], outline=(80, 90, 100), width=2)
            tdraw.text((tile_w // 2, tile_h // 2 - 10), "FALLBACK SHOT", fill=(200, 200, 200), anchor="mm")
            tdraw.text((tile_w // 2, tile_h // 2 + 15), "(Animated Graphic)", fill=(150, 150, 150), anchor="mm")
        else:
            file_path = run_dir / file_rel
            if file_path.exists():
                if shot_type == "video":
                    # Extract frame at 0.5s via ffmpeg
                    cmd = [
                        "ffmpeg",
                        "-y",
                        "-ss", "0.5",
                        "-i", str(file_path),
                        "-frames:v", "1",
                        "-f", "image2pipe",
                        "-vcodec", "png",
                        "-",
                    ]
                    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
                    if proc.returncode == 0 and proc.stdout:
                        import io
                        tile_img = Image.open(io.BytesIO(proc.stdout)).convert("RGB")
                elif shot_type in ("image", "card"):
                    tile_img = Image.open(file_path).convert("RGB")

            if not tile_img:
                tile_img = Image.new("RGB", (tile_w, tile_h), color=(30, 30, 30))

        # Resize tile to exact size
        tile_resized = tile_img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(tile_resized, (x_offset, y_offset))

        # Draw caption overlay box at bottom of tile
        box_h = 44
        caption_box = [x_offset, y_offset + tile_h - box_h, x_offset + tile_w, y_offset + tile_h]
        draw.rectangle(caption_box, fill=(0, 0, 0, 200))

        sh_idx = shot.get("shot_index", idx)
        src = shot.get("source", "unknown")
        lic = shot.get("license", "unknown")
        dur = shot.get("end", 0) - shot.get("start", 0)

        line1 = f"Shot #{sh_idx} ({dur:.1f}s) | Source: {src}"
        line2 = f"License: {lic}"
        draw.text((x_offset + 8, y_offset + tile_h - 38), line1, fill=(255, 255, 255))
        draw.text((x_offset + 8, y_offset + tile_h - 20), line2, fill=(200, 200, 200))

    sheet.save(output_path, "JPEG", quality=88)
    logger.info(f"Contact sheet saved for {scene_id} at {output_path}")


def generate_review_html(
    manifest_data: dict[str, Any],
    script_scenes: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Generates review/index.html linking contact sheets and per-shot breakdowns."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    date_str = manifest_data.get("date", "Unknown")
    shots = manifest_data.get("shots", [])

    shots_by_scene: dict[str, list[dict[str, Any]]] = {}
    for s in shots:
        shots_by_scene.setdefault(s.get("scene_id", "unknown"), []).append(s)

    html_lines = [
        "<!DOCTYPE html>",
        "<html lang='en'>",
        "<head>",
        "  <meta charset='utf-8'>",
        "  <title>Media Agent Review - " + html.escape(date_str) + "</title>",
        "  <style>",
        "    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background: #0f141c; color: #e1e4e8; margin: 0; padding: 24px; }",
        "    h1 { color: #58a6ff; margin-bottom: 8px; }",
        "    .meta { color: #8b949e; margin-bottom: 24px; font-size: 14px; }",
        "    .scene-card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; margin-bottom: 24px; padding: 18px; }",
        "    .scene-header { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid #21262d; padding-bottom: 10px; margin-bottom: 14px; }",
        "    .scene-title { font-size: 18px; font-weight: 600; color: #f0f6fc; }",
        "    .badge { padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; }",
        "    .badge-sensitive { background: #b62324; color: white; }",
        "    .badge-normal { background: #238636; color: white; }",
        "    .keywords { color: #79c0ff; font-size: 13px; margin-bottom: 12px; }",
        "    .contact-sheet { width: 100%; max-width: 960px; border-radius: 6px; border: 1px solid #30363d; margin-bottom: 14px; display: block; }",
        "    table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }",
        "    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #21262d; }",
        "    th { background: #0d1117; color: #8b949e; }",
        "    tr:hover { background: #1f242c; }",
        "    a { color: #58a6ff; text-decoration: none; }",
        "    a:hover { text-decoration: underline; }",
        "  </style>",
        "</head>",
        "<body>",
        f"  <h1>Nepal News Bot - Media Stage Review</h1>",
        f"  <div class='meta'>Run Date: <strong>{html.escape(str(date_str))}</strong> | Orientation: <strong>{html.escape(str(manifest_data.get('orientation', 'landscape')))}</strong> | FPS: <strong>{html.escape(str(manifest_data.get('fps', 30)))}</strong> | Total Shots: <strong>{len(shots)}</strong></div>",
    ]

    for scene in script_scenes:
        sc_id = scene["id"]
        sc_shots = shots_by_scene.get(sc_id, [])
        is_sens = any(s.get("sensitive_scene") for s in sc_shots)
        badge_html = "<span class='badge badge-sensitive'>SENSITIVE</span>" if is_sens else "<span class='badge badge-normal'>STANDARD</span>"
        kw_str = ", ".join(scene.get("visual_keywords", []))

        html_lines.append(f"  <div class='scene-card'>")
        html_lines.append(f"    <div class='scene-header'>")
        html_lines.append(f"      <div class='scene-title'>{sc_id}: {html.escape(scene.get('headline', ''))}</div>")
        html_lines.append(f"      <div>{badge_html}</div>")
        html_lines.append(f"    </div>")
        html_lines.append(f"    <div class='keywords'>Keywords: {html.escape(kw_str)}</div>")
        html_lines.append(f"    <img class='contact-sheet' src='{sc_id}.jpg' alt='Contact Sheet for {sc_id}'>")

        html_lines.append("    <table>")
        html_lines.append("      <thead><tr><th>#</th><th>Time (Narration)</th><th>Type</th><th>Source</th><th>License</th><th>Author</th><th>Origin</th></tr></thead>")
        html_lines.append("      <tbody>")
        for s in sc_shots:
            sh_idx = s.get("shot_index")
            t_span = f"{s.get('start', 0.0):.1f}s - {s.get('end', 0.0):.1f}s"
            typ = s.get("type")
            src = s.get("source")
            lic = s.get("license")
            author = s.get("author")
            orig = s.get("origin_url")
            orig_html = f"<a href='{html.escape(orig)}' target='_blank'>Link</a>" if orig and orig != "local" else html.escape(orig or "-")

            html_lines.append(f"        <tr><td>{sh_idx}</td><td>{html.escape(str(t_span))}</td><td>{html.escape(str(typ or ''))}</td><td>{html.escape(str(src or ''))}</td><td>{html.escape(str(lic or ''))}</td><td>{html.escape(author or '')}</td><td>{orig_html}</td></tr>")
        html_lines.append("      </tbody>")
        html_lines.append("    </table>")
        html_lines.append("  </div>")

    html_lines.extend(["</body>", "</html>"])
    output_path.write_text("\n".join(html_lines), encoding="utf-8")
    logger.info(f"Review HTML generated at {output_path}")


def draw_card_image(
    card_text: str,
    output_path: Path,
    width: int = 1920,
    height: int = 1080,
    category: str = "NEWS BRIEFING",
    quiet: bool = False,
) -> None:
    """Renders a 1920x1080 gradient card with large centered wrapped text and accents.

    If quiet is True, suppresses top-left category badge and bottom-right watermark
    so background cards do not visually collide with featured foreground cards.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Vertical gradient background via 1xH strip resized to width x height
    gradient_strip = Image.new("RGBA", (1, height))
    pixels = [
        (
            int(11 * (1 - y / height) + 20 * (y / height)),
            int(31 * (1 - y / height) + 52 * (y / height)),
            int(58 * (1 - y / height) + 90 * (y / height)),
            255,
        )
        for y in range(height)
    ]
    gradient_strip.putdata(pixels)
    img = gradient_strip.resize((width, height), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(img)

    # Amber decorative frame / accents
    margin = 80
    draw.rounded_rectangle(
        [margin, margin, width - margin, height - margin],
        radius=24,
        outline=(245, 166, 35, 200),
        width=4,
    )
    # Inner border
    draw.rounded_rectangle(
        [margin + 16, margin + 16, width - margin - 16, height - margin - 16],
        radius=16,
        outline=(255, 255, 255, 40),
        width=2,
    )

    if not quiet:
        # Accent top strip
        draw.rounded_rectangle(
            [margin + 40, margin + 40, width - margin - 40, margin + 50],
            radius=4,
            fill=(245, 166, 35, 255),
        )

    # Fonts
    font_paths = ["C:\\Windows\\Fonts\\segoeuib.ttf", "C:\\Windows\\Fonts\\arialbd.ttf"]
    scale = width / 1920.0
    main_font_size = max(24, int(56 * scale))
    font = None
    for fp in font_paths:
        if Path(fp).exists():
            try:
                font = ImageFont.truetype(fp, main_font_size)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    font_tag = None
    for fp in font_paths:
        if Path(fp).exists():
            try:
                font_tag = ImageFont.truetype(fp, 32)
                break
            except Exception:
                pass
    if font_tag is None:
        font_tag = ImageFont.load_default()

    if not quiet:
        # Small category tag
        draw.text((margin + 50, margin + 75), category.upper(), font=font_tag, fill=(245, 166, 35, 255))

        # Subtle category watermark in lower right corner (does not compete with motion overlays)
        font_watermark = None
        for fp in font_paths:
            if Path(fp).exists():
                try:
                    font_watermark = ImageFont.truetype(fp, 24)
                    break
                except Exception:
                    pass
        if font_watermark is None:
            font_watermark = ImageFont.load_default()

        wm_text = category.upper()
        wm_bbox = draw.textbbox((0, 0), wm_text, font=font_watermark)
        wm_w = wm_bbox[2] - wm_bbox[0]
        draw.text(
            (width - margin - 60 - wm_w, height - margin - 50),
            wm_text,
            font=font_watermark,
            fill=(255, 255, 255, 50),
        )

    if card_text and card_text.strip():
        import textwrap
        content_w = width - (margin * 2 + int(120 * scale))
        sample_bbox = draw.textbbox((0, 0), "A", font=font)
        char_w = max(10, sample_bbox[2] - sample_bbox[0])
        wrap_chars = max(15, int(content_w / char_w))
        lines = textwrap.wrap(card_text.strip(), width=wrap_chars)
        if not lines:
            lines = [card_text.strip()]

        line_spacing = int(18 * scale)
        line_bboxes = [draw.textbbox((0, 0), ln, font=font) for ln in lines]
        line_heights = [(bb[3] - bb[1]) for bb in line_bboxes]
        line_widths = [(bb[2] - bb[0]) for bb in line_bboxes]
        total_text_h = sum(line_heights) + line_spacing * (len(lines) - 1)

        y_start = (height - total_text_h) / 2
        if not quiet:
            y_start += int(25 * scale)

        curr_y = y_start
        for ln, lw, lh in zip(lines, line_widths, line_heights):
            curr_x = (width - lw) / 2
            shadow_off = max(1, int(2 * scale))
            draw.text((curr_x + shadow_off, curr_y + shadow_off), ln, font=font, fill=(0, 0, 0, 160))
            draw.text((curr_x, curr_y), ln, font=font, fill=(255, 255, 255, 255))
            curr_y += lh + line_spacing

    img.convert("RGB").save(output_path, "PNG")


def save_candidate_thumbnail(
    cand: Any,
    thumbs_dir: Path,
    cache_mgr: Any,
    offline: bool = False,
) -> str:
    """Saves a ~480px wide thumbnail for a candidate into thumbs_dir and returns relative path."""
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    clean_id = re.sub(r"[^\w\-.]", "_", cand.id)
    thumb_file = thumbs_dir / f"{clean_id}.jpg"
    rel_path = f"thumbs/{thumb_file.name}"

    if thumb_file.exists() and thumb_file.stat().st_size > 500:
        return rel_path

    # 1. Local file candidate
    if cand.source in ("local_library", "user-provided") or (cand.download_url and Path(cand.download_url).exists()):
        local_p = Path(cand.download_url)
        if local_p.exists():
            if cand.kind == "video":
                cmd = [
                    "ffmpeg", "-y", "-ss", "00:00:00.5", "-i", str(local_p),
                    "-vframes", "1", "-vf", "scale=480:-1", str(thumb_file),
                ]
                subprocess.run(cmd, capture_output=True)
            else:
                try:
                    with Image.open(local_p) as im:
                        im = im.convert("RGB")
                        w, h = im.size
                        new_h = max(1, int(h * 480 / w))
                        im_resized = im.resize((480, new_h), Image.Resampling.LANCZOS)
                        im_resized.save(thumb_file, "JPEG", quality=85)
                except Exception as e:
                    logger.debug(f"Pillow resize error for {local_p}: {e}")

    # 2. Remote candidate with thumbnail URL
    if not (thumb_file.exists() and thumb_file.stat().st_size > 500):
        thumb_url = getattr(cand, "thumb_url", "") or cand.extra.get("thumb_url") or cand.download_url
        if thumb_url and thumb_url.startswith("http"):
            try:
                cached_thumb = cache_mgr.download_file(thumb_url, offline=offline)
                try:
                    with Image.open(cached_thumb) as im:
                        im = im.convert("RGB")
                        w, h = im.size
                        new_h = max(1, int(h * 480 / w))
                        im_resized = im.resize((480, new_h), Image.Resampling.LANCZOS)
                        im_resized.save(thumb_file, "JPEG", quality=85)
                except Exception:
                    cmd = [
                        "ffmpeg", "-y", "-i", str(cached_thumb),
                        "-vframes", "1", "-vf", "scale=480:-1", str(thumb_file),
                    ]
                    subprocess.run(cmd, capture_output=True)
            except Exception as e:
                logger.debug(f"Failed to fetch thumb from {thumb_url}: {e}")

    # 3. Clean fallback thumbnail if download unavailable
    if not (thumb_file.exists() and thumb_file.stat().st_size > 500):
        im = Image.new("RGB", (480, 270), color=(11, 31, 58))
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 0, 480, 270], outline=(245, 166, 35), width=3)
        draw.text((20, 20), cand.source.upper(), fill=(245, 166, 35))
        title_snippet = (cand.title[:60] + "...") if len(cand.title) > 60 else cand.title
        draw.text((20, 60), title_snippet, fill=(255, 255, 255))
        draw.text((20, 220), f"License: {cand.license_id}", fill=(180, 195, 215))
        im.save(thumb_file, "JPEG", quality=85)

    return rel_path


def generate_wanted_clips_md(candidates_data: dict[str, Any], output_path: Path) -> None:
    """Writes media/review/wanted_clips.md listing shots below threshold with library suggestions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    min_rel = float(candidates_data.get("min_relevance", 0.5))
    shots = candidates_data.get("shots", [])

    lines = [
        "# Wanted Clips & Library Suggestions",
        "",
        f"The following shots had their best candidates score below the relevance threshold ({min_rel:.2f}).",
        "Consider filming or collecting media for these subjects and adding them to `data/media_library/`.",
        "",
    ]

    below_count = 0
    for sh in shots:
        best_score = float(sh.get("best_score", 0.0))
        if best_score < min_rel:
            below_count += 1
            sh_id = sh.get("shot_id")
            scene_id = sh.get("scene_id")
            sh_idx = sh.get("shot_index", 0)
            headline = sh.get("scene_headline", "")
            t_span = f"{sh.get('start', 0.0):.1f}s - {sh.get('end', 0.0):.1f}s ({sh.get('duration', 0.0):.1f}s)"
            sentences = sh.get("narration_sentences", [])
            sent_str = " ".join(sentences) if isinstance(sentences, list) else str(sentences)
            kws = sh.get("visual_keywords", [])
            kw_str = ", ".join(kws)

            lines.append(f"## {scene_id} Shot #{sh_idx}: {headline}")
            lines.append(f"- **Shot ID**: `{sh_id}`")
            lines.append(f"- **Timing**: {t_span}")
            lines.append(f"- **Narration**: \"{sent_str}\"")
            lines.append(f"- **Visual Keywords**: {kw_str}")
            lines.append(f"- **Best Candidate Score**: {best_score:.2f} (Below threshold {min_rel:.2f})")
            lines.append("- **Suggested Library Addition**:")
            lines.append(f"  - Subject: Footage or photo illustrating {headline}")
            lines.append(f"  - Recommended Keywords: {kw_str}")
            lines.append(f"  - Format: 1920x1080 Landscape MP4 (>= {sh.get('duration', 5.0):.1f}s) or high-res JPG")
            lines.append(f"  - Destination: `data/media_library/` with matching `.json` sidecar")
            lines.append("")

    if below_count == 0:
        lines.append("All shots found high-scoring candidates matching or exceeding the relevance threshold.")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Wanted clips report written to {output_path}")


def generate_library_report(library_dir: Path | str = "data/media_library") -> str:
    """Scans data/media_library/ and returns a formatted report string."""
    library_dir = Path(library_dir)
    if not library_dir.exists():
        return f"Media Library ({library_dir}): Directory does not exist."

    media_exts = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".jpg", ".jpeg", ".png", ".webp"}
    files = [f for f in library_dir.iterdir() if f.is_file() and f.suffix.lower() in media_exts]

    if not files:
        return f"Media Library ({library_dir}): 0 media files found. (Directory is empty or contains no supported media)."

    lines = [
        f"Media Library Report: {library_dir}",
        "=" * 80,
        f"{'Filename':<32} | {'Kind':<6} | {'Duration':<8} | {'Keywords'}",
        "-" * 80,
    ]

    for f in sorted(files, key=lambda x: x.name):
        sidecar = f.with_suffix(".json")
        meta = {}
        if sidecar.exists():
            try:
                with open(sidecar, "r", encoding="utf-8") as sf:
                    meta = json.load(sf)
            except Exception:
                pass

        is_video = f.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm", ".avi")
        kind_str = "Video" if is_video else "Image"
        dur_str = f"{meta.get('duration', '-')}s" if meta.get("duration") else ("Video" if is_video else "N/A")
        kws = ", ".join(meta.get("keywords", [])) if meta.get("keywords") else "No sidecar"

        lines.append(f"{f.name:<32} | {kind_str:<6} | {dur_str:<8} | {kws}")

    lines.append("=" * 80)
    lines.append(f"Total media items: {len(files)}")
    return "\n".join(lines)


# Re-export generate_picker_html from web_office.media_picker_ui for backward compatibility
from web_office.media_picker_ui import generate_picker_html

__all__ = [
    "generate_picker_html",
]
