"""Vertical broadcast frame template management and dynamic overlay generation.

Handles scaling of the master broadcast frame to 1080x1920, punching out
Box 1 (widescreen story slot) and Box 2 (anchor slot) to transparent alpha,
blanking out the hardcoded date badge, and rendering dynamic date badge overlays.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
from pathlib import Path
from typing import Any
from PIL import Image, ImageDraw, ImageFont

# Canonical dimensions for 9:16 vertical broadcast video
TEMPLATE_WIDTH = 1080
TEMPLATE_HEIGHT = 1920

# Viewport rectangles in 1080x1920 coordinates
BOX_1_RECT: dict[str, int] = {"x": 100, "y": 411, "w": 884, "h": 485}
BOX_2_RECT: dict[str, int] = {"x": 351, "y": 989, "w": 380, "h": 373}

# Calendar badge rectangles (top-right header)
DATE_BADGE_RECT: dict[str, int] = {"x": 836, "y": 170, "w": 163, "h": 46}
HEADER_CAP_RECT: dict[str, int] = {"x": 836, "y": 125, "w": 163, "h": 45}
DATE_BADGE_FULL_RECT: dict[str, int] = {"x": 836, "y": 125, "w": 163, "h": 91}

DEFAULT_SOURCE_PATH = "config/templates/vertical_news_frame.png"
DEFAULT_OVERLAY_PATH = "config/templates/vertical_frame_overlay.png"
DEFAULT_BOX_2_IMAGE_PATH = "config/templates/nepali_broadcaster.png"

# Color palette definitions
PALETTE_DEEP_RED = (133, 2, 5, 255)      # #850205
PALETTE_CRIMSON = (173, 2, 8, 255)       # #AD0208
PALETTE_WHITE = (255, 255, 255, 255)     # #FFFFFF
PALETTE_DARK_PANEL = (17, 17, 17, 240)   # #111111


def prepare_vertical_frame_overlay(
    source_path: Path | str = DEFAULT_SOURCE_PATH,
    output_path: Path | str = DEFAULT_OVERLAY_PATH,
    overwrite: bool = False,
) -> Path:
    """Scales master frame to 1080x1920 and punches out viewports to transparent alpha.

    - Primary Viewport (Box 1): x=100, y=411, w=884, h=485 punched to alpha 0
    - Secondary Viewport (Box 2): x=351, y=989, w=380, h=373 punched to alpha 0
    - Date badge white strip: x=836, y=170, w=163, h=46 blanked out to pure white
    - All other regions (red halftone map, borders, corner accents) preserved intact.
    """
    src = Path(source_path)
    out = Path(output_path)

    if not src.exists():
        raise FileNotFoundError(f"Source vertical template not found: {src}")

    if out.exists() and not overwrite:
        # Check if source is newer than output
        if out.stat().st_mtime >= src.stat().st_mtime and out.stat().st_size > 1000:
            return out

    out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(src).convert("RGBA")

    if img.size != (TEMPLATE_WIDTH, TEMPLATE_HEIGHT):
        img = img.resize((TEMPLATE_WIDTH, TEMPLATE_HEIGHT), Image.Resampling.LANCZOS)

    draw = ImageDraw.Draw(img)

    # 1. Punch out Box 1 (inclusive coordinates)
    x1, y1 = BOX_1_RECT["x"], BOX_1_RECT["y"]
    w1, h1 = BOX_1_RECT["w"], BOX_1_RECT["h"]
    draw.rectangle((x1, y1, x1 + w1 - 1, y1 + h1 - 1), fill=(0, 0, 0, 0))

    # 2. Punch out Box 2 (inclusive coordinates)
    x2, y2 = BOX_2_RECT["x"], BOX_2_RECT["y"]
    w2, h2 = BOX_2_RECT["w"], BOX_2_RECT["h"]
    draw.rectangle((x2, y2, x2 + w2 - 1, y2 + h2 - 1), fill=(0, 0, 0, 0))

    # 3. Blank out hardcoded "Dec 1" in calendar badge with solid white
    xd, yd = DATE_BADGE_RECT["x"], DATE_BADGE_RECT["y"]
    wd, hd = DATE_BADGE_RECT["w"], DATE_BADGE_RECT["h"]
    draw.rectangle((xd, yd, xd + wd - 1, yd + hd - 1), fill=(255, 255, 255, 255))

    img.save(str(out), "PNG", optimize=True)
    return out


def compute_template_hash(
    template_path: Path | str,
    box_2_path: Path | str | None = None,
) -> str:
    """Computes a deterministic SHA-256 digest of template overlay and optional box 2 image."""
    p = Path(template_path)
    h = hashlib.sha256()
    if p.exists():
        h.update(p.read_bytes())
    if box_2_path:
        b2p = Path(box_2_path)
        if b2p.exists():
            h.update(b2p.read_bytes())
    return h.hexdigest()[:16]


def get_vertical_template_path(style_config: dict[str, Any] | None = None) -> Path:
    """Returns the resolved vertical template overlay path, ensuring it is prepared on disk."""
    cfg = (style_config or {}).get("vertical_template", {})
    overlay_path_str = cfg.get("template_path", DEFAULT_OVERLAY_PATH)
    source_path_str = cfg.get("source_path", DEFAULT_SOURCE_PATH)

    overlay_path = Path(overlay_path_str)
    source_path = Path(source_path_str)

    if not overlay_path.exists() and source_path.exists():
        prepare_vertical_frame_overlay(source_path=source_path, output_path=overlay_path)

    return overlay_path


def get_box_2_image_path(style_config: dict[str, Any] | None = None) -> Path | None:
    """Returns resolved Box 2 anchor image path if configured and existing on disk."""
    cfg = (style_config or {}).get("vertical_template", {})
    b2_img_str = cfg.get("box_2_image", DEFAULT_BOX_2_IMAGE_PATH)
    if b2_img_str:
        p = Path(b2_img_str)
        if p.exists():
            return p
        # Check workspace relative
        ws_p = Path("config/templates") / Path(b2_img_str).name
        if ws_p.exists():
            return ws_p
    return None


def format_badge_date(date_str: str) -> str:
    """Formats an ISO or YYYY-MM-DD date string to short month + day (e.g. 'Dec 1')."""
    if not date_str:
        return "Dec 1"
    try:
        dt = datetime.fromisoformat(str(date_str).strip())
        return f"{dt.strftime('%b')} {dt.day}"
    except Exception:
        pass
    # Simple regex fallback for YYYY-MM-DD
    parts = str(date_str).strip().split("-")
    if len(parts) == 3:
        try:
            m_idx = int(parts[1])
            d_val = int(parts[2])
            months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            if 1 <= m_idx <= 12:
                return f"{months[m_idx - 1]} {d_val}"
        except Exception:
            pass
    return str(date_str)


def draw_date_badge(
    date_str: str,
    output_path: Path | str,
    category_label: str | None = None,
    channel_name: str | None = None,
    width: int = 163,
    height: int = 91,
    font_candidates: list[str] | None = None,
) -> Path:
    """Renders dynamic date badge overlay PNG with category header cap and formatted date strip."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 1. Red Header Cap (top 45px: y=0..45)
    cap_h = 45
    draw.rounded_rectangle((0, 0, width, cap_h), radius=4, fill=PALETTE_CRIMSON)

    # Resolve header cap label: category > short channel tag > "BRIEFING"
    raw_label = category_label or channel_name or "BRIEFING"
    # Clean label to short single token if too long
    clean_label = raw_label.strip().upper()
    if len(clean_label) > 12:
        words = clean_label.split()
        clean_label = words[0] if words else "BRIEFING"
    if len(clean_label) > 10:
        clean_label = clean_label[:9] + "…"

    # Load font for cap
    font_cap = None
    if font_candidates:
        for fc in font_candidates:
            if Path(fc).exists():
                try:
                    font_cap = ImageFont.truetype(fc, 18)
                    break
                except Exception:
                    continue
    if font_cap is None:
        try:
            font_cap = ImageFont.load_default(size=18)
        except Exception:
            font_cap = ImageFont.load_default()

    bbox_cap = font_cap.getbbox(clean_label)
    tw_cap = bbox_cap[2] - bbox_cap[0]
    th_cap = bbox_cap[3] - bbox_cap[1]
    tx_cap = max(2, (width - tw_cap) // 2)
    ty_cap = max(2, (cap_h - th_cap) // 2 - 2)
    draw.text((tx_cap, ty_cap), clean_label, font=font_cap, fill=PALETTE_WHITE)

    # 2. Date Strip (bottom 46px: y=45..91)
    strip_y0 = cap_h
    draw.rectangle((0, strip_y0, width, height), fill=PALETTE_WHITE)

    formatted_date = format_badge_date(date_str)

    # Load bold font for date
    font_date = None
    if font_candidates:
        for fc in font_candidates:
            if Path(fc).exists():
                try:
                    font_date = ImageFont.truetype(fc, 24)
                    break
                except Exception:
                    continue
    if font_date is None:
        try:
            font_date = ImageFont.load_default(size=24)
        except Exception:
            font_date = ImageFont.load_default()

    bbox_d = font_date.getbbox(formatted_date)
    tw_d = bbox_d[2] - bbox_d[0]
    th_d = bbox_d[3] - bbox_d[1]
    tx_d = max(2, (width - tw_d) // 2)
    ty_d = max(strip_y0 + 2, strip_y0 + ((height - strip_y0) - th_d) // 2 - 2)
    draw.text((tx_d, ty_d), formatted_date, font=font_date, fill=(17, 17, 17, 255))

    img.save(str(out), "PNG")
    return out


def build_vertical_scene_stage(
    sc: dict[str, Any],
    fps: int,
    target_res: tuple[int, int],
    run_dir: Path,
    style_config: dict[str, Any],
    scale_factor: float | tuple[float, float] = 1.0,
    inputs: list[str] | None = None,
    filter_parts: list[str] | None = None,
    start_in_idx: int = 0,
) -> tuple[str, int]:
    """Builds FFmpeg filtergraph stage for 9:16 vertical broadcast frame compositing.

    Layer Order:
    1) Base canvas (dark panel #111111)
    2) Primary story B-roll/image cropped to fill Box 1 (884x485) with zoom motion
    3) Secondary content in Box 2 (380x373 anchor slot placeholder)
    4) RGBA broadcast frame overlay on top masking both viewports with crisp borders
    Outputs stream name '[sc_bg]' and updated input index for subsequent overlays.
    """
    if inputs is None:
        inputs = []
    if filter_parts is None:
        filter_parts = []

    scale_x = float(scale_factor) if isinstance(scale_factor, (int, float)) else float(scale_factor[0])
    scale_y = float(scale_factor) if isinstance(scale_factor, (int, float)) else float(scale_factor[1])
    needs_scale = (abs(scale_x - 1.0) > 1e-3 or abs(scale_y - 1.0) > 1e-3)
    tw, th = target_res
    sc_dur = float(sc.get("end", 5.0)) - float(sc.get("start", 0.0))
    shots = sc.get("shots", [])

    b1_x = int(round(BOX_1_RECT["x"] * scale_x))
    b1_y = int(round(BOX_1_RECT["y"] * scale_y))
    b1_w = int(round(BOX_1_RECT["w"] * scale_x))
    b1_h = int(round(BOX_1_RECT["h"] * scale_y))

    b2_x = int(round(BOX_2_RECT["x"] * scale_x))
    b2_y = int(round(BOX_2_RECT["y"] * scale_y))
    b2_w = int(round(BOX_2_RECT["w"] * scale_x))
    b2_h = int(round(BOX_2_RECT["h"] * scale_y))

    # Layer 1: Base canvas (dark panel #111111)
    filter_parts.append(f"color=c=0x111111:s={tw}x{th}:d={sc_dur:.3f}:r={fps}[base_bg];")

    # Layer 2: Box 1 shot(s)
    if not shots:
        filter_parts.append(f"color=c=0x111111:s={b1_w}x{b1_h}:d={sc_dur:.3f}:r={fps}[b1_stream];")
        b1_stream = "[b1_stream]"
    else:
        still_zoom_cfg = style_config.get("transitions", {}).get("still_zoom", {})
        slow_zoom_enabled = bool(still_zoom_cfg.get("slow_zoom", True))
        start_scale = float(still_zoom_cfg.get("start_scale", 1.00))
        end_scale = float(still_zoom_cfg.get("end_scale", 1.08))

        for idx, shot in enumerate(shots):
            shot_in_idx = start_in_idx + idx
            shot_rel = shot.get("file")
            shot_path = (run_dir / shot_rel) if shot_rel else None
            has_file = shot_path is not None and shot_path.exists()
            is_image = has_file and (
                shot.get("type") in ("image", "card")
                or str(shot_path).lower().endswith((".jpg", ".jpeg", ".png"))
            )
            shot_dur = float(shot.get("duration", sc_dur))
            shot_frames = max(1, int(round(shot_dur * fps)))

            if not has_file:
                inputs.extend(["-f", "lavfi", "-i", f"color=c=0x111111:s={b1_w}x{b1_h}:d={shot_dur:.3f}:r={fps}"])
                filter_parts.append(
                    f"[{shot_in_idx}:v]scale={b1_w}:{b1_h},fps={fps},trim=duration={shot_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p[b1_shot_{idx}];"
                )
            else:
                if is_image:
                    inputs.extend(["-loop", "1", "-i", str(shot_path)])
                    motion_name = shot.get("motion")
                    sb1_w = int(round(b1_w * 1.25 / 2.0)) * 2
                    sb1_h = int(round(b1_h * 1.25 / 2.0)) * 2
                    if slow_zoom_enabled and shot_frames > 1 and motion_name not in ("none", None):
                        scale_delta = end_scale - start_scale
                        denom = max(1, shot_frames - 1)
                        if motion_name == "zoom_out":
                            z_expr = f"{end_scale:.4f}-{scale_delta:.4f}*(on/{denom})"
                        else:
                            z_expr = f"{start_scale:.4f}+{scale_delta:.4f}*(on/{denom})"
                        filter_parts.append(
                            f"[{shot_in_idx}:v]scale={sb1_w}:{sb1_h}:force_original_aspect_ratio=increase,crop={sb1_w}:{sb1_h},setsar=1,"
                            f"zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={shot_frames}:s={b1_w}x{b1_h}:fps={fps},"
                            f"scale={b1_w}:{b1_h}:flags=lanczos,trim=duration={shot_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p[b1_shot_{idx}];"
                        )
                    else:
                        filter_parts.append(
                            f"[{shot_in_idx}:v]scale={b1_w}:{b1_h}:force_original_aspect_ratio=increase,crop={b1_w}:{b1_h},setsar=1,fps={fps},"
                            f"trim=duration={shot_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p[b1_shot_{idx}];"
                        )
                else:
                    inputs.extend(["-stream_loop", "-1", "-i", str(shot_path)])
                    filter_parts.append(
                        f"[{shot_in_idx}:v]scale={b1_w}:{b1_h}:force_original_aspect_ratio=increase,crop={b1_w}:{b1_h},setsar=1,fps={fps},"
                        f"trim=duration={shot_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p[b1_shot_{idx}];"
                    )

        if len(shots) == 1:
            b1_stream = "[b1_shot_0]"
        else:
            concat_inputs = "".join(f"[b1_shot_{i}]" for i in range(len(shots)))
            filter_parts.append(f"{concat_inputs}concat=n={len(shots)}:v=1:a=0[b1_stream];")
            b1_stream = "[b1_stream]"

    filter_parts.append(f"[base_bg]{b1_stream}overlay=x={b1_x}:y={b1_y}[stage_b1];")

    # Layer 3: Box 2 slot (anchor broadcaster slot)
    b2_img_path = get_box_2_image_path(style_config)
    curr_idx = start_in_idx + (len(shots) if shots else 0)

    if b2_img_path and b2_img_path.exists():
        b2_in_idx = curr_idx
        curr_idx += 1
        inputs.extend(["-loop", "1", "-i", str(b2_img_path)])
        filter_parts.append(
            f"[{b2_in_idx}:v]scale={b2_w}:{b2_h}:force_original_aspect_ratio=increase,crop={b2_w}:{b2_h},setsar=1,fps={fps},"
            f"trim=duration={sc_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p[b2_stream];"
        )
    else:
        filter_parts.append(f"color=c=0x111111:s={b2_w}x{b2_h}:d={sc_dur:.3f}:r={fps}[b2_stream];")

    filter_parts.append(f"[stage_b1][b2_stream]overlay=x={b2_x}:y={b2_y}[stage_b2];")

    # Layer 4: Broadcast frame overlay
    tpl_in_idx = curr_idx
    tpl_path = get_vertical_template_path(style_config)
    if not tpl_path.exists():
        repo_tpl = Path("config/templates/vertical_frame_overlay.png")
        if repo_tpl.exists():
            tpl_path = repo_tpl
        else:
            tpl_path = prepare_vertical_frame_overlay(output_path=tpl_path)

    inputs.extend(["-loop", "1", "-i", str(tpl_path)])
    if needs_scale:
        filter_parts.append(f"[{tpl_in_idx}:v]scale={tw}:{th},format=rgba,trim=duration={sc_dur:.3f},setpts=PTS-STARTPTS[tpl_ov];")
    else:
        filter_parts.append(f"[{tpl_in_idx}:v]format=rgba,trim=duration={sc_dur:.3f},setpts=PTS-STARTPTS[tpl_ov];")
    filter_parts.append(f"[stage_b2][tpl_ov]overlay=0:0[sc_bg];")

    return "[sc_bg]", tpl_in_idx + 1

