"""Motion graphics generation utilities: Pillow overlay generation and ASS subtitle creation."""
from datetime import datetime
import logging
from pathlib import Path
import re
from typing import Any
from PIL import Image, ImageDraw, ImageFont
import PIL.features
import yaml

from src.utils.vertical_template import draw_date_badge, format_badge_date

logger = logging.getLogger(__name__)

# Check Raqm / HarfBuzz text shaping feature at startup
try:
    if not PIL.features.check("raqm"):
        logger.warning(
            "Pillow 'raqm' (HarfBuzz text shaping) is not available; "
            "Devanagari text and complex conjuncts will be rendered with basic freetype without advanced shaping."
        )
except Exception as _e:
    logger.warning("Could not check Pillow 'raqm' feature: %s", _e)

DEFAULT_PRIMARY_FONTS = [
    "C:\\Windows\\Fonts\\NirmalaB.ttf",
    "C:\\Windows\\Fonts\\Nirmala.ttc",
    "C:\\Windows\\Fonts\\segoeuib.ttf",
    "C:\\Windows\\Fonts\\arialbd.ttf",
]
DEFAULT_REGULAR_FONTS = [
    "C:\\Windows\\Fonts\\Nirmala.ttf",
    "C:\\Windows\\Fonts\\Nirmala.ttc",
    "C:\\Windows\\Fonts\\segoeui.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
]


def get_palette(style_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Loads broadcast color palette from config/style.yaml or style_config.

    Default red/white broadcast color palette:
    - Deep red: #850205 (133, 2, 5)
    - Crimson: #AD0208 (173, 2, 8)
    - White text: #FFFFFF (255, 255, 255)
    - Dark panel: #111111 (17, 17, 17)
    """
    cfg = style_config or {}
    pal = cfg.get("palette")
    if not pal:
        try:
            style_path = Path("config/style.yaml")
            if style_path.exists():
                loaded = yaml.safe_load(style_path.read_text(encoding="utf-8")) or {}
                pal = loaded.get("palette", {})
        except Exception:
            pal = {}

    def _hex_to_rgb(h: Any, default: tuple[int, int, int]) -> tuple[int, int, int]:
        if not h or not isinstance(h, str) or not h.startswith("#"):
            return default
        try:
            v = h.lstrip("#")
            if len(v) == 6:
                return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)
        except Exception:
            pass
        return default

    deep_red_rgb = _hex_to_rgb(pal.get("deep_red"), (133, 2, 5))
    crimson_rgb = _hex_to_rgb(pal.get("crimson"), (173, 2, 8))
    white_rgb = _hex_to_rgb(pal.get("white_text") or pal.get("white"), (255, 255, 255))
    dark_panel_rgb = _hex_to_rgb(pal.get("dark_panel"), (17, 17, 17))

    return {
        "deep_red": deep_red_rgb,
        "crimson": crimson_rgb,
        "white": white_rgb,
        "dark_panel": dark_panel_rgb,
        "dark_panel_rgba": tuple(pal.get("dark_panel_rgba", (*dark_panel_rgb, 240))),
        "deep_red_rgba": tuple(pal.get("deep_red_rgba", (*deep_red_rgb, 255))),
        "crimson_rgba": tuple(pal.get("crimson_rgba", (*crimson_rgb, 255))),
        "white_rgba": tuple(pal.get("white_rgba", (*white_rgb, 255))),
        "test_tag_bg": tuple(pal.get("test_tag_bg", (*crimson_rgb, 235))),
        "illustrative_tag_bg": tuple(pal.get("illustrative_tag_bg", (*dark_panel_rgb, 220))),
    }


def get_font_candidates(regular: bool = False) -> list[str]:
    """Loads font candidates from config/style.yaml or returns defaults with Nirmala UI Devanagari support."""
    try:
        style_path = Path("config/style.yaml")
        if style_path.exists():
            cfg = yaml.safe_load(style_path.read_text(encoding="utf-8")) or {}
            key = "regular_candidates" if regular else "primary_candidates"
            fonts_cfg = cfg.get("fonts", {}).get(key)
            if fonts_cfg and isinstance(fonts_cfg, list):
                return [str(c) for c in fonts_cfg]
    except Exception:
        pass
    return DEFAULT_REGULAR_FONTS if regular else DEFAULT_PRIMARY_FONTS


def get_font_path(font_path_candidates: list[str] | None = None, regular: bool = False) -> str | None:
    """Finds the first existing font file path from candidates or config/style.yaml."""
    candidates = font_path_candidates or get_font_candidates(regular=regular)
    for path_str in candidates:
        p = Path(path_str)
        if p.exists():
            return str(p)
    return None


def get_font(font_path_candidates: list[str] | None, size: int) -> ImageFont.FreeTypeFont:
    """Attempts to load the first available font candidate, falling back to default."""
    candidates = font_path_candidates or get_font_candidates(regular=False)
    for path_str in candidates:
        p = Path(path_str)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                continue
    # Fallback to default
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def wrap_text(text: str, font: ImageFont.ImageFont, max_width: int, max_lines: int = 2) -> list[str]:
    """Wraps text into up to max_lines lines respecting max_width in pixels.

    Guarantees no word loss across allowed lines, cleanly truncates the final line
    with a single ellipsis if it overflows, and handles long unbreakable tokens.
    """
    words = text.strip().split()
    if not words or max_lines < 1:
        return []

    lines: list[str] = []
    current_line: list[str] = []

    for word in words:
        test_line = " ".join(current_line + [word]) if current_line else word
        bbox = font.getbbox(test_line)
        w = bbox[2] - bbox[0]

        if w <= max_width:
            current_line.append(word)
        else:
            if len(lines) == max_lines - 1:
                # We are at the final allowed line, break to pack remaining words
                break
            if current_line:
                lines.append(" ".join(current_line))
                current_line = [word]
            else:
                trunc = word
                while font.getbbox(trunc + "…")[2] - font.getbbox(trunc + "…")[0] > max_width and len(trunc) > 1:
                    trunc = trunc[:-1]
                lines.append(trunc + "…")
                current_line = []

    if len(lines) < max_lines:
        consumed_count = sum(len(ln.replace("…", "").split()) for ln in lines)
        remaining_words = words[consumed_count:]
        if remaining_words:
            final_line = " ".join(remaining_words)
            if font.getbbox(final_line)[2] - font.getbbox(final_line)[0] > max_width:
                while font.getbbox(final_line + "…")[2] - font.getbbox(final_line + "…")[0] > max_width and len(final_line) > 1:
                    final_line = final_line[:-1].rstrip()
                final_line = final_line.rstrip(". ,;:") + "…"
            lines.append(final_line)

    return lines

    return lines[:max_lines]


def draw_rounded_panel(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int, int],
    border_color: tuple[int, int, int, int] | None = None,
    border_width: int = 0,
) -> None:
    """Draws a rounded rectangle with optional border."""
    draw.rounded_rectangle(rect, radius=radius, fill=fill, outline=border_color, width=border_width)


def draw_title_card(
    channel_name: str,
    date_str: str,
    output_path: Path,
    width: int = 1400,
    height: int = 460,
    font_candidates: list[str] | None = None,
    style_config: dict[str, Any] | None = None,
) -> None:
    """Draws intro title card PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pal = get_palette(style_config)
    bg_color = pal["dark_panel_rgba"]
    border_color = pal["crimson_rgba"]
    is_compact = (width < 1100 or height < 500)
    draw_rounded_panel(draw, (0, 0, width, height), radius=20 if is_compact else 24, fill=bg_color, border_color=border_color, border_width=3)

    # Accent top strip
    draw.rounded_rectangle((20, 12, width - 20, 20), radius=4, fill=pal["crimson_rgba"])

    fonts = font_candidates or get_font_candidates(regular=False)
    font_channel = get_font(fonts, 36 if is_compact else 50)
    font_title = get_font(fonts, 28 if is_compact else 40)
    font_date = get_font(fonts, 22 if is_compact else 32)
    font_note = get_font(fonts, 18 if is_compact else 24)
    max_w = width - (80 if is_compact else 120)

    try:
        dt = datetime.fromisoformat(date_str)
        date_display = dt.strftime("%A, %B ") + str(dt.day) + dt.strftime(", %Y")
    except Exception:
        date_display = date_str

    x_margin = 40 if is_compact else 60
    chan_lines = wrap_text(channel_name.upper(), font_channel, max_width=max_w, max_lines=1)
    y_chan = 42 if is_compact else 60
    draw.text((x_margin, y_chan), chan_lines[0] if chan_lines else channel_name.upper(), font=font_channel, fill=pal["crimson_rgba"])

    y_title = 115 if is_compact else 155
    draw.text((x_margin, y_title), "TODAY'S TOP STORIES", font=font_title, fill=pal["white_rgba"])

    y_line = 175 if is_compact else 235
    draw.line((x_margin, y_line, width - x_margin, y_line), fill=(255, 255, 255, 60), width=2)

    y_date = 205 if is_compact else 275
    date_lines = wrap_text(date_display, font_date, max_width=max_w, max_lines=1)
    draw.text((x_margin, y_date), date_lines[0] if date_lines else date_display, font=font_date, fill=(225, 230, 240, 255))

    note_text = "Independent daily coverage powered by verified news sources."
    note_lines = wrap_text(note_text, font_note, max_width=max_w, max_lines=2)
    y_note = (height - 80) if is_compact else (360 if len(note_lines) == 1 else 345)
    for n_line in note_lines:
        draw.text((x_margin, y_note), n_line, font=font_note, fill=(190, 200, 215, 220))
        y_note += 24 if is_compact else 28

    img.save(str(output_path), "PNG")


def draw_lower_third(
    headline: str,
    source_text: str,
    output_path: Path,
    width: int = 1320,
    height: int = 155,
    font_candidates: list[str] | None = None,
    style_config: dict[str, Any] | None = None,
) -> None:
    """Draws story scene lower third with headline and mandatory news source attribution."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pal = get_palette(style_config)
    bg_color = pal["dark_panel_rgba"]
    is_short = height <= 140
    draw_rounded_panel(draw, (0, 0, width, height), radius=14 if is_short else 16, fill=bg_color)

    accent_bar = (0, 0, 10 if is_short else 12, height)
    draw.rounded_rectangle(accent_bar, radius=5, fill=pal["crimson_rgba"])

    fonts = font_candidates or get_font_candidates(regular=False)
    font_headline = get_font(fonts, 26 if is_short else 34)
    font_source = get_font(fonts, 18 if is_short else 23)

    max_text_w = width - (48 if is_short else 60)
    headline_lines = wrap_text(headline, font_headline, max_width=max_text_w, max_lines=2)

    x_text = 28 if is_short else 36
    y_pos = 12 if is_short else 16
    line_step = 32 if is_short else 42
    for line in headline_lines:
        draw.text((x_text, y_pos), line, font=font_headline, fill=pal["white_rgba"])
        y_pos += line_step

    credit_line = source_text if source_text.lower().startswith("source:") else f"Source: {source_text}"
    wrapped_credit = wrap_text(credit_line, font_source, max_width=max_text_w, max_lines=1)
    credit_display = wrapped_credit[0] if wrapped_credit else credit_line
    draw.text((x_text, height - (28 if is_short else 38)), credit_display, font=font_source, fill=pal["crimson_rgba"])

    img.save(str(output_path), "PNG")


def draw_illustrative_tag(
    output_path: Path,
    width: int = 284,
    height: int = 44,
    font_candidates: list[str] | None = None,
    style_config: dict[str, Any] | None = None,
) -> None:
    """Draws small 'Illustrative visuals' corner tag."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pal = get_palette(style_config)
    bg_color = pal["illustrative_tag_bg"]
    draw_rounded_panel(draw, (0, 0, width, height), radius=10, fill=bg_color)

    fonts = font_candidates or get_font_candidates(regular=False)
    font = get_font(fonts, 20)

    # Dot
    draw.ellipse((14, 18, 22, 26), fill=pal["crimson_rgba"])
    # Text
    draw.text((32, 10), "Illustrative visuals", font=font, fill=pal["white_rgba"])

    img.save(str(output_path), "PNG")


def draw_test_run_tag(
    output_path: Path,
    width: int = 180,
    height: int = 44,
    font_candidates: list[str] | None = None,
    style_config: dict[str, Any] | None = None,
) -> None:
    """Draws small 'TEST RUN' tag for test pipeline executions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pal = get_palette(style_config)
    bg_color = pal["test_tag_bg"]
    draw_rounded_panel(draw, (0, 0, width, height), radius=10, fill=bg_color)

    fonts = font_candidates or get_font_candidates(regular=False)
    font = get_font(fonts, 22)

    bbox = font.getbbox("TEST RUN")
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (width - tw) // 2
    ty = (height - th) // 2 - 2

    draw.text((tx, ty), "TEST RUN", font=font, fill=pal["white_rgba"])
    img.save(str(output_path), "PNG")


def draw_outro_card(
    channel_name: str,
    output_path: Path,
    width: int = 1400,
    height: int = 460,
    disclose_synthetic_voice: bool = True,
    font_candidates: list[str] | None = None,
    style_config: dict[str, Any] | None = None,
) -> None:
    """Draws outro card PNG with mandatory AI-voice disclosure and stock footage notice."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pal = get_palette(style_config)
    bg_color = pal["dark_panel_rgba"]
    border_color = pal["crimson_rgba"]
    is_compact = (width < 1100 or height < 500)
    draw_rounded_panel(draw, (0, 0, width, height), radius=20 if is_compact else 24, fill=bg_color, border_color=border_color, border_width=3)

    # Accent top strip
    draw.rounded_rectangle((20, 12, width - 20, 20), radius=4, fill=pal["crimson_rgba"])

    fonts = font_candidates or get_font_candidates(regular=False)
    font_channel = get_font(fonts, 36 if is_compact else 50)
    font_title = get_font(fonts, 28 if is_compact else 40)
    font_desc = get_font(fonts, 18 if is_compact else 24)
    max_w = width - (80 if is_compact else 120)
    x_margin = 40 if is_compact else 60

    chan_lines = wrap_text(channel_name.upper(), font_channel, max_width=max_w, max_lines=1)
    y_chan = 42 if is_compact else 60
    draw.text((x_margin, y_chan), chan_lines[0] if chan_lines else channel_name.upper(), font=font_channel, fill=pal["crimson_rgba"])

    y_title = 115 if is_compact else 155
    draw.text((x_margin, y_title), "THANKS FOR WATCHING", font=font_title, fill=pal["white_rgba"])

    y_line = 175 if is_compact else 235
    draw.line((x_margin, y_line, width - x_margin, y_line), fill=(255, 255, 255, 60), width=2)

    if disclose_synthetic_voice:
        line1 = "Narration: AI-generated voice. Footage: stock and archive, illustrative."
        line2 = "See description for full journalist credits and source article links."
        all_desc_lines = wrap_text(line1, font_desc, max_width=max_w, max_lines=2) + wrap_text(line2, font_desc, max_width=max_w, max_lines=2)
    else:
        line = "See description for full journalist credits and source article links."
        all_desc_lines = wrap_text(line, font_desc, max_width=max_w, max_lines=2)

    y_desc = 205 if is_compact else 275
    for d_line in all_desc_lines[:3]:
        draw.text((x_margin, y_desc), d_line, font=font_desc, fill=(190, 200, 215, 220))
        y_desc += 26 if is_compact else 32

    img.save(str(output_path), "PNG")


def format_ass_time(sec: float) -> str:
    """Formats seconds into ASS timestamp H:MM:SS.cc (centiseconds)."""
    total_cs = max(0, int(round(sec * 100.0)))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    """Escapes braces and backslashes for ASS subtitle format and converts newlines to \\N."""
    # Replace backslashes first
    t = text.replace("\\", "")
    # Remove or escape curly braces (override tags in ASS)
    t = t.replace("{", "\\{").replace("}", "\\}")
    # Replace newlines with ASS \N
    t = re.sub(r"\r?\n", r"\\N", t)
    return t


def generate_ass_subtitles(
    captions: list[dict[str, Any]],
    output_path: Path,
    resolution: tuple[int, int] = (1920, 1080),
    font_size: int = 54,
    margin_v: int = 70,
    font_name: str = "Arial",
    highlight_color: str = "#F5A623",
    box_rgba: list[int] | None = None,
    border_style: int = 1,
) -> None:
    """Generates an Advanced SubStation Alpha (.ass) subtitle file positioned in the caption band."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rx, ry = resolution

    back_colour = "&H80000000"
    if box_rgba and len(box_rgba) >= 4:
        r, g, b, a = box_rgba[:4]
        ass_a = max(0, min(255, 255 - int(a)))
        back_colour = f"&H{ass_a:02X}{int(b):02X}{int(g):02X}{int(r):02X}"

    sec_colour = "&H000000FF"
    if highlight_color and highlight_color.startswith("#") and len(highlight_color) == 7:
        hr, hg, hb = highlight_color[1:3], highlight_color[3:5], highlight_color[5:7]
        sec_colour = f"&H00{hb}{hg}{hr}".upper()

    header = f"""[Script Info]
Title: Nepal Daily Briefing Captions
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: {rx}
PlayResY: {ry}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},&H00FFFFFF,{sec_colour},&H00000000,{back_colour},-1,0,0,0,100,100,0,0,{border_style},3.5,1.0,2,40,40,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    dialogues: list[str] = []
    for cap in captions:
        start_str = format_ass_time(float(cap["start"]))
        end_str = format_ass_time(float(cap["end"]))
        escaped_txt = escape_ass_text(cap["text"])
        dialogues.append(f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{escaped_txt}")

    full_ass = header + "\n".join(dialogues) + "\n"
    output_path.write_text(full_ass, encoding="utf-8")


def clean_stat_label(label: str, value: str | None = None) -> str:
    """Cleans stat card label to entity/topic, stripping duplicate numeric phrases."""
    cleaned = label.strip()
    if value:
        val_clean = re.sub(r"[^\w\.\%\$]", "", value).strip()
        if val_clean:
            cleaned = re.sub(re.escape(val_clean), "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\s*[\$\€\£\¥]?\d+(?:\.\d+)?%?\s*[:\-\–]?\s*", "", cleaned)
    cleaned = re.sub(r"\s*[:\-\–]?\s*[\$\€\£\¥]?\d+(?:\.\d+)?%?\s*$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(". ,;:-– ")
    return cleaned if cleaned else label.strip()


def draw_stat_callout(
    stat_value: str,
    stat_label: str,
    stat_delta: str | None,
    source_credit: str,
    output_path: Path,
    width: int = 1400,
    height: int = 520,
    font_candidates: list[str] | None = None,
    style_config: dict[str, Any] | None = None,
) -> None:
    """Draws a high-impact broadcast statistic card (Shotcraft stat_callout recipe)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pal = get_palette(style_config)
    bg_color = pal["dark_panel_rgba"]
    border_color = pal["crimson_rgba"]
    is_compact = (width < 1100 or height < 500)
    draw_rounded_panel(draw, (0, 0, width, height), radius=20 if is_compact else 24, fill=bg_color, border_color=border_color, border_width=3)

    # Accent top strip
    draw.rounded_rectangle((20, 12, width - 20, 20), radius=4, fill=pal["crimson_rgba"])

    fonts = font_candidates or get_font_candidates(regular=False)
    regular_fonts = get_font_candidates(regular=True)
    font_val = get_font(fonts, 56 if is_compact else 80)
    font_delta = get_font(fonts, 22 if is_compact else 32)
    font_label = get_font(fonts, 24 if is_compact else 38)
    font_credit = get_font(regular_fonts, 18 if is_compact else 24)
    x_margin = 40 if is_compact else 64

    val_bbox = font_val.getbbox(stat_value)
    val_w = val_bbox[2] - val_bbox[0]

    is_stacked = is_compact or (x_margin + val_w + 32 + 240 > width - x_margin)
    if not is_stacked:
        draw.text((x_margin, 60), stat_value, font=font_val, fill=pal["white_rgba"])
        badge_x = min(width - 340, x_margin + val_w + 32)
        if stat_delta:
            delta_bg = (40, 167, 69, 220) if ("+" in stat_delta or "▲" in stat_delta) else pal["crimson_rgba"]
            draw.rounded_rectangle((badge_x, 90, badge_x + 240, 142), radius=12, fill=delta_bg)
            draw.text((badge_x + 18, 98), stat_delta, font=font_delta, fill=pal["white_rgba"])
        y_div = 175
    else:
        y_val = 36 if is_compact else 50
        draw.text((x_margin, y_val), stat_value, font=font_val, fill=pal["white_rgba"])
        if stat_delta:
            delta_bg = (40, 167, 69, 220) if ("+" in stat_delta or "▲" in stat_delta) else pal["crimson_rgba"]
            badge_w = min(220 if is_compact else 240, width - (x_margin * 2))
            b_top = (y_val + 70) if is_compact else 130
            b_bot = (b_top + 38) if is_compact else 175
            draw.rounded_rectangle((x_margin, b_top, x_margin + badge_w, b_bot), radius=8 if is_compact else 10, fill=delta_bg)
            draw.text((x_margin + 12, b_top + (6 if is_compact else 7)), stat_delta, font=font_delta, fill=pal["white_rgba"])
            y_div = (b_bot + 16) if is_compact else 195
        else:
            y_div = (y_val + 80) if is_compact else 150

    draw.line((x_margin, y_div, width - x_margin, y_div), fill=(255, 255, 255, 50), width=2)

    cleaned_label = clean_stat_label(stat_label, stat_value)
    label_lines = wrap_text(cleaned_label.upper(), font_label, max_width=width - (x_margin * 2), max_lines=2)
    y_text = y_div + (14 if is_compact else 20)
    for line in label_lines:
        draw.text((x_margin, y_text), line, font=font_label, fill=pal["crimson_rgba"])
        y_text += 34 if is_compact else 42

    credit_str = source_credit if source_credit.lower().startswith("source:") else f"Source: {source_credit}"
    credit_wrapped = wrap_text(credit_str, font_credit, max_width=width - (x_margin * 2), max_lines=1)
    draw.text((x_margin, height - (38 if is_compact else 50)), credit_wrapped[0] if credit_wrapped else credit_str, font=font_credit, fill=(180, 200, 220, 240))

    img.save(str(output_path), "PNG")


def draw_headline_split(
    kicker: str,
    headline: str,
    bullets: list[str],
    source_credit: str,
    output_path: Path,
    width: int = 760,
    height: int = 760,
    font_candidates: list[str] | None = None,
    style_config: dict[str, Any] | None = None,
) -> None:
    """Draws a vertical split-screen briefing panel (Shotcraft headline_split recipe)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pal = get_palette(style_config)
    bg_color = pal["dark_panel_rgba"]
    border_color = pal["crimson_rgba"]
    is_compact = (height < 500 or width < 900)
    draw_rounded_panel(draw, (0, 0, width, height), radius=18 if is_compact else 24, fill=bg_color, border_color=border_color, border_width=3)

    # Left accent indicator bar
    draw.rounded_rectangle((12 if is_compact else 16, 20 if is_compact else 24, 20 if is_compact else 24, height - (20 if is_compact else 24)), radius=4, fill=pal["crimson_rgba"])

    fonts = font_candidates or get_font_candidates(regular=False)
    regular_fonts = get_font_candidates(regular=True)
    font_kicker = get_font(fonts, 22 if is_compact else 28)
    font_hl = get_font(fonts, 26 if is_compact else 38)
    font_bullet = get_font(regular_fonts, 20 if is_compact else 26)
    font_credit = get_font(regular_fonts, 18 if is_compact else 22)

    x_margin = 38 if is_compact else 56
    # Kicker tag
    y_pos = 28 if is_compact else 40
    draw.text((x_margin, y_pos), kicker.upper(), font=font_kicker, fill=pal["crimson_rgba"])

    # Headline
    hl_lines = wrap_text(headline, font_hl, max_width=width - (x_margin + 30), max_lines=2 if is_compact else 3)
    y_pos = (y_pos + 32) if is_compact else 90
    for line in hl_lines:
        draw.text((x_margin, y_pos), line, font=font_hl, fill=pal["white_rgba"])
        y_pos += 34 if is_compact else 48

    # Separator
    y_pos += 10 if is_compact else 16
    draw.line((x_margin, y_pos, width - x_margin, y_pos), fill=(255, 255, 255, 50), width=2)
    y_pos += 16 if is_compact else 30

    # Bullets (up to 3)
    for b in bullets[:3]:
        bullet_lines = wrap_text(b, font_bullet, max_width=width - (x_margin + 50), max_lines=2)
        d_size = 6 if is_compact else 8
        draw.polygon([
            (x_margin + 2, y_pos + 8),
            (x_margin + 2 + d_size, y_pos + 8 - d_size),
            (x_margin + 2 + (d_size * 2), y_pos + 8),
            (x_margin + 2 + d_size, y_pos + 8 + d_size),
        ], fill=pal["crimson_rgba"])
        for bl in bullet_lines:
            draw.text((x_margin + 24, y_pos), bl, font=font_bullet, fill=(225, 235, 245, 255))
            y_pos += 26 if is_compact else 36
        y_pos += 8 if is_compact else 14

    credit_str = source_credit if source_credit.lower().startswith("source:") else f"Source: {source_credit}"
    draw.text((x_margin, height - (38 if is_compact else 52)), credit_str, font=font_credit, fill=(180, 200, 220, 240))

    img.save(str(output_path), "PNG")


def draw_quote_card(
    quote_text: str,
    speaker_name: str,
    speaker_title: str | None,
    source_credit: str,
    output_path: Path,
    width: int = 1400,
    height: int = 520,
    font_candidates: list[str] | None = None,
    style_config: dict[str, Any] | None = None,
) -> None:
    """Draws an authoritative quote card (Shotcraft quote_focus recipe)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pal = get_palette(style_config)
    bg_color = pal["dark_panel_rgba"]
    border_color = pal["crimson_rgba"]
    is_compact = (height < 500 or width < 1100)
    draw_rounded_panel(draw, (0, 0, width, height), radius=18 if is_compact else 24, fill=bg_color, border_color=border_color, border_width=3)

    # Top accent bar
    draw.rounded_rectangle((20, 12, width - 20, 20), radius=4, fill=pal["crimson_rgba"])

    fonts = font_candidates or get_font_candidates(regular=False)
    regular_fonts = get_font_candidates(regular=True)
    font_glyph = get_font(fonts, 72 if is_compact else 100)
    font_quote = get_font(regular_fonts, 26 if is_compact else 36)
    font_speaker = get_font(fonts, 24 if is_compact else 34)
    font_title = get_font(regular_fonts, 20 if is_compact else 26)
    font_credit = get_font(regular_fonts, 18 if is_compact else 22)

    x_margin = 40 if is_compact else 120
    # Large quotation mark glyph
    draw.text((24 if is_compact else 54, 20 if is_compact else 30), "\u201C", font=font_glyph, fill=(*pal["crimson"], 160))

    clean_quote = quote_text.strip().strip('"').strip("'")
    q_lines = wrap_text(f'"{clean_quote}"', font_quote, max_width=width - (x_margin + 40), max_lines=3)
    y_pos = 75 if is_compact else 110
    for line in q_lines:
        draw.text((x_margin, y_pos), line, font=font_quote, fill=pal["white_rgba"])
        y_pos += 34 if is_compact else 48

    y_pos = max(y_pos + 12, (height - 130) if is_compact else 280)
    draw.line((x_margin, y_pos, width - x_margin, y_pos), fill=(255, 255, 255, 50), width=2)
    y_pos += 16 if is_compact else 24

    draw.text((x_margin, y_pos), f"\u2014 {speaker_name}", font=font_speaker, fill=pal["crimson_rgba"])
    if speaker_title:
        draw.text((x_margin, y_pos + (28 if is_compact else 46)), speaker_title, font=font_title, fill=(180, 205, 230, 240))

    credit_str = source_credit if source_credit.lower().startswith("source:") else f"Source: {source_credit}"
    draw.text((x_margin, height - (38 if is_compact else 52)), credit_str, font=font_credit, fill=(160, 185, 210, 200))

    img.save(str(output_path), "PNG")


def draw_news_ticker(
    ticker_text: str,
    output_path: Path,
    width: int = 1728,
    height: int = 44,
    font_candidates: list[str] | None = None,
    style_config: dict[str, Any] | None = None,
) -> None:
    """Draws a breaking news / bulletin bottom ticker strap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pal = get_palette(style_config)
    bg_color = pal["dark_panel_rgba"]
    draw.rectangle((0, 0, width, height), fill=bg_color)

    draw.rectangle((0, 0, 180, height), fill=pal["crimson_rgba"])
    fonts = font_candidates or get_font_candidates(regular=False)
    regular_fonts = get_font_candidates(regular=True)
    font_tag = get_font(fonts, 20 if height < 50 else 22)
    font_txt = get_font(regular_fonts, 22 if height < 50 else 24)

    draw.text((18, (height - 24) // 2), "LATEST UPDATE", font=font_tag, fill=pal["white_rgba"])
    draw.text((200, (height - 26) // 2), ticker_text, font=font_txt, fill=pal["white_rgba"])

    img.save(str(output_path), "PNG")

