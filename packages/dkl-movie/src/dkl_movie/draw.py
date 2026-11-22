"""Ghost sprites, colors and overlays (spec Phase 4, Sections 7 and 9)."""

from __future__ import annotations

from functools import lru_cache

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

STOP_COLORS = {
    "S05": "#43a047",  # finished
    "S03": "#e53935",  # hit
    "S01": "#e53935",
    "S02": "#e53935",
    "S04": "#8e24aa",  # pit
    "S08": "#1e88e5",  # bonus
    "S06": "#9e9e9e",  # no progress
    "S07": "#616161",
}


def hex_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def colormap_rgb(name: str, value: float) -> tuple[int, int, int]:
    # Rounded to 1/1000 and cached: the color bar asks for the same 180 colors every frame.
    return _colormap_rgb(name, round(float(np.clip(value, 0, 1)), 3))


@lru_cache(maxsize=8192)
def _colormap_rgb(name: str, value: float) -> tuple[int, int, int]:
    r, g, b, _ = matplotlib.colormaps[name](value)
    return int(r * 255), int(g * 255), int(b * 255)


@lru_cache(maxsize=4096)
def ghost_image(
    sprite_bytes: bytes,
    shape: tuple[int, int],
    color: tuple[int, int, int],
    scale: int,
    outline: tuple[int, int, int],
    alpha: int,
) -> Image.Image:
    """Colored ghost: index 3 = 50% of the base color, 2 = base, 1 = 150% (capped), plus a
    1 px outline at output resolution so the ghost stands out from the background."""
    indices = np.frombuffer(sprite_bytes, np.uint8).reshape(shape)
    base = np.array(color, np.float32)
    shades = np.stack([np.zeros(3), np.minimum(base * 1.5, 255), base, base * 0.5]).astype(np.uint8)
    rgb = shades[indices]
    mask = indices > 0
    if scale > 1:
        rgb = rgb.repeat(scale, 0).repeat(scale, 1)
        mask = mask.repeat(scale, 0).repeat(scale, 1)
    h, w = mask.shape
    out = np.zeros((h + 2, w + 2, 4), np.uint8)
    ring = np.zeros((h + 2, w + 2), bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            ring[dy : dy + h, dx : dx + w] |= mask
    out[ring, :3] = outline
    out[ring, 3] = alpha
    out[1:-1, 1:-1][mask, :3] = rgb[mask]
    out[1:-1, 1:-1][mask, 3] = alpha
    return Image.fromarray(out, "RGBA")


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def text_box(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, size: int) -> None:
    f = font(size)
    left, top, right, bottom = draw.textbbox(xy, text, font=f)
    draw.rectangle((left - 6, top - 4, right + 6, bottom + 4), fill=(0, 0, 0, 170))
    draw.text(xy, text, font=f, fill=(255, 255, 255, 255))


def colorbar(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    cmap: str,
    lo: float,
    hi: float,
    label: str,
    size: int,
) -> None:
    x, y = xy
    width, height = 180, 10
    f = font(size)
    draw.rectangle((x - 8, y - 22, x + width + 8, y + height + 22), fill=(0, 0, 0, 170))
    for i in range(width):
        draw.line((x + i, y, x + i, y + height), fill=colormap_rgb(cmap, i / (width - 1)) + (255,))
    draw.text((x, y - 18), label, font=f, fill=(255, 255, 255, 255))
    draw.text((x, y + height + 3), f"{lo:g}", font=f, fill=(255, 255, 255, 255))
    hi_text = f"{hi:g}"
    tw = draw.textlength(hi_text, font=f)
    draw.text((x + width - tw, y + height + 3), hi_text, font=f, fill=(255, 255, 255, 255))


def category_legend(
    draw: ImageDraw.ImageDraw, xy: tuple[int, int], items: list[tuple[str, str]], size: int
) -> None:
    x, y = xy
    f = font(size)
    width = max(int(draw.textlength(label, font=f)) for _, label in items) + 30
    draw.rectangle((x - 8, y - 6, x + width, y + len(items) * (size + 6)), fill=(0, 0, 0, 170))
    for i, (color, label) in enumerate(items):
        yy = y + i * (size + 6)
        draw.rectangle((x, yy + 2, x + 12, yy + 2 + size - 4), fill=hex_rgb(color) + (255,))
        draw.text((x + 18, yy), label, font=f, fill=(255, 255, 255, 255))
