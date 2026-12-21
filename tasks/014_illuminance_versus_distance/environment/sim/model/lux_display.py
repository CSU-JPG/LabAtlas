"""Dynamic Hioki FT3425 reflective backlit LCD renderer & USD live texture updater for 063_wireless_lux_meter."""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


_SEG_MAP = {
    "0": (1, 1, 1, 1, 1, 1, 0),
    "1": (0, 1, 1, 0, 0, 0, 0),
    "2": (1, 1, 0, 1, 1, 0, 1),
    "3": (1, 1, 1, 1, 0, 0, 1),
    "4": (0, 1, 1, 0, 0, 1, 1),
    "5": (1, 0, 1, 1, 0, 1, 1),
    "6": (1, 0, 1, 1, 1, 1, 1),
    "7": (1, 1, 1, 0, 0, 0, 0),
    "8": (1, 1, 1, 1, 1, 1, 1),
    "9": (1, 1, 1, 1, 0, 1, 1),
    "-": (0, 0, 0, 0, 0, 0, 1),
    " ": (0, 0, 0, 0, 0, 0, 0),
}


def _draw_7seg_digit(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    w: float,
    h: float,
    ch: str,
    on_col: tuple[int, int, int],
    ghost_col: tuple[int, int, int],
) -> None:
    t = max(4.0, w * 0.19)
    g = max(2.0, t * 0.22)
    mid_y = y0 + h * 0.5
    slant = w * 0.08

    def sl(x: float, y: float) -> tuple[float, float]:
        frac = (y0 + h - y) / max(1.0, h)
        return (x + slant * frac, y)

    segs = [
        [sl(x0 + g + t * 0.3, y0), sl(x0 + w - g - t * 0.3, y0),
         sl(x0 + w - g - t, y0 + t), sl(x0 + g + t, y0 + t)],
        [sl(x0 + w, y0 + g + t * 0.3), sl(x0 + w, mid_y - g),
         sl(x0 + w - t * 0.5, mid_y - g * 0.4), sl(x0 + w - t, mid_y - g - t * 0.4),
         sl(x0 + w - t, y0 + g + t)],
        [sl(x0 + w - t * 0.5, mid_y + g * 0.4), sl(x0 + w, mid_y + g),
         sl(x0 + w, y0 + h - g - t * 0.3), sl(x0 + w - t, y0 + h - g - t),
         sl(x0 + w - t, mid_y + g + t * 0.4)],
        [sl(x0 + g + t, y0 + h - t), sl(x0 + w - g - t, y0 + h - t),
         sl(x0 + w - g - t * 0.3, y0 + h), sl(x0 + g + t * 0.3, y0 + h)],
        [sl(x0, mid_y + g), sl(x0 + t * 0.5, mid_y + g * 0.4),
         sl(x0 + t, mid_y + g + t * 0.4), sl(x0 + t, y0 + h - g - t),
         sl(x0, y0 + h - g - t * 0.3)],
        [sl(x0, y0 + g + t * 0.3), sl(x0 + t, y0 + g + t),
         sl(x0 + t, mid_y - g - t * 0.4), sl(x0 + t * 0.5, mid_y - g * 0.4),
         sl(x0, mid_y - g)],
        [sl(x0 + g + t * 0.6, mid_y), sl(x0 + g + t, mid_y - t * 0.5),
         sl(x0 + w - g - t, mid_y - t * 0.5), sl(x0 + w - g - t * 0.6, mid_y),
         sl(x0 + w - g - t, mid_y + t * 0.5), sl(x0 + g + t, mid_y + t * 0.5)],
    ]
    mask = _SEG_MAP.get(ch, _SEG_MAP[" "])
    for poly, on in zip(segs, mask):
        draw.polygon(poly, fill=on_col if on else ghost_col)


def render_lux_screen(
    lux_value: float | None = None,
    status: str = "STABLE",
    station_tag: str = "AUTO",
    out_path: str | Path | None = None,
    size: tuple[int, int] = (768, 512),
    *,
    lux: float | None = None,
) -> Image.Image:
    """Render an authentic Hioki FT3425 reflective backlit monochrome LCD screen.

    Follows authentic Hioki FT3425 auto-range resolution:
    - >= 100 lx (2000 lx range): 1 lx integer resolution (no jittering fractional digits)
    - 20..99.9 lx (200 lx range): 0.1 lx resolution
    - < 20 lx (20 lx range): 0.01 lx resolution
    """
    val = float(lux if lux is not None else (lux_value if lux_value is not None else 0.0))
    w, h = size
    img = Image.new("RGB", (w, h), (168, 178, 174))
    draw = ImageDraw.Draw(img)

    for k in range(14):
        shade = 132 + k * 2
        draw.line([(0, k), (w, k)], fill=(shade, shade + 8, shade + 5))
        draw.line([(k, 0), (k, h)], fill=(shade + 4, shade + 11, shade + 8))
    draw.rectangle([2, 2, w - 3, h - 3], outline=(62, 70, 68), width=4)

    ink = (22, 30, 34)
    ghost = (154, 165, 161)

    f_tiny = _load_font(26, bold=True)
    f_med = _load_font(34, bold=True)
    f_unit = _load_font(56, bold=True)

    # Top-left Bluetooth rune
    bx, by = 92, 46
    draw.line([(bx, by - 22), (bx, by + 22)], fill=ink, width=4)
    draw.line([(bx, by - 22), (bx + 14, by - 10), (bx - 11, by + 10)], fill=ink, width=4)
    draw.line([(bx, by + 22), (bx + 14, by + 10), (bx - 11, by - 10)], fill=ink, width=4)
    draw.text((122, 30), "BT", fill=ink, font=f_tiny)

    st_up = str(status).upper()
    if "OCCLUD" in st_up:
        draw.rounded_rectangle([240, 22, 510, 66], radius=6, fill=ink)
        draw.text((262, 28), "BEAM BLOCKED", fill=(182, 192, 188), font=f_tiny)
    elif "STABLE" in st_up:
        draw.rounded_rectangle([290, 22, 456, 66], radius=6, fill=ink)
        draw.text((314, 28), "STABLE", fill=(182, 192, 188), font=f_tiny)
    elif "SETTL" in st_up:
        draw.rounded_rectangle([282, 22, 464, 66], radius=6, outline=ink, width=3)
        draw.text((302, 28), "SETTLING", fill=ink, font=f_tiny)

    # Top-right battery + APS + wireless indicator
    bat_x, bat_y = w - 116, 26
    draw.rectangle([bat_x, bat_y, bat_x + 62, bat_y + 28], outline=ink, width=4)
    draw.rectangle([bat_x + 62, bat_y + 7, bat_x + 70, bat_y + 21], fill=ink)
    for k in range(3):
        draw.rectangle([bat_x + 8 + k * 17, bat_y + 6, bat_x + 20 + k * 17, bat_y + 22], fill=ink)
    draw.text((w - 112, 62), "APS", fill=ink, font=f_tiny)
    wx, wy = w - 80, 108
    draw.ellipse([wx - 4, wy - 4, wx + 4, wy + 4], fill=ink)
    for r in (13, 22):
        draw.arc([wx - r, wy - r, wx + r, wy + r], 145, 215, fill=ink, width=3)
        draw.arc([wx - r, wy - r, wx + r, wy + r], -35, 35, fill=ink, width=3)

    lux_clamped = max(0.0, min(199999.0, val))
    if lux_clamped >= 100.0:
        text = f"{int(round(lux_clamped)):5d}"
    elif lux_clamped >= 20.0:
        text = f"{lux_clamped:6.1f}"
    else:
        text = f"{lux_clamped:6.2f}"

    digits: list[tuple[str, bool]] = []
    for ch in text:
        if ch == ".":
            if digits:
                digits[-1] = (digits[-1][0], True)
        else:
            digits.append((ch, False))
    while len(digits) < 5:
        digits.insert(0, (" ", False))
    digits = digits[-5:]

    dig_w, dig_h, gap = 96.0, 210.0, 22.0
    x_start, y_start = 52.0, 152.0
    for idx, (ch, has_dot) in enumerate(digits):
        dx = x_start + idx * (dig_w + gap)
        _draw_7seg_digit(draw, dx, y_start, dig_w, dig_h, ch, ink, ghost)
        if has_dot:
            dp_x = dx + dig_w + 5
            dp_y = y_start + dig_h - 14
            draw.ellipse([dp_x - 8, dp_y - 8, dp_x + 8, dp_y + 8], fill=ink)

    draw.text((44, h - 74), "AUTO", fill=ink, font=f_med)
    if station_tag and str(station_tag).upper() != "AUTO":
        draw.text((186, h - 70), str(station_tag)[:16], fill=(42, 52, 56), font=f_tiny)
    draw.text((w - 114, h - 88), "lx", fill=ink, font=f_unit)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
    return img


def set_screen_texture(stage, asset_root: str, image_path: str | Path) -> bool:
    """Update the live USD texture file on MAT_LuxDisplay bound to SM_Screen."""
    from pxr import Sdf, Usd, UsdShade

    img_str = str(Path(image_path).resolve())
    root = stage.GetPrimAtPath(asset_root)
    if not root or not root.IsValid():
        return False

    updated = False
    for prim in Usd.PrimRange(root):
        if prim.GetName() == "MAT_LuxDisplay" and prim.IsA(UsdShade.Material):
            for ch in Usd.PrimRange(prim):
                if ch.IsA(UsdShade.Shader):
                    attr = ch.GetAttribute("inputs:file")
                    if attr and attr.IsValid():
                        attr.Set(Sdf.AssetPath(img_str))
                        updated = True
    return updated


def set_status_led(stage, asset_root: str, state: str = "live") -> bool:
    """Update the Bluetooth/stability status LED color on MAT_StatusLED."""
    from pxr import Gf, Usd, UsdShade

    palette = {
        "live": Gf.Vec3f(0.12, 0.68, 1.00),
        "settling": Gf.Vec3f(1.00, 0.72, 0.14),
        "stable": Gf.Vec3f(0.12, 0.96, 0.42),
        "occluded": Gf.Vec3f(1.00, 0.22, 0.18),
    }
    col = palette.get(str(state).lower(), palette["live"])
    root = stage.GetPrimAtPath(asset_root)
    if not root or not root.IsValid():
        return False

    updated = False
    for prim in Usd.PrimRange(root):
        if prim.GetName() == "MAT_StatusLED" and prim.IsA(UsdShade.Material):
            for ch in Usd.PrimRange(prim):
                if ch.IsA(UsdShade.Shader):
                    for attr_name in ("inputs:emissiveColor", "inputs:diffuseColor"):
                        attr = ch.GetAttribute(attr_name)
                        if attr and attr.IsValid():
                            attr.Set(col)
                            updated = True
    return updated
