"""Authentic Hioki GENNECT Cross iPad App Screen renderer & USD live texture updater (strict replica of 40_hioki_gennect_img006.png).

Renders on the real 13" Apple iPad Pro standing beside the optical enclosure on the native optical table:
- iPadOS status bar (time, Wi-Fi, Bluetooth icon, green battery)
- Royal-blue Hioki GENNECT Cross header bar
- Connected instrument bar: antenna + green 4-bar BLE signal + FT3425#170914446 + battery indicator
- Optical bench schematic diagram with live Near (0.90 m) & Far (1.80 m) measurement points
- Iconic bold GENNECT Cross live integer illuminance bar (yellow active / crisp white logged)
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def _font(size: int, bold: bool = True):
    paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default(size=size)


def format_hioki_lux(lux: float) -> str:
    """Format illuminance matching Hioki FT3425 auto-range resolution (2000 lx range = 1 lx integer)."""
    v = max(0.0, float(lux))
    if v >= 100.0:
        return f"{int(round(v)):d}"
    if v >= 20.0:
        return f"{v:.1f}"
    return f"{v:.2f}"


def render_console_screen(
    lux: float,
    status: str = "LIVE",
    station: str = "READY",
    curtain_closed: bool = False,
    near_lux: float | None = None,
    far_lux: float | None = None,
    lamp_on: bool = True,
    out_path: str | Path | None = None,
    size: tuple[int, int] = (1024, 768),
) -> Image.Image:
    W, H = size
    # Clean crisp light-gray/white Hioki GENNECT Cross iPadOS app background
    img = Image.new("RGB", (W, H), (242, 245, 249))
    draw = ImageDraw.Draw(img)

    # 1. Authentic iPadOS top status bar + Royal-Blue Hioki GENNECT Cross navigation header (#4563A8)
    draw.rectangle([0, 0, W, 114], fill=(69, 99, 168))
    draw.text((24, 22), "11:06  Wi-Fi", fill=(238, 242, 250), font=_font(20, False), anchor="lm")
    draw.text((W - 148, 22), "BT 4.0", fill=(224, 238, 255), font=_font(20, True), anchor="rm")
    # Green iPad battery icon top-right
    draw.rounded_rectangle([W - 120, 10, W - 40, 34], radius=5, outline=(235, 242, 250), width=3)
    draw.rectangle([W - 114, 15, W - 52, 29], fill=(82, 214, 106))
    draw.rectangle([W - 39, 17, W - 34, 27], fill=(235, 242, 250))

    draw.text((30, 76), "< Home", fill=(226, 236, 252), font=_font(28, False), anchor="lm")
    draw.text((W // 2, 76), "GENNECT Cross  ·  Illuminance", fill=(255, 255, 255), font=_font(34, True), anchor="mm")
    # Hamburger menu icon top-right
    for k in range(3):
        ym = 62 + k * 14
        draw.line([(W - 68, ym), (W - 28, ym)], fill=(255, 255, 255), width=5)

    # 2. Connected Hioki FT3425 instrument status bar (white strip with antenna + 4 green bars + battery!)
    draw.rectangle([0, 114, W, 186], fill=(255, 255, 255))
    draw.line([(0, 186), (W, 186)], fill=(198, 206, 218), width=2)
    # Antenna icon + 4 green BLE signal bars
    ax, ay = 46, 128
    draw.line([(ax, ay), (ax, ay + 46)], fill=(38, 44, 52), width=5)
    draw.line([(ax - 18, ay), (ax, ay + 18), (ax + 18, ay)], fill=(38, 44, 52), width=4)
    for k in range(4):
        bh = 10 + k * 9
        bx = ax + 18 + k * 11
        draw.rectangle([bx, ay + 46 - bh, bx + 7, ay + 46], fill=(38, 176, 62))
    draw.text((126, 150), "FT3425#170914446", fill=(28, 34, 42), font=_font(28, True), anchor="lm")

    # Shielding badge right of serial number (clean separation!)
    if curtain_closed:
        draw.rounded_rectangle([504, 127, 856, 173], radius=10, fill=(26, 132, 72))
        draw.text((680, 150), "BLACKOUT CURTAIN CLOSED", fill=(255, 255, 255), font=_font(20, True), anchor="mm")
    else:
        draw.rounded_rectangle([504, 127, 856, 173], radius=10, fill=(214, 92, 34))
        draw.text((680, 150), "CURTAIN OPEN (STRAY LIGHT)", fill=(255, 255, 255), font=_font(19, True), anchor="mm")

    # FT3425 instrument battery bars top-right
    draw.rectangle([W - 118, 134, W - 36, 166], outline=(38, 44, 52), width=4)
    draw.rectangle([W - 35, 143, W - 28, 157], fill=(38, 44, 52))
    for k in range(3):
        draw.rectangle([W - 110 + k * 23, 140, W - 93 + k * 23, 160], fill=(38, 44, 52))

    # 3. Main giant GENNECT Cross live illuminance strip (iconic crisp yellow/white band matching 40_hioki_gennect_img006.png!)
    st_up = str(status).upper()
    is_stable = "STABLE" in st_up
    is_occl = "OCCL" in st_up
    if is_stable:
        band_bg = (232, 252, 238)
        band_out = (34, 154, 82)
        badge_bg = (26, 132, 72)
        badge_txt = "STABLE"
        val_col = (14, 88, 44)
    elif is_occl:
        band_bg = (255, 232, 230)
        band_out = (206, 46, 40)
        badge_bg = (206, 46, 40)
        badge_txt = "BLOCKED"
        val_col = (168, 28, 24)
    else:
        # Classic Hioki GENNECT Cross yellow live-measuring banner!
        band_bg = (255, 246, 118)
        band_out = (208, 172, 24)
        badge_bg = (224, 42, 38) if "UNSHIELD" in st_up else (34, 92, 212)
        badge_txt = "OPEN" if "UNSHIELD" in st_up else ("SETTLE" if "SETTL" in st_up else "LIVE")
        val_col = (44, 48, 56)

    draw.rounded_rectangle([24, 206, W - 24, 466], radius=16, fill=band_bg, outline=band_out, width=5)
    # Left point/status tag box (like the red/blue [1] square in GENNECT Cross!)
    draw.rounded_rectangle([48, 236, 254, 336], radius=12, fill=badge_bg)
    draw.text((151, 286), badge_txt, fill=(255, 255, 255), font=_font(36, True), anchor="mm")
    draw.text((151, 388), str(station)[:14], fill=(48, 56, 68), font=_font(30, True), anchor="mm")
    draw.text((151, 430), "AUTO · 2000 lx", fill=(86, 96, 112), font=_font(22, False), anchor="mm")

    # Giant high-contrast integer lux readout (100% readable even from 2.4 m observer view!)
    val_str = format_hioki_lux(lux)
    draw.text((846, 344), val_str, fill=val_col, font=_font(196, True), anchor="rm")
    draw.text((870, 384), "lx", fill=(56, 64, 74), font=_font(84, True), anchor="lm")

    # 4. Logged Measurement Comparison Table (Data tab summary: Point 1 Near 0.90m, Point 2 Far 1.80m, Ratio E1/E2)
    y_tab = 492
    h_tab = 178
    # Card 1: Point 1 (NEAR 0.90 m)
    draw.rounded_rectangle([24, y_tab, 342, y_tab + h_tab], radius=14, fill=(255, 255, 255), outline=(69, 99, 168), width=3)
    draw.rectangle([24, y_tab, 342, y_tab + 46], fill=(69, 99, 168))
    draw.text((183, y_tab + 23), "PT 1 · NEAR (0.90 m)", fill=(255, 255, 255), font=_font(24, True), anchor="mm")
    n_txt = f"{format_hioki_lux(near_lux)} lx" if near_lux is not None else "--- lx"
    draw.text((183, y_tab + 114), n_txt, fill=(22, 34, 52), font=_font(64, True), anchor="mm")

    # Card 2: Point 2 (FAR 1.80 m)
    draw.rounded_rectangle([362, y_tab, 680, y_tab + h_tab], radius=14, fill=(255, 255, 255), outline=(69, 99, 168), width=3)
    draw.rectangle([362, y_tab, 680, y_tab + 46], fill=(69, 99, 168))
    draw.text((521, y_tab + 23), "PT 2 · FAR (1.80 m)", fill=(255, 255, 255), font=_font(24, True), anchor="mm")
    f_txt = f"{format_hioki_lux(far_lux)} lx" if far_lux is not None else "--- lx"
    draw.text((521, y_tab + 114), f_txt, fill=(22, 34, 52), font=_font(64, True), anchor="mm")

    # Card 3: Inverse-Square Ratio E1 / E2
    draw.rounded_rectangle([700, y_tab, W - 24, y_tab + h_tab], radius=14, fill=(255, 255, 255), outline=(34, 154, 82), width=3)
    draw.rectangle([700, y_tab, W - 24, y_tab + 46], fill=(34, 154, 82))
    draw.text((850, y_tab + 23), "RATIO  E1 / E2", fill=(255, 255, 255), font=_font(24, True), anchor="mm")
    if near_lux is not None and far_lux is not None and far_lux > 1.0:
        r_txt = f"{near_lux / far_lux:.2f} x"
    else:
        r_txt = "-.-- x"
    draw.text((850, y_tab + 114), r_txt, fill=(18, 96, 48), font=_font(62, True), anchor="mm")

    # 5. Authentic GENNECT Cross bottom action bar (blue Measure + dark-gray End buttons)
    draw.rectangle([0, H - 74, W, H], fill=(92, 98, 108))
    draw.rectangle([0, H - 74, W // 2, H], fill=(28, 72, 232))
    draw.text((W // 4, H - 37), "MEASURE  (QTH10/M ON)", fill=(255, 255, 255), font=_font(28, True), anchor="mm")
    draw.text((3 * W // 4, H - 37), "LOG & EXPORT PDF", fill=(238, 242, 248), font=_font(28, True), anchor="mm")

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
    return img


def set_console_texture(stage, bench_root: str, image_path: str | Path) -> bool:
    from pxr import Sdf, Usd, UsdShade

    img_str = str(Path(image_path).resolve())
    root = stage.GetPrimAtPath(bench_root)
    if not root or not root.IsValid():
        return False
    updated = False
    for prim in Usd.PrimRange(root):
        if prim.GetName() == "MAT_WirelessConsole" and prim.IsA(UsdShade.Material):
            for ch in Usd.PrimRange(prim):
                if ch.IsA(UsdShade.Shader):
                    attr = ch.GetAttribute("inputs:file")
                    if attr and attr.IsValid():
                        attr.Set(Sdf.AssetPath(img_str))
                        updated = True
    return updated
