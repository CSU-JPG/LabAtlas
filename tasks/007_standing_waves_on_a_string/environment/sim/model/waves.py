"""Synchronized 240 Hz 1D damped wave equation PDE solver & PI-8127 state machine for PASCO EX-9952 standing waves."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

def knob_angle_deg_to_freq_hz(angle_deg: float) -> float:
    """Logarithmic laboratory frequency dial: M1(-35 deg)=29.00 Hz (n=2), 0 deg=41.01 Hz (off-res), M2(+35 deg)=58.00 Hz (n=4)."""
    return float(29.0 * (2.0 ** ((float(angle_deg) + 35.0) / 70.0)))


@dataclass
class WaveSystemState:
    sim_time_s: float = 0.0
    knob_angle_deg: float = 0.0
    voltage_knob_deg: float = 0.0
    freq_hz: float = 41.012
    voltage_vp: float = 4.00
    output_on: bool = False
    button_pos_m: float = 0.0
    button_latched_pressed: bool = False
    max_envelope_amp_m: float = 0.0
    visible_antinodes: int = 0
    node_min_ratio: float = 1.0
    envelope_stability_rms_m: float = 0.0
    pattern_stable: bool = False


class StandingWaveProcess:
    """Real-time 1D damped wave PDE (mu * u_tt + c * u_t = F * u_xx) driven by physical PI-8127 joint states."""

    def __init__(
        self,
        stage,
        gen_root: str = "/World/PI8127",
        bench_root: str = "/World/EX9952Bench",
        lcd_live_path: Optional[Path] = None,
        n_pde: int = 80,
        n_mesh_seg: int = 160,
        n_mesh_rad: int = 10,
    ) -> None:
        self.stage = stage
        self.gen_root = gen_root
        self.bench_root = bench_root
        self.lcd_live_path = lcd_live_path

        # Confirmed physical parameters matching PASCO EX-9952 & WA-9857A manual
        self.L = 1.000             # m (exact 100.0 cm pulley-tangent to blade-eyelet)
        self.mass_kg = 0.155       # kg (ME-8979 5g blue hanger + 100g + 50g brass)
        self.F = self.mass_kg * 9.81  # 1.52055 N
        self.mu = 0.00181          # kg/m (SE-9409 stretched linear density)
        self.c_wave = math.sqrt(self.F / self.mu)  # 28.984 m/s -> f1 = 14.492 Hz, f2 = 28.98 Hz, f4 = 57.97 Hz
        self.gamma = 3.2           # 1/s viscous damping -> tau = 2/gamma = 0.625 s (realistic ~1.4 s build-up / ~1.8 s ring-down)
        self.blade_amp_at_4v = 0.00145  # m (1.45 mm blade tip drive -> ~26 mm peak standing-wave antinode!)

        # PDE grid x in [0, L] (x=0 is Pulley fixed node at local x=-0.500; x=L is Vibrator blade at local x=+0.500)
        self.n_pde = n_pde
        self.dx = self.L / n_pde
        self.u_prev = np.zeros(n_pde + 1, dtype=np.float64)
        self.u_curr = np.zeros(n_pde + 1, dtype=np.float64)
        self.u_next = np.zeros(n_pde + 1, dtype=np.float64)
        self.env = np.zeros(n_pde + 1, dtype=np.float64)       # sliding peak envelope |u(x)|
        self.env_prev = np.zeros(n_pde + 1, dtype=np.float64)
        self.env_lp = np.zeros(n_pde + 1, dtype=np.float64)
        self.phase_rad = 0.0

        # Mesh geometry cache
        self.n_mesh_seg = n_mesh_seg
        self.n_mesh_rad = n_mesh_rad
        self.cord_r = 0.0015
        self.z_rest = 0.3200
        self.x_mesh = np.linspace(-0.500, +0.500, n_mesh_seg + 1, dtype=np.float64)
        self.x_pde = np.linspace(-0.500, +0.500, n_pde + 1, dtype=np.float64)
        angs = np.linspace(0.0, 2.0 * math.pi, n_mesh_rad, endpoint=False)
        self._cos_rad = (self.cord_r * np.cos(angs)).astype(np.float32)
        self._sin_rad = (self.cord_r * np.sin(angs)).astype(np.float32)

        self.state = WaveSystemState()
        self._last_lcd_key = None
        self._xc = UsdGeom.XformCache()

        # Resolve USD prims
        self._p_chassis = stage.GetPrimAtPath(f"{gen_root}/Chassis")
        self._p_fknob = stage.GetPrimAtPath(f"{gen_root}/FrequencyKnob")
        self._p_vknob = stage.GetPrimAtPath(f"{gen_root}/VoltageKnob")
        self._p_obtn = stage.GetPrimAtPath(f"{gen_root}/OutputStandbyButton")
        self._p_string_mesh = self._find_mesh(f"{bench_root}/VibratingString")
        self._p_env_mesh = self._find_mesh(f"{bench_root}/WaveEnvelope")
        self._p_blade = stage.GetPrimAtPath(f"{bench_root}/VibratorBlade")
        self._p_led_mat = self._find_material(gen_root, "MAT_PI8127_OutputLED")
        self._p_lcd_shader = self._find_lcd_shader(gen_root)

        # Ensure VibratorBlade has a clean translate op we can oscillate in Z
        self._blade_base = Gf.Vec3d(0.528, 0.0, self.z_rest)
        self._blade_xform = UsdGeom.Xformable(self._p_blade) if self._p_blade and self._p_blade.IsValid() else None
        self._blade_t_op = None
        if self._blade_xform is not None:
            for op in self._blade_xform.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    self._blade_t_op = op
                    self._blade_base = Gf.Vec3d(op.Get())
                    break

    def _find_mesh(self, root_path: str):
        p = self.stage.GetPrimAtPath(root_path)
        if not p or not p.IsValid():
            return None
        if p.IsA(UsdGeom.Mesh):
            return UsdGeom.Mesh(p)
        for ch in p.GetAllChildren():
            if ch.IsA(UsdGeom.Mesh):
                return UsdGeom.Mesh(ch)
        return None

    def _find_material(self, root_path: str, name_substr: str):
        rp = self.stage.GetPrimAtPath(root_path)
        if not rp or not rp.IsValid():
            return None
        for p in rp.GetAllChildren():
            pass
        from pxr import Usd
        for p in Usd.PrimRange(rp):
            if p.IsA(UsdShade.Material) and name_substr in p.GetName():
                return p
        return None

    def _find_lcd_shader(self, root_path: str):
        """Create and bind a native OmniPBR.mdl backlit LCD material on SM_LCDScreen for reliable real-time RTX Path Tracing updates."""
        lcd_mesh = self._find_mesh(f"{root_path}/Chassis/SM_LCDScreen")
        if lcd_mesh is None:
            return None
        mat_path = f"{root_path}/_materials/MAT_PI8127_LCD_Live"
        sh_path = f"{mat_path}/Shader"
        mat = UsdShade.Material.Define(self.stage, mat_path)
        sh = UsdShade.Shader.Define(self.stage, sh_path)
        sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        sh.SetSourceAsset("OmniPBR.mdl", "mdl")
        sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        init_tex = Sdf.AssetPath(str(self.lcd_live_path)) if self.lcd_live_path is not None else Sdf.AssetPath("")
        sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(init_tex)
        sh.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("emissive_mask_texture", Sdf.ValueTypeNames.Asset).Set(init_tex)
        sh.CreateInput("emissive_color_texture", Sdf.ValueTypeNames.Asset).Set(init_tex)
        sh.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(1150.0)
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.45)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(lcd_mesh.GetPrim()).Bind(mat)
        return sh

    def reset(self) -> None:
        self.u_prev.fill(0.0)
        self.u_curr.fill(0.0)
        self.u_next.fill(0.0)
        self.env.fill(0.0)
        self.env_prev.fill(0.0)
        self.env_lp.fill(0.0)
        self.phase_rad = 0.0
        self.state = WaveSystemState()
        self._last_lcd_key = None
        self.sync_visuals(force_lcd=True)

    def read_generator_controls(self) -> None:
        """Read true physical joint states from PI-8127 rigid body transforms relative to Chassis."""
        if not (self._p_chassis and self._p_chassis.IsValid()):
            return
        self._xc.Clear()
        m_ch = self._xc.GetLocalToWorldTransform(self._p_chassis)
        m_ch_inv = m_ch.GetInverse()

        # 1. FrequencyKnob angle around local +Y (-35 deg = M1 = 29 Hz, +35 deg = M2 = 58 Hz)
        if self._p_fknob and self._p_fknob.IsValid():
            m_rel = self._xc.GetLocalToWorldTransform(self._p_fknob) * m_ch_inv
            # Extract signed rotation angle around Y from local +Z vector projection (x = sin(theta), z = cos(theta))
            z_dir = m_rel.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0))
            self.state.knob_angle_deg = math.degrees(math.atan2(float(z_dir[0]), float(z_dir[2])))
            self.state.freq_hz = knob_angle_deg_to_freq_hz(self.state.knob_angle_deg)

        # 2. VoltageKnob angle (should remain ~0 deg -> 4.00 Vp constant amplitude)
        if self._p_vknob and self._p_vknob.IsValid():
            m_vrel = self._xc.GetLocalToWorldTransform(self._p_vknob) * m_ch_inv
            zv = m_vrel.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0))
            self.state.voltage_knob_deg = math.degrees(math.atan2(float(zv[0]), float(zv[2])))
            self.state.voltage_vp = max(0.0, min(10.0, 4.00 + 0.06 * self.state.voltage_knob_deg))

        # 3. OutputStandbyButton press/release toggle state (hysteresis trigger at >= 2.2 mm, release < 0.6 mm)
        if self._p_obtn and self._p_obtn.IsValid():
            m_brel = self._xc.GetLocalToWorldTransform(self._p_obtn) * m_ch_inv
            btn_local = m_brel.ExtractTranslation()
            press_m = max(0.0, float(btn_local[1] - (-0.0725)))
            self.state.button_pos_m = press_m
            if not self.state.button_latched_pressed and press_m >= 0.0022:
                self.state.button_latched_pressed = True
                self.state.output_on = not self.state.output_on
            elif self.state.button_latched_pressed and press_m <= 0.0006:
                self.state.button_latched_pressed = False

    def step(self, dt: float, update_visuals: bool = True) -> WaveSystemState:
        """Advance PDE synchronized with PhysX dt (e.g. 1/240 s) using CFL-safe substeps."""
        self.read_generator_controls()
        self.state.sim_time_s += dt

        # CFL-safe substepping (Courant r <= 0.80)
        substeps = max(1, int(math.ceil(dt * self.c_wave / (0.78 * self.dx))))
        dt_sub = dt / substeps
        r2 = (self.c_wave * dt_sub / self.dx) ** 2
        g_half = 0.5 * self.gamma * dt_sub
        inv_den = 1.0 / (1.0 + g_half)

        drive_amp = self.blade_amp_at_4v * (self.state.voltage_vp / 4.00) if self.state.output_on else 0.0
        omega = 2.0 * math.pi * self.state.freq_hz

        # Envelope decay factor per substep (~0.20 s persistence window -> smooth visible antinodes)
        env_decay = math.exp(-dt_sub / 0.22)
        self.env_prev[:] = self.env

        u_prev = self.u_prev
        u_curr = self.u_curr
        u_next = self.u_next
        env = self.env

        for _ in range(substeps):
            self.phase_rad = (self.phase_rad + omega * dt_sub) % (2.0 * math.pi)
            # Interior finite-difference update: mu*u_tt + c*u_t = F*u_xx
            u_next[1:-1] = inv_den * (
                2.0 * u_curr[1:-1]
                - (1.0 - g_half) * u_prev[1:-1]
                + r2 * (u_curr[2:] - 2.0 * u_curr[1:-1] + u_curr[:-2])
            )
            # Boundary conditions: x=0 fixed pulley node, x=L driven vibrating blade
            u_next[0] = 0.0
            u_next[-1] = drive_amp * math.sin(self.phase_rad)

            u_prev[:], u_curr[:] = u_curr, u_next
            np.maximum(env * env_decay, np.abs(u_curr), out=env)

        # Analyze standing wave pattern (antinode count & node crispness & stability)
        max_amp = float(np.max(env))
        alpha_lp = min(1.0, dt / 0.18)
        env_lp_prev = self.env_lp.copy()
        self.env_lp[:] = (1.0 - alpha_lp) * self.env_lp + alpha_lp * env
        self.state.max_envelope_amp_m = max_amp
        self.state.envelope_stability_rms_m = float(np.sqrt(np.mean((self.env_lp - env_lp_prev) ** 2))) / max(dt, 1e-6)

        if max_amp >= 0.008:
            # Count distinct interior peaks above 55% of max_amp separated by deep nodes (< 30% of max_amp)
            e_norm = env / max_amp
            above = e_norm > 0.50
            # Count contiguous above-threshold regions = visible antinodes!
            transitions = np.diff(above.astype(np.int8))
            n_anti = int(np.sum(transitions == 1))
            self.state.visible_antinodes = n_anti
            # Evaluate internal node minima (if n_anti >= 2)
            if n_anti >= 2:
                node_vals = [float(np.min(e_norm[int(k * self.n_pde / n_anti) - 2 : int(k * self.n_pde / n_anti) + 3])) for k in range(1, n_anti)]
                self.state.node_min_ratio = max(node_vals)
            else:
                self.state.node_min_ratio = 0.0
            self.state.pattern_stable = (
                n_anti >= 1
                and self.state.node_min_ratio < 0.25
                and self.state.envelope_stability_rms_m < 0.0055
            )
        else:
            self.state.visible_antinodes = 0
            self.state.node_min_ratio = 1.0
            self.state.pattern_stable = False

        if update_visuals:
            self.sync_visuals()
        return self.state

    def sync_visuals(self, force_lcd: bool = False) -> None:
        """Update VibratingString vertices, WaveEnvelope vertices, VibratorBlade position, LED color, and LCD display."""
        # 1. Interpolate u_curr and env onto the 160-segment visual mesh
        u_mesh = np.interp(self.x_mesh, self.x_pde, self.u_curr).astype(np.float32)
        e_mesh = np.interp(self.x_mesh, self.x_pde, self.env).astype(np.float32)

        if self._p_string_mesh is not None:
            # Deterministic vertex order from build_blender.py: ring i (0..160), radial j (0..9)
            n_s = self.n_mesh_seg + 1
            n_r = self.n_mesh_rad
            pts = np.empty((n_s, n_r, 3), dtype=np.float32)
            pts[:, :, 0] = self.x_mesh[:, None].astype(np.float32)
            pts[:, :, 1] = self._cos_rad[None, :]
            pts[:, :, 2] = (self.z_rest + u_mesh)[:, None] + self._sin_rad[None, :]
            self._p_string_mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.reshape(-1, 3)))

        if self._p_env_mesh is not None:
            # Vertices [0..n_seg] top edge, [n_seg+1..2*n_seg+1] bottom edge
            n_s = self.n_mesh_seg + 1
            half_h = np.maximum(e_mesh, 0.0003).astype(np.float32)
            epts = np.empty((2 * n_s, 3), dtype=np.float32)
            epts[:n_s, 0] = self.x_mesh.astype(np.float32)
            epts[:n_s, 1] = 0.0
            epts[:n_s, 2] = self.z_rest + half_h
            epts[n_s:, 0] = self.x_mesh.astype(np.float32)
            epts[n_s:, 1] = 0.0
            epts[n_s:, 2] = self.z_rest - half_h
            self._p_env_mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(epts))

        if self._blade_t_op is not None:
            self._blade_t_op.Set(Gf.Vec3d(self._blade_base[0], self._blade_base[1], self._blade_base[2] + float(self.u_curr[-1])))

        # 2. Update Output Status LED & LCD Display whenever state changes visibly
        lcd_key = (round(self.state.freq_hz, 1), round(self.state.voltage_vp, 2), self.state.output_on)
        if force_lcd or lcd_key != self._last_lcd_key:
            self._last_lcd_key = lcd_key
            if self._p_led_mat is not None:
                from pxr import Usd
                col = Gf.Vec3f(0.08, 0.85, 0.25) if self.state.output_on else Gf.Vec3f(0.85, 0.45, 0.06)
                em = Gf.Vec3f(0.15, 2.2, 0.45) if self.state.output_on else Gf.Vec3f(0.95, 0.45, 0.06)
                for ch in Usd.PrimRange(self._p_led_mat):
                    if ch.IsA(UsdShade.Shader):
                        if ch.GetAttribute("inputs:diffuseColor").IsValid():
                            ch.GetAttribute("inputs:diffuseColor").Set(col)
                        if ch.GetAttribute("inputs:emissiveColor").IsValid():
                            ch.GetAttribute("inputs:emissiveColor").Set(em)
            if self.lcd_live_path is not None:
                cache_dir = self.lcd_live_path.parent / "_pi8127_lcd_cache"
                cache_dir.mkdir(parents=True, exist_ok=True)
                state_tag = f"pi8127_wave_lcd_{self.state.freq_hz:05.1f}_{self.state.voltage_vp:04.2f}_{int(self.state.output_on)}.png"
                state_path = cache_dir / state_tag
                self._render_lcd_image(state_path)
                if self._p_lcd_shader is not None:
                    ap = Sdf.AssetPath(str(state_path))
                    for inp in ("diffuse_texture", "emissive_color_texture", "emissive_mask_texture"):
                        self._p_lcd_shader.GetInput(inp).Set(ap)

    def _render_lcd_image(self, out_path: Path) -> None:
        W, H = 1024, 512
        on = self.state.output_on
        bg = (74, 152, 224, 255) if on else (64, 134, 204, 255)
        fg = (242, 250, 255, 255)
        dim = (205, 232, 252, 255)
        img = Image.new("RGBA", (W, H), bg)
        d = ImageDraw.Draw(img)
        d.rectangle([6, 6, W - 6, H - 6], outline=(38, 92, 150, 255), width=8)
        fonts = Path(__file__).with_name("fonts")
        f_freq = ImageFont.truetype(fonts / "DejaVuSansMono-Bold.ttf", 118)
        f_sub = ImageFont.truetype(fonts / "DejaVuSansMono-Bold.ttf", 56)
        f_stat = ImageFont.truetype(fonts / "DejaVuSans-Bold.ttf", 54)

        freq_str = f"{self.state.freq_hz:6.2f} Hz"
        tb = d.textbbox((0, 0), freq_str, font=f_freq)
        d.text(((W - (tb[2] - tb[0])) / 2, 46), freq_str, font=f_freq, fill=fg)

        curr_rms = (self.state.voltage_vp * 0.7071 / 8.0) if on else 0.00
        sub_str = f"{self.state.voltage_vp:4.2f} Vp    {curr_rms:4.2f} A rms"
        tb2 = d.textbbox((0, 0), sub_str, font=f_sub)
        d.text(((W - (tb2[2] - tb2[0])) / 2, 208), sub_str, font=f_sub, fill=dim)

        bx0, by0, bx1, by1 = 44, 326, 224, 468
        d.rectangle([bx0, by0, bx1, by1], outline=fg, width=5)
        pts = [(bx0 + 14 + (i / 60.0) * (bx1 - bx0 - 28), 0.5 * (by0 + by1) - 48.0 * math.sin(2.0 * math.pi * i / 60.0)) for i in range(61)]
        d.line(pts, fill=fg, width=7)

        if on:
            d.rounded_rectangle([320, 342, 972, 456], radius=16, fill=(22, 168, 92, 255), outline=fg, width=5)
            txt = "OUTPUT : ON"
            tb3 = d.textbbox((0, 0), txt, font=f_stat)
            d.text((646 - (tb3[2] - tb3[0]) / 2, 366), txt, font=f_stat, fill=(255, 255, 255, 255))
        else:
            d.rounded_rectangle([320, 342, 972, 456], radius=16, fill=(44, 88, 146, 255), outline=dim, width=5)
            txt = "STANDBY (OFF)"
            tb3 = d.textbbox((0, 0), txt, font=f_stat)
            d.text((646 - (tb3[2] - tb3[0]) / 2, 366), txt, font=f_stat, fill=(235, 245, 255, 255))

        img.save(out_path)
