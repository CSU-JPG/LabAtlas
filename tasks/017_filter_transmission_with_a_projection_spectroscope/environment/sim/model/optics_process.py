"""Physically coupled optical diffraction & filter-transmission state updater for Isaac Sim."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade



def schott_rg610_transmittance(lam_nm: np.ndarray) -> np.ndarray:
    """Authentic Schott RG610 / Thorlabs FGL610S 2 mm longpass filter transmittance."""
    lam = np.asarray(lam_nm, dtype=np.float64)
    return np.clip(0.915 / (1.0 + np.exp(-(lam - 610.0) / 4.2)), 0.0, 0.92)


def _prim_pose(stage: Usd.Stage, path: str, xc: UsdGeom.XformCache):
    p = stage.GetPrimAtPath(path)
    if not p:
        return None, None
    m = xc.GetLocalToWorldTransform(p)
    pos = np.array([float(v) for v in m.ExtractTranslation()], dtype=np.float64)
    q = m.ExtractRotationQuat()
    z_ax = q.Transform(Gf.Vec3d(0.0, 0.0, 1.0))
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(z_ax[2])))))
    return pos, tilt_deg


class OpticalSpectrumProcess:
    """Computes real-time beam occlusion, Schott RG610 coverage, and updates ScreenDisplayPlane."""

    def __init__(self, stage: Usd.Stage, cfg: dict, tex_lut: list[tuple[Path, Path]]):
        self.stage = stage
        self.cfg = cfg
        self.tex_lut = tex_lut
        self.xc = UsdGeom.XformCache()

        bpos = np.asarray(cfg['instruments']['bench']['position_m'], dtype=np.float64)
        bcfg = cfg['instruments']['bench']
        self.bench_pos = bpos
        self.opt_z = float(bpos[2] + bcfg['optical_axis_z_local_m'])
        self.opt_y = float(bpos[1])
        self.slot_world = np.array([bpos[0] + bcfg['slot_x_local_m'], bpos[1], bpos[2] + bcfg['slot_stop_z_local_m']])
        self.beam_x_slit = float(bpos[0] + 0.105)
        self.beam_x_grat = float(bpos[0] + bcfg['grating_x_local_m'])
        self.beam_x_scr = float(bpos[0] + bcfg['screen_x_local_m'])
        self.marker_y_red = float(bpos[1] + bcfg['marker_red_end_y_local_m'])

        rpos = np.asarray(cfg['instruments']['rack']['position_m'], dtype=np.float64)
        self.rack_empty_world = rpos + np.asarray(cfg['instruments']['rack']['empty_bay_local_m'], dtype=np.float64)
        self.rack_red_world = rpos + np.asarray(cfg['instruments']['rack']['red_bay_local_m'], dtype=np.float64)

        self._last_cov_idx = -1
        self._last_emit_scale = -1.0
        self._albedo_shader = None
        self._emit_shader = None
        self._bsdf_shader = None
        self._locate_screen_shaders()

        self.state = {
            'red_filter_coverage': 0.0,
            'beam_transmission': 1.0,
            'beam_clear': True,
            'screen_obs_clear': True,
            'blue_green_relative_intensity': 1.0,
            'red_band_relative_intensity': 1.0,
            'empty_frame_pos': None,
            'empty_frame_tilt_deg': 0.0,
            'red_frame_pos': None,
            'red_frame_tilt_deg': 0.0,
            'marker_position_m': None,
            'marker_y_world': float(bpos[1] + bcfg['marker_initial_y_local_m']),
            'marker_dist_to_red_end_m': 0.09,
        }

    def _locate_screen_shaders(self):
        """Find ProjectionScreenFace shader nodes inside /World/TaskObjects/Bench."""
        mat_prim = self.stage.GetPrimAtPath('/World/TaskObjects/Bench/_materials/ProjectionScreenFace')
        if not mat_prim:
            for p in self.stage.Traverse():
                if p.GetName() == 'ProjectionScreenFace' and p.IsA(UsdShade.Material):
                    mat_prim = p
                    break
        if not mat_prim:
            print('WARN: ProjectionScreenFace material not found!', flush=True)
            return
        for c in mat_prim.GetChildren():
            if not c.IsA(UsdShade.Shader):
                continue
            sh = UsdShade.Shader(c)
            sid = sh.GetIdAttr().Get()
            if sid == 'UsdPreviewSurface':
                self._bsdf_shader = sh
                diff_in = sh.GetInput('diffuseColor')
                if diff_in and diff_in.HasConnectedSource():
                    src = diff_in.GetConnectedSource()[0]
                    self._albedo_shader = UsdShade.Shader(src.GetPrim())
                em_in = sh.GetInput('emissiveColor')
                if em_in and em_in.HasConnectedSource():
                    src = em_in.GetConnectedSource()[0]
                    self._emit_shader = UsdShade.Shader(src.GetPrim())
        print(f'Screen shaders bound: bsdf={self._bsdf_shader is not None} '
              f'albedo={self._albedo_shader is not None} emit={self._emit_shader is not None}', flush=True)

    def _compute_red_coverage(self, red_pos: np.ndarray, red_tilt_deg: float) -> float:
        """Exact geometric beam overlap between collimated light (R=20 mm) and RG610 glass window (45x45 mm)."""
        if red_pos is None:
            return 0.0
        if not (self.bench_pos[0] + 0.215 <= red_pos[0] <= self.bench_pos[0] + 0.300):
            return 0.0
        if red_tilt_deg > 25.0:
            return 0.0
        gy0, gy1 = red_pos[1] - 0.0225, red_pos[1] + 0.0225
        gz0, gz1 = red_pos[2] + 0.0065, red_pos[2] + 0.0515
        R = 0.020
        offs = np.linspace(-R, R, 11)
        yy, zz = np.meshgrid(offs, offs)
        in_disk = (yy * yy + zz * zz) <= (R * R)
        by = self.opt_y + yy[in_disk]
        bz = self.opt_z + zz[in_disk]
        in_glass = (by >= gy0) & (by <= gy1) & (bz >= gz0) & (bz <= gz1)
        return float(np.mean(in_glass))

    def _check_beam_occlusion(self) -> tuple[bool, bool, float]:
        """Check if any ARX X5 wrist/gripper link or finger pad intersects the optical beam or observation zone."""
        robot_links = [
            '/World/ARX_X5/link4',
            '/World/ARX_X5/link5',
            '/World/ARX_X5/ee',
            '/World/ARX_X5/Gripper_2025/gripper_base',
            '/World/ARX_X5/Gripper_2025/link7',
            '/World/ARX_X5/Gripper_2025/link8',
            '/World/ARX_X5/Gripper_2025/link7/Col_FingerPad',
            '/World/ARX_X5/Gripper_2025/link8/Col_FingerPad',
        ]
        beam_clear = True
        screen_obs_clear = True
        min_trans = 1.0

        for path in robot_links:
            p, _ = _prim_pose(self.stage, path, self.xc)
            if p is None:
                continue
            x, y, z = float(p[0]), float(p[1]), float(p[2])
            # 1a. Physical optical beam dimming when gripper/arm actually enters the light cone
            if self.beam_x_slit - 0.015 <= x <= self.beam_x_scr + 0.015:
                frac = max(0.0, min(1.0, (x - self.beam_x_grat) / max(1e-6, self.beam_x_scr - self.beam_x_grat)))
                y_lo = self.opt_y - (0.032 + 0.110 * frac)
                y_hi = self.opt_y + 0.040
                if (y_lo <= y <= y_hi) and (self.opt_z - 0.038 <= z <= self.opt_z + 0.038):
                    beam_clear = False
                    min_trans = min(min_trans, 0.35)
                # 1b. Observation clearance corridor over beam & filter slot (must withdraw before observing!)
                if (y >= self.opt_y - (0.14 + 0.08 * frac)) and (z <= self.opt_z + 0.185):
                    beam_clear = False
            # 2. Screen front observation corridor: x ∈ [1.70, 2.02], y >= 0.08, z <= 1.24
            if (1.70 <= x <= 2.02) and (y >= 0.08) and (z <= 1.24):
                screen_obs_clear = False

        return beam_clear, screen_obs_clear, min_trans

    def update(self) -> dict:
        self.xc.Clear()
        e_pos, e_tilt = _prim_pose(self.stage, '/World/TaskObjects/EmptyFrame/FilterFrame', self.xc)
        r_pos, r_tilt = _prim_pose(self.stage, '/World/TaskObjects/RedFrame/FilterFrame', self.xc)
        m_pos, _ = _prim_pose(self.stage, '/World/TaskObjects/Bench/ReferenceMarker', self.xc)

        cov = self._compute_red_coverage(r_pos, r_tilt if r_tilt is not None else 90.0)
        beam_clear, screen_obs_clear, trans = self._check_beam_occlusion()

        lam_bg = np.linspace(430.0, 570.0, 29)
        lam_red = np.linspace(630.0, 695.0, 14)
        t_bg = float(np.mean((1.0 - cov) + cov * schott_rg610_transmittance(lam_bg))) * trans
        t_red = float(np.mean((1.0 - cov) + cov * schott_rg610_transmittance(lam_red))) * trans

        cov_idx = int(round(cov * 10.0))
        if cov_idx != self._last_cov_idx and self._albedo_shader is not None:
            alb_p, em_p = self.tex_lut[cov_idx]
            f_in = self._albedo_shader.GetInput('file')
            if f_in:
                f_in.Set(Sdf.AssetPath(str(alb_p)))
            if self._emit_shader is not None:
                ef_in = self._emit_shader.GetInput('file')
                if ef_in:
                    ef_in.Set(Sdf.AssetPath(str(em_p)))
            self._last_cov_idx = cov_idx

        emit_scale = round(3.60 * trans, 2)
        if abs(emit_scale - self._last_emit_scale) > 0.05 and self._emit_shader is not None:
            sc_in = self._emit_shader.GetInput('scale')
            if not sc_in:
                sc_in = self._emit_shader.CreateInput('scale', Sdf.ValueTypeNames.Float4)
            sc_in.Set(Gf.Vec4f(emit_scale, emit_scale, emit_scale, 1.0))
            self._last_emit_scale = emit_scale

        marker_y = float(m_pos[1]) if m_pos is not None else self.state['marker_y_world']
        self.state = {
            'red_filter_coverage': round(cov, 4),
            'beam_transmission': round(trans, 4),
            'beam_clear': bool(beam_clear),
            'screen_obs_clear': bool(screen_obs_clear),
            'blue_green_relative_intensity': round(t_bg, 4),
            'red_band_relative_intensity': round(t_red, 4),
            'empty_frame_pos': e_pos.tolist() if e_pos is not None else None,
            'empty_frame_tilt_deg': round(float(e_tilt), 2) if e_tilt is not None else 90.0,
            'red_frame_pos': r_pos.tolist() if r_pos is not None else None,
            'red_frame_tilt_deg': round(float(r_tilt), 2) if r_tilt is not None else 90.0,
            'marker_position_m': m_pos.tolist() if m_pos is not None else None,
            'marker_y_world': round(marker_y, 5),
            'marker_dist_to_red_end_m': round(abs(marker_y - self.marker_y_red), 5),
        }
        return self.state
