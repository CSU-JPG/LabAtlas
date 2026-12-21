"""Full-rate 240 Hz read-only physics, real RTX Path-Traced photometry with photodiode integration & Hioki 1-lx quantization, full-rail curtain state, and dual LCD observer."""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import numpy as np
from pxr import Gf, Usd, UsdGeom

from . import lux_display, wireless_console
from .control import rotation, yawof
from .illuminance_model import IlluminanceSensorModel
from .stage import (
    BENCH_ROOT,
    CURTAIN_LEAD_BODY,
    METER_BODY,
    METER_ROOT,
    ROBOT_GEOM,
)
from .task_state import TaskState

ARM_LINKS = (
    "right_arm_link2",
    "right_arm_link3",
    "right_arm_link4",
    "right_arm_link5",
    "right_arm_link6",
    "right_gripper_link",
    "right_gripper_finger_link1",
    "right_gripper_finger_link2",
    "left_arm_link2",
    "left_arm_link3",
    "left_arm_link4",
    "left_arm_link5",
    "left_arm_link6",
    "left_gripper_link",
    "left_gripper_finger_link1",
    "left_gripper_finger_link2",
)
BODY_LINKS = (
    "base_link",
    "torso_link1",
    "torso_link2",
    "torso_link3",
    "torso_link4",
    "zed_link",
)


def _safe_look_at(eye: np.ndarray, target: np.ndarray) -> Gf.Matrix4d:
    fwd = target - eye
    n = float(np.linalg.norm(fwd))
    up = Gf.Vec3d(1.0, 0.0, 0.0) if (n > 1e-6 and abs(float(fwd[2]) / n) > 0.94) else Gf.Vec3d(0.0, 0.0, 1.0)
    return Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)), up).GetInverse()


def _quantize_hioki_lux(val: float) -> float:
    """Authentic Hioki FT3425 auto-range quantization (2000 lx range = 1 lx integer, 200 lx = 0.1 lx, 20 lx = 0.01 lx)."""
    v = max(0.0, float(val))
    if v >= 100.0:
        return float(int(round(v)))
    if v >= 20.0:
        return round(v, 1)
    return round(v, 2)


class Observer:
    def __init__(self, rt, ctrl, cfg: dict, screen_cache_dir: Path):
        self.rt = rt
        self.ctrl = ctrl
        self.cfg = cfg
        self.model = IlluminanceSensorModel(cfg)
        self.state = TaskState(cfg)
        self.last: dict | None = None

        self.screen_dir = Path(screen_cache_dir)
        self.screen_dir.mkdir(parents=True, exist_ok=True)
        self._screen_counter = 0
        self._last_screen_sig = None
        self._last_screen_step = -999
        self._display_readings = {"near": None, "far": None}

        self.sensor_local = np.array([-0.0205, 0.0, 0.143], dtype=float)
        self.sensor_normal_local = np.array([-1.0, 0.0, 0.0], dtype=float)

        # Scheme C1 full-rail 2.48 m blackout curtain geometry & closure thresholds
        curt_cfg = cfg["layout"]["curtain"]
        self.curtain_open_x = float(curt_cfg["open_x_world_m"])
        self.curtain_closed_x = float(curt_cfg["closed_x_world_m"])
        self.curtain_stroke_m = max(1e-6, self.curtain_open_x - self.curtain_closed_x)
        self.curtain_closed_min_frac = float(curt_cfg["closed_min_frac"])
        self.curtain_open_max_frac = float(curt_cfg["open_max_frac"])

        # Real Isaac Sim RTX Path-Traced HdrColor photometric probe aimed at live Hioki cosine diffuser dome
        ph_cfg = cfg["photometry"]
        self.rtx_enabled = bool(ph_cfg.get("rtx_enabled", True))
        self.rtx_k_cal = float(ph_cfg.get("rtx_calibration_k", 335.6))
        self.tau_s = float(ph_cfg["sensor_tau_s"])
        self.display_hysteresis_lx = float(ph_cfg.get("display_hysteresis_lx", 3.0))
        self.display_hysteresis_pct = float(ph_cfg.get("display_hysteresis_pct", 0.018))
        self.display_refresh_s = float(ph_cfg.get("display_refresh_s", 0.45))
        self._rtx_window_len = int(ph_cfg.get("rtx_window_frames", 36))

        self._rtx_raw_lum = 0.0
        self._rtx_raw_lux = float(ph_cfg["background_illuminance_lx"])
        self._rtx_instant_lux = float(ph_cfg["background_illuminance_lx"])
        self._rtx_filtered_lux = float(ph_cfg["background_illuminance_lx"])
        self._rtx_displayed_lux = _quantize_hioki_lux(self._rtx_filtered_lux)
        self._rtx_last_t: float | None = None
        self._last_disp_t: float = -10.0
        self._rtx_frame_buf: deque[float] = deque(maxlen=self._rtx_window_len)
        self._rtx_step_streak = 0
        self._rtx_prev_raw = self._rtx_raw_lux
        self._rtx_history: list[tuple[float, float]] = []
        self._rep = None
        self._probe_xf = None
        self._rp_probe = None
        self._ann_hdr = None

        if self.rtx_enabled:
            self._init_rtx_probe()

        # Precompute conservative link half-extents for fast 240 Hz 3D beam occlusion checking
        self.arm_extents = self._measure_link_extents(ARM_LINKS, default_r=0.050)
        self.body_extents = self._measure_link_extents(BODY_LINKS, default_r=0.180)
        self.body_extents["base_link"] = (np.array([0.0, 0.0, 0.18]), np.array([0.34, 0.39, 0.22]))

        # Prime 48x48 RTX probe at initial dome pose & initialize both displays
        self._aim_rtx_probe()
        if self.rtx_enabled and self._rep is not None:
            for _ in range(6):
                self.rt.render_probe(self._rep.orchestrator)
                self._read_rtx_probe()
            self._rtx_filtered_lux = self._rtx_instant_lux
            self._rtx_displayed_lux = _quantize_hioki_lux(self._rtx_filtered_lux)

        self._update_displays(
            lux=self._rtx_displayed_lux if self.rtx_enabled else float(ph_cfg["background_illuminance_lx"]),
            status="LIVE",
            tag="STANDBY",
            curtain_closed=False,
            force=True,
        )

    def _init_rtx_probe(self) -> None:
        import carb
        import omni.replicator.core as rep

        carb.settings.get_settings().set("/rtx/post/histogram/enabled", False)
        rep.orchestrator.set_capture_on_play(False)
        cam = UsdGeom.Camera.Define(self.rt.stage, "/World/LuxProbeCam")
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateVerticalApertureAttr(36.0)
        cam.CreateFocalLengthAttr(120.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
        self._probe_xf = cam.AddTransformOp()
        # 48x48 render product (24x24 center crop = 576 cosine-dome pixels/frame -> ~2.4x lower Monte Carlo noise!)
        self._rp_probe = rep.create.render_product("/World/LuxProbeCam", (48, 48))
        self._ann_hdr = rep.AnnotatorRegistry.get_annotator("HdrColor")
        self._ann_hdr.attach([self._rp_probe])
        self._rep = rep

    def _aim_rtx_probe(self) -> tuple[np.ndarray, np.ndarray]:
        mp, mq = self.rt.pose(METER_BODY)
        mrot = rotation(mq)
        sensor_xyz = mp + mrot @ self.sensor_local
        sensor_normal = mrot @ self.sensor_normal_local
        sensor_normal /= max(1e-9, float(np.linalg.norm(sensor_normal)))
        if self._probe_xf is not None:
            eye = sensor_xyz + sensor_normal * 0.075 + np.array([0.0, 0.008, 0.0])
            self._probe_xf.Set(_safe_look_at(eye, sensor_xyz))
        return sensor_xyz, sensor_normal

    def _read_rtx_probe(self) -> None:
        """Read 48x48 HdrColor dome radiance & apply genuine photodiode integration (trimmed mean + step-change detector)."""
        if self._ann_hdr is None:
            return
        data = self._ann_hdr.get_data()
        if data is None or np.asarray(data).size == 0:
            return
        hdr = np.asarray(data, dtype=np.float32)
        if hdr.ndim != 3 or hdr.shape[0] < 36 or hdr.shape[1] < 36:
            return
        c = hdr[12:36, 12:36, :3]
        c = np.where(np.isfinite(c), np.maximum(c, 0.0), 0.0)
        lum = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
        self._rtx_raw_lum = float(lum.mean())
        raw_lux = max(0.0, self._rtx_raw_lum * self.rtx_k_cal)
        self._rtx_raw_lux = raw_lux

        # Smart optical step-change detector: rejects 1-frame Monte Carlo fireflies while responding crisply
        # (~0.25 s) whenever the blackout curtain closes/opens or the meter changes station!
        if len(self._rtx_frame_buf) >= 4:
            med = float(np.median(self._rtx_frame_buf))
            step_thr = max(28.0, 0.13 * max(med, 1.0))
            if abs(raw_lux - med) > step_thr:
                self._rtx_step_streak += 1
                if self._rtx_step_streak >= 2:
                    self._rtx_frame_buf.clear()
                    self._rtx_frame_buf.append(self._rtx_prev_raw)
                    self._rtx_frame_buf.append(raw_lux)
                    self._rtx_step_streak = 0
                else:
                    self._rtx_prev_raw = raw_lux
                    return
            else:
                self._rtx_step_streak = 0
                self._rtx_frame_buf.append(raw_lux)
        else:
            self._rtx_frame_buf.append(raw_lux)
        self._rtx_prev_raw = raw_lux

        # 25% trimmed mean across the photodiode integration window (up to 36 frames * 576 px = 20,736 samples!)
        arr = sorted(self._rtx_frame_buf)
        n = len(arr)
        trim = n // 4 if n >= 8 else (n // 5 if n >= 6 else 0)
        core = arr[trim : n - trim] if trim > 0 else arr
        self._rtx_instant_lux = float(np.mean(core))

    def close(self) -> None:
        if self._ann_hdr is not None and self._rp_probe is not None:
            try:
                self._ann_hdr.detach([self._rp_probe.path])
                self._rp_probe.destroy()
            except Exception:
                pass
            self._ann_hdr = None
            self._rp_probe = None

    def _measure_link_extents(self, link_names, default_r: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        out = {}
        for nm in link_names:
            prim = self.rt.stage.GetPrimAtPath(f"{ROBOT_GEOM}/{nm}")
            if not prim or not prim.IsValid():
                continue
            try:
                p_w, q_w = self.rt.pose(f"{ROBOT_GEOM}/{nm}")
                r_w = rotation(q_w)
                bb = bc.ComputeWorldBound(prim).ComputeAlignedRange()
                if not bb.IsEmpty():
                    mn = np.array(bb.GetMin(), float)
                    mx = np.array(bb.GetMax(), float)
                    c_local = r_w.T @ (0.5 * (mn + mx) - p_w)
                    half = np.maximum(0.5 * (mx - mn), 0.025)
                    rad = float(np.linalg.norm(half)) * 0.72
                    out[nm] = (c_local, np.array([rad, rad, rad], dtype=float))
                    continue
            except Exception:
                pass
            out[nm] = (np.zeros(3), np.array([default_r, default_r, default_r], dtype=float))
        return out

    def _world_boxes(self, extents: dict[str, tuple[np.ndarray, np.ndarray]]) -> list[tuple[np.ndarray, np.ndarray]]:
        boxes = []
        for nm, (c_loc, half) in extents.items():
            p, q = self.rt.pose(f"{ROBOT_GEOM}/{nm}")
            c_w = p + rotation(q) @ c_loc
            boxes.append((c_w - half, c_w + half))
        return boxes

    def _update_displays(self, lux: float, status: str, tag: str, curtain_closed: bool, force: bool = False) -> None:
        near_rec, far_rec = (self._display_readings[station] for station in ("near","far"))
        q_lux = _quantize_hioki_lux(lux)
        sig = (q_lux, status, tag, bool(curtain_closed), near_rec, far_rec)
        if not force and (sig == self._last_screen_sig or (self.rt.steps - self._last_screen_step) < 20):
            return
        self._last_screen_sig = sig
        self._last_screen_step = self.rt.steps
        self._screen_counter += 1
        slot = self._screen_counter % 24

        # 1. Hioki FT3425 on-device backlit LCD (SM_Screen)
        png_lcd = self.screen_dir / f"lux_live_{slot:02d}.png"
        lux_display.render_lux_screen(lux=q_lux, status=status, station_tag=tag, out_path=png_lcd)
        lux_display.set_screen_texture(self.rt.stage, f"{METER_ROOT}/Asset", png_lcd.resolve())
        led_state = "occluded" if "OCCL" in status else ("stable" if "STABLE" in status else ("settling" if "SETTL" in status else "live"))
        lux_display.set_status_led(self.rt.stage, f"{METER_ROOT}/Asset", led_state)

        # 2. Benchtop Hioki GENNECT Bluetooth Wireless Companion Monitor (SM_WirelessConsoleScreen)
        png_con = self.screen_dir / f"console_live_{slot:02d}.png"
        wireless_console.render_console_screen(
            lux=q_lux,
            status=status,
            station=tag,
            curtain_closed=curtain_closed,
            near_lux=near_rec,
            far_lux=far_rec,
            lamp_on=True,
            out_path=png_con,
        )
        wireless_console.set_console_texture(self.rt.stage, f"{BENCH_ROOT}/Asset", png_con.resolve())

    def update(self) -> dict:
        t = self.rt.steps / self.rt.hz
        bp, bq = self.rt.pose(f"{ROBOT_GEOM}/base_link")
        bvel, bomega = self.rt.velocity(f"{ROBOT_GEOM}/base_link")
        base_yaw = yawof(bq)

        mp, mq = self.rt.pose(METER_BODY)
        mvel, momega = self.rt.velocity(METER_BODY)
        mrot = rotation(mq)

        sensor_xyz, sensor_normal = self._aim_rtx_probe()
        up_z = float(np.clip(mrot[2, 2], -1.0, 1.0))
        tilt_deg = math.degrees(math.acos(up_z))

        # Live Scheme C1 full-rail 2.48 m blackout curtain state from PhysX CurtainRunner_11
        lead_p, _ = self.rt.pose(CURTAIN_LEAD_BODY)
        curtain_lead_x = float(lead_p[0])
        curtain_closure_frac = float(np.clip((self.curtain_open_x - curtain_lead_x) / self.curtain_stroke_m, 0.0, 1.0))
        full_curtain_closed = bool(curtain_closure_frac >= self.curtain_closed_min_frac)
        full_curtain_open = bool(curtain_closure_frac <= self.curtain_open_max_frac)

        rgap = self.ctrl.grip_width("right")
        lgap = self.ctrl.grip_width("left")

        # Real PhysX contact queries (exclude intentional draw-wand handle grip from unwanted bench collisions!)
        meter_grips = {side:set() for side in ("left","right")}
        any_finger_hit = near_holder_hit = far_holder_hit = False
        for shape0,shape1 in self.rt.shape_contacts:
            for a,b in ((shape0,shape1),(shape1,shape0)):
                if not a.startswith(METER_BODY):
                    continue
                for side,contacts in meter_grips.items():
                    grip = f"{ROBOT_GEOM}/{side}_gripper_link"
                    if b.startswith(grip):
                        any_finger_hit = True
                    for finger in (1,2):
                        if b.startswith(f"{ROBOT_GEOM}/{side}_gripper_finger_link{finger}"):
                            contacts.add(finger)
                            any_finger_hit = True
                near_holder_hit |= "Coll_NearHolder_" in b
                far_holder_hit |= "Coll_FarHolder_" in b
        meter_held = any(len(contacts)==2 for contacts in meter_grips.values())

        # 3D beam occlusion check against live arm links and body links
        arm_boxes = self._world_boxes(self.arm_extents)
        body_boxes = self._world_boxes(self.body_extents)
        arm_in_beam, body_occludes = self.model.check_beam_occlusion(sensor_xyz, arm_boxes, body_boxes)

        # Secondary analytical reference model (tracks constant lamp & room baseline integrity)
        ph_ref = self.model.update(
            t,
            sensor_xyz,
            sensor_normal,
            occluded=bool(arm_in_beam or body_occludes),
            occluder_boxes=arm_boxes + body_boxes,
        )

        # Authoritative REAL Isaac Sim RTX Path-Traced Photometric Reading!
        if self.rtx_enabled and self._rep is not None:
            if self.rt.steps % 20 == 0:
                self.rt.render_probe(self._rep.orchestrator)
                self._read_rtx_probe()

            if self._rtx_last_t is None:
                self._rtx_filtered_lux = self._rtx_instant_lux
            else:
                dt = max(0.0, t - self._rtx_last_t)
                alpha = 1.0 - math.exp(-dt / max(1e-3, self.tau_s))
                self._rtx_filtered_lux += alpha * (self._rtx_instant_lux - self._rtx_filtered_lux)
            self._rtx_last_t = t

            # Authentic Hioki FT3425 ADC display register: ~2.2 Hz refresh + Schmitt hysteresis deadband!
            # Fast-tracks large optical steps (> 22 lx, e.g. curtain drawing) while locking rock-steady once settled!
            diff_disp = abs(self._rtx_filtered_lux - self._rtx_displayed_lux)
            deadband = max(self.display_hysteresis_lx, self.display_hysteresis_pct * max(self._rtx_displayed_lux, 1.0))
            if (diff_disp >= 22.0 and (t - self._last_disp_t) >= 0.16) or (
                diff_disp >= deadband and (t - self._last_disp_t) >= self.display_refresh_s
            ):
                self._rtx_displayed_lux = _quantize_hioki_lux(self._rtx_filtered_lux)
                self._last_disp_t = t

            self._rtx_history.append((t, self._rtx_displayed_lux))
            cutoff = t - 1.0
            while len(self._rtx_history) > 2 and self._rtx_history[0][0] < cutoff:
                self._rtx_history.pop(0)
            vals = [v for _, v in self._rtx_history]
            span = (max(vals) - min(vals)) if len(vals) >= 10 else 999.0
            rtx_stable = bool(
                (t - self._rtx_history[0][0]) >= 0.8
                and span <= float(self.cfg["photometry"]["reading_stability_band_lx"])
            )

            instant_lux = round(self._rtx_instant_lux, 2)
            displayed_lux = self._rtx_displayed_lux
            is_stable = rtx_stable
        else:
            instant_lux = float(ph_ref["instant_lux"])
            displayed_lux = _quantize_hioki_lux(float(ph_ref["displayed_lux"]))
            is_stable = bool(ph_ref["stable"])

        # Determine active station tag & display status
        if near_holder_hit:
            tag = "NEAR 0.90 m"
        elif far_holder_hit:
            tag = "FAR 1.80 m"
        else:
            tag = "TRANSIT"

        if (arm_in_beam or body_occludes) and (near_holder_hit or far_holder_hit):
            st_lbl = "BEAM OCCLUDED"
        elif (near_holder_hit or far_holder_hit) and not full_curtain_closed:
            st_lbl = "UNSHIELDED"
        elif is_stable and (near_holder_hit or far_holder_hit) and full_curtain_closed:
            st_lbl = "STABLE"
        elif near_holder_hit or far_holder_hit:
            st_lbl = "SETTLING..."
        else:
            st_lbl = "LIVE"

        sample = {
            "t": t,
            "base_xyyaw": [float(bp[0]), float(bp[1]), float(base_yaw)],
            "base_speed": float(np.linalg.norm(bvel[:2])) if math.isfinite(float(bvel[0])) else math.inf,
            "base_yaw_rate": abs(float(bomega[2])) if math.isfinite(float(bomega[2])) else math.inf,
            "meter_xyz": [float(mp[0]), float(mp[1]), float(mp[2])],
            "meter_speed": float(np.linalg.norm(mvel)) if math.isfinite(float(mvel[0])) else math.inf,
            "meter_spin": float(np.linalg.norm(momega)) if math.isfinite(float(momega[0])) else math.inf,
            "meter_tilt_deg": float(tilt_deg),
            "sensor_xyz": [float(sensor_xyz[0]), float(sensor_xyz[1]), float(sensor_xyz[2])],
            "sensor_normal": [float(sensor_normal[0]), float(sensor_normal[1]), float(sensor_normal[2])],
            "right_grip_width": float(rgap),
            "left_grip_width": float(lgap),
            "curtain_lead_x_m": round(curtain_lead_x, 5),
            "curtain_closure_frac": round(curtain_closure_frac, 4),
            "full_curtain_closed": full_curtain_closed,
            "full_curtain_open": full_curtain_open,
            "meter_held": meter_held,
            "finger_meter_contact": bool(any_finger_hit),
            "near_holder_contact": bool(near_holder_hit),
            "far_holder_contact": bool(far_holder_hit),
            "arm_in_beam": bool(arm_in_beam),
            "body_occludes_probe": bool(body_occludes),
            "lamp_power_w": float(ph_ref["lamp_power_w"]),
            "background_lux": float(ph_ref["background_lux"]),
            "transmission_frac": float(ph_ref["transmission_frac"]),
            "rtx_raw_lum": round(float(self._rtx_raw_lum), 6),
            "rtx_instant_lux": round(float(self._rtx_raw_lux), 2),
            "instant_lux": float(instant_lux),
            "displayed_lux": float(displayed_lux),
        }
        self.last = sample
        self.state.update(sample)
        if st_lbl == "STABLE":
            station = "near" if near_holder_hit else "far"
            self._display_readings[station] = displayed_lux
        self._update_displays(displayed_lux, st_lbl, tag, full_curtain_closed)
        return sample
