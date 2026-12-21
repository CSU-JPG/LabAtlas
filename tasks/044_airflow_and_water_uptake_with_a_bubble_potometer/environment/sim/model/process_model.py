"""1D hydraulic pressure-driven & volume-conserving process model for bubble_potometer_wind."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


@dataclass
class PotometerTaskState:
    sim_time_s: float = 0.0
    bubble_pos_mm: float = 55.0
    stopcock_angle_deg: float = 0.0
    stopcock_open: bool = False
    fan_speed: int = 0
    fan_plugged_in: bool = True
    wind_stabilize_elapsed_s: float = 0.0
    wind_airflow_factor: float = 0.0          # Smooth 1st-order boundary-layer airflow factor [0..1]
    capillary_pressure_pa: float = -180.0     # Net driving pressure across capillary column (Pa)
    flow_rate_uL_s: float = 0.0               # Volumetric flow rate in 1 mm bore capillary (uL/s)
    water_transpired_uL: float = 0.0          # Cumulative water taken up by plant shoot (uL)
    reservoir_water_level_ratio: float = 1.0  # Fraction of initial reservoir water column remaining
    beaker_water_level_ratio: float = 1.0     # Fraction of initial 25 mL beaker water remaining
    timer_running: bool = False
    timer_remaining_s: float = 30.0
    timer_completed_count: int = 0
    still_delta_mm: float | None = None
    wind_delta_mm: float | None = None
    _prev_btn_pressed: bool = False
    _prev_key0_pressed: bool = False
    _prev_key1_pressed: bool = False
    _prev_key2_pressed: bool = False
    _timer_start_bubble_mm: float = 5.0
    _timer_fan_speed: int = 0
    _timer_valid: bool = False


class BubblePotometerProcess:
    """Couples real PhysX joint states to a 1D hydraulic pressure + volume-conservation model.

    Hydraulic equations (1D Hagen-Poiseuille lumped model, 1 mm bore capillary A_cap = 0.7854 mm^2):
      - Closed stopcock: leaf transpiration creates negative xylem suction pressure P_transp(t)
        (modulated smoothly by fan boundary-layer conductance), drawing water from the distal
        25 mL beaker through the capillary at Q = -P_transp / R_cap, advancing the air bubble
        toward the shoot (+mm) while conserving beaker water volume.
      - Open stopcock: elevated water column in the vertical reservoir applies positive hydrostatic
        head P_res = rho * g * h_head across stopcock orifice resistance R_valve(theta), overcoming
        transpiration suction and pushing the capillary water column & air bubble right (-mm) back
        toward the zero mark while lowering the visible reservoir water level by exact volume conservation.
    """

    RHO_WATER = 998.0                 # kg/m^3
    G_ACCEL = 9.81                    # m/s^2
    CAP_BORE_RADIUS_M = 0.0005        # 1.0 mm bore capillary
    CAP_AREA_M2 = math.pi * (0.0005 ** 2)        # 7.854e-7 m^2 (0.7854 uL per mm)
    RES_INNER_RADIUS_M = 0.0077       # 15.4 mm inner diameter glass reservoir
    RES_AREA_M2 = math.pi * (0.0077 ** 2)
    RES_INIT_HEIGHT_M = 0.0315
    BEAKER_INNER_RADIUS_M = 0.0151
    BEAKER_AREA_M2 = math.pi * (0.0151 ** 2)
    BEAKER_INIT_HEIGHT_M = 0.0352

    def __init__(self, stage: Usd.Stage, cfg: dict):
        self.stage = stage
        self.cfg = cfg["process_model"]
        self.state = PotometerTaskState(
            bubble_pos_mm=float(self.cfg["initial_bubble_mm"]),
            timer_remaining_s=float(self.cfg["countdown_duration_s"]),
        )
        self.pot_root = "/World/TaskObjects/Potometer"
        self.beaker_root = "/World/TaskObjects/DistalWaterBeaker"
        self.timer_root = "/World/TaskObjects/Timer"
        self.fan_root = "/World/TaskObjects/Fan"
        self._init_xforms()

    def _init_xforms(self):
        self._bubble_prim = self.stage.GetPrimAtPath(f"{self.pot_root}/AirBubble")
        self._res_water_prim = self.stage.GetPrimAtPath(f"{self.pot_root}/ReservoirWater")
        self._beaker_water_prim = self.stage.GetPrimAtPath(f"{self.beaker_root}/WaterVolume")
        self._shoot_prim = self.stage.GetPrimAtPath(f"{self.pot_root}/ShootPivot")
        self._stopcock_prim = self.stage.GetPrimAtPath(f"{self.pot_root}/StopcockPlug")
        self._pot_base_prim = self.stage.GetPrimAtPath(f"{self.pot_root}/FixedBase")
        self._timer_btn_prim = self.stage.GetPrimAtPath(f"{self.timer_root}/BtnStartStop")
        self._timer_base_prim = self.stage.GetPrimAtPath(f"{self.timer_root}/FixedBody")
        self._fan_base_prim = self.stage.GetPrimAtPath(f"{self.fan_root}/FixedBody")
        self._fan_rotor_joint = self.stage.GetPrimAtPath(f"{self.fan_root}/Physics/RotorJoint")
        self._key_prims = {
            0: self.stage.GetPrimAtPath(f"{self.fan_root}/KeySpeed0"),
            1: self.stage.GetPrimAtPath(f"{self.fan_root}/KeySpeed1"),
            2: self.stage.GetPrimAtPath(f"{self.fan_root}/KeySpeed2"),
        }
        self._key_joints = {
            0: self.stage.GetPrimAtPath(f"{self.fan_root}/Physics/KeySpeed0Joint"),
            1: self.stage.GetPrimAtPath(f"{self.fan_root}/Physics/KeySpeed1Joint"),
            2: self.stage.GetPrimAtPath(f"{self.fan_root}/Physics/KeySpeed2Joint"),
        }
        self._key_rest_z = {}
        self._btn_rest_pos = None
        self._lcd_tex_prim = self.stage.GetPrimAtPath(f"{self.timer_root}/_materials/MAT_LCDDisplay/Image_Texture")
        self._timer_tex_dir = (
            Path(__file__).resolve().parents[1]
            / "scene/timer"
        )
        self._last_lcd_key = None
        self.capture_rest_references()

    def capture_rest_references(self):
        if self._timer_btn_prim and self._timer_base_prim:
            self._btn_rest_pos = self._relative_pos(self._timer_base_prim, self._timer_btn_prim)
        for k, kp in self._key_prims.items():
            if kp and self._fan_base_prim:
                self._key_rest_z[k] = float(self._relative_pos(self._fan_base_prim, kp)[2])

    @staticmethod
    def _relative_pos(base_prim, child_prim) -> Gf.Vec3d:
        m_base = UsdGeom.Xformable(base_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        m_child = UsdGeom.Xformable(child_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return (m_child * m_base.GetInverse()).ExtractTranslation()

    @staticmethod
    def _relative_rot_y_deg(base_prim, child_prim) -> float:
        m_base = UsdGeom.Xformable(base_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        m_child = UsdGeom.Xformable(child_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        rel = m_child * m_base.GetInverse()
        return float(rel.ExtractRotation().Decompose(Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))[1])

    def reset(self):
        self.state = PotometerTaskState(
            bubble_pos_mm=float(self.cfg["initial_bubble_mm"]),
            timer_remaining_s=float(self.cfg["countdown_duration_s"]),
        )
        self._last_lcd_key = None
        self._apply_visuals()
        self._set_fan_speed(0)

    def _set_fan_speed(self, speed: int):
        self.state.fan_speed = speed if self.state.fan_plugged_in else 0
        if self._fan_rotor_joint:
            drv = UsdPhysics.DriveAPI.Get(self._fan_rotor_joint, "angular")
            if drv:
                vel = {0: 0.0, 1: 1080.0, 2: 1620.0}.get(self.state.fan_speed, 0.0)
                drv.GetTargetVelocityAttr().Set(vel)
        for k, jp in self._key_joints.items():
            if jp:
                drv = UsdPhysics.DriveAPI.Get(jp, "linear")
                if drv:
                    drv.GetTargetPositionAttr().Set(-0.0036 if (k == self.state.fan_speed and k > 0) else 0.0)

    def _apply_visuals(self):
        # 1. AirBubble translation along horizontal capillary: 0 mm -> x=0.152 m, 150 mm -> x=0.002 m
        if self._bubble_prim:
            mm_clamped = max(0.0, min(150.0, self.state.bubble_pos_mm))
            x_loc = 0.152 - (mm_clamped / 1000.0)
            xf = UsdGeom.Xformable(self._bubble_prim)
            ops = xf.GetOrderedXformOps()
            t_op = next((o for o in ops if o.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
            if t_op is None:
                t_op = xf.AddTranslateOp()
            t_op.Set(Gf.Vec3d(x_loc, 0.0, 0.073))

        # 2. Reservoir water level visual update (drops smoothly when stopcock opens under hydrostatic head)
        if self._res_water_prim:
            xf = UsdGeom.Xformable(self._res_water_prim)
            ops = xf.GetOrderedXformOps()
            s_op = next((o for o in ops if o.GetOpType() == UsdGeom.XformOp.TypeScale), None)
            if s_op is None:
                s_op = xf.AddScaleOp()
            s_op.Set(Gf.Vec3f(1.0, 1.0, float(max(0.20, min(1.0, self.state.reservoir_water_level_ratio)))))

        # 3. Distal 25 mL beaker water level visual update (volume conserved as capillary draws water)
        if self._beaker_water_prim:
            xf = UsdGeom.Xformable(self._beaker_water_prim)
            ops = xf.GetOrderedXformOps()
            s_op = next((o for o in ops if o.GetOpType() == UsdGeom.XformOp.TypeScale), None)
            if s_op is None:
                s_op = xf.AddScaleOp()
            s_op.Set(Gf.Vec3f(1.0, 1.0, float(max(0.50, min(1.0, self.state.beaker_water_level_ratio)))))

        # 4. Gentle realistic foliage sway coupled to smooth airflow factor
        if self._shoot_prim:
            amp = (4.5 if self.state.fan_speed <= 1 else 7.5) * self.state.wind_airflow_factor
            sway_deg = amp * (
                0.65
                + 0.35 * math.sin(2.0 * math.pi * 2.4 * self.state.sim_time_s)
                + 0.15 * math.sin(2.0 * math.pi * 5.7 * self.state.sim_time_s)
            )
            xf = UsdGeom.Xformable(self._shoot_prim)
            ops = xf.GetOrderedXformOps()
            r_op = next((o for o in ops if o.GetOpType() == UsdGeom.XformOp.TypeRotateY), None)
            if r_op is None:
                r_op = xf.AddRotateYOp()
            r_op.Set(sway_deg)

        # 5. Live Traceable 5665TR LCD countdown display texture
        if self._lcd_tex_prim:
            if self.state.timer_running:
                sec = max(1, min(30, int(math.ceil(self.state.timer_remaining_s))))
                key = ("run", sec)
                tex_path = self._timer_tex_dir / "countdown" / f"T_LCD_RUN_{sec:04d}.png"
            elif self.state.timer_completed_count > 0 and self.state.timer_remaining_s <= 0.01:
                key = ("done", 0)
                tex_path = self._timer_tex_dir / "countdown" / "T_LCD_DONE_0000.png"
            else:
                key = ("standby", 30)
                tex_path = self._timer_tex_dir / "T_LCD_Standby_0030.png"
            if key != self._last_lcd_key and tex_path.exists():
                attr = self._lcd_tex_prim.GetAttribute("inputs:file")
                if attr:
                    attr.Set(Sdf.AssetPath(str(tex_path)))
                self._last_lcd_key = key

    def step(self, dt: float) -> PotometerTaskState:
        self.state.sim_time_s += dt

        # 1. Read stopcock angle from real PhysX body transform
        if self._stopcock_prim and self._pot_base_prim:
            ang = abs(self._relative_rot_y_deg(self._pot_base_prim, self._stopcock_prim))
            self.state.stopcock_angle_deg = ang
            self.state.stopcock_open = ang >= float(self.cfg["stopcock_open_threshold_deg"])

        # 2. Read timer start/stop button depression from real PhysX contact
        if self._timer_btn_prim and self._timer_base_prim and self._btn_rest_pos is not None:
            cur = self._relative_pos(self._timer_base_prim, self._timer_btn_prim)
            dep = float((cur - self._btn_rest_pos).GetLength())
            pressed = dep >= 0.0012
            if pressed and not self.state._prev_btn_pressed:
                if not self.state.timer_running:
                    self.state.timer_running = True
                    self.state.timer_remaining_s = float(self.cfg["countdown_duration_s"])
                    self.state._timer_start_bubble_mm = self.state.bubble_pos_mm
                    self.state._timer_fan_speed = self.state.fan_speed
                    self.state._timer_valid = True
                    if self.state.fan_speed == 0:
                        self.state.still_delta_mm = None
                    elif self.state.fan_speed == 1:
                        self.state.wind_delta_mm = None
                else:
                    self.state.timer_running = False
            self.state._prev_btn_pressed = pressed

        # 3. Read fan piano keys (0/1/2) from real PhysX contact
        for k in (0, 1, 2):
            kp = self._key_prims.get(k)
            if kp and self._fan_base_prim and k in self._key_rest_z:
                dz = float(self._relative_pos(self._fan_base_prim, kp)[2]) - self._key_rest_z[k]
                pressed = dz <= -0.0022
                attr = f"_prev_key{k}_pressed"
                if pressed and not getattr(self.state, attr):
                    self._set_fan_speed(k)
                setattr(self.state, attr, pressed)

        # 4. Smooth 1st-order airflow / boundary-layer conductance evolution (tau = 0.8 s)
        target_air = 1.0 if self.state.fan_speed >= 1 else 0.0
        self.state.wind_airflow_factor += (target_air - self.state.wind_airflow_factor) * min(1.0, dt / 0.8)
        if self.state.fan_speed > 0:
            self.state.wind_stabilize_elapsed_s += dt
        else:
            self.state.wind_stabilize_elapsed_s = 0.0

        # 5. 1D Hagen-Poiseuille hydraulic pressure-flow + volume conservation
        # Calibrated capillary hydraulic resistance R_cap (Pa * s / m^3) matching real 1 mm bore potometer rates:
        #   still suction P_still = -180 Pa -> v_still = 0.65 mm/s (Q = 0.51 uL/s)
        #   wind  suction P_wind  = -651 Pa -> v_wind  = 2.35 mm/s (Q = 1.85 uL/s)
        v_still_m_s = float(self.cfg["still_uptake_rate_mm_s"]) / 1000.0
        v_wind_m_s = float(self.cfg["wind_uptake_rate_mm_s"]) / 1000.0
        p_still_pa = -180.0
        r_cap = abs(p_still_pa) / (v_still_m_s * self.CAP_AREA_M2)
        p_wind_pa = -abs(p_still_pa) * (v_wind_m_s / v_still_m_s)
        p_transp = p_still_pa + self.state.wind_airflow_factor * (p_wind_pa - p_still_pa)

        # Transpiration always draws water from the shoot cup into the leaf xylem
        q_transp_m3_s = abs(p_transp) / r_cap
        self.state.water_transpired_uL += q_transp_m3_s * 1e9 * dt

        if self.state.stopcock_open:
            # Hydrostatic head from vertical reservoir (z_surface = 0.124 + h_res vs capillary z = 0.073 -> ~0.082 m head => ~800 Pa)
            h_res_m = self.RES_INIT_HEIGHT_M * self.state.reservoir_water_level_ratio
            head_m = (0.124 + h_res_m) - 0.073
            p_res_pa = self.RHO_WATER * self.G_ACCEL * head_m
            # Valve opening conductance scales smoothly with sin(theta)
            valve_open_frac = min(1.0, math.sin(math.radians(self.state.stopcock_angle_deg)) / math.sin(math.radians(65.0)))
            v_reset_max = float(self.cfg["reset_valve_flow_mm_s"]) / 1000.0
            # Net positive pressure pushes bubble toward distal zero line (-mm)
            self.state.capillary_pressure_pa = p_res_pa * valve_open_frac
            v_bubble_m_s = -v_reset_max * valve_open_frac * (head_m / 0.0825)
            zero_mm = float(self.cfg["zero_line_mm"])
            if self.state.bubble_pos_mm > zero_mm:
                dx_mm = max(zero_mm - self.state.bubble_pos_mm, v_bubble_m_s * 1000.0 * dt)
                self.state.bubble_pos_mm += dx_mm
                # Volume discharged from reservoir = capillary displacement + shoot uptake (slightly amplified visually 6x so reservoir drop is subtly perceptible in macro view)
                dv_res_m3 = abs(dx_mm / 1000.0) * self.CAP_AREA_M2
                self.state.reservoir_water_level_ratio = max(
                    0.25,
                    self.state.reservoir_water_level_ratio - (6.0 * dv_res_m3) / (self.RES_AREA_M2 * self.RES_INIT_HEIGHT_M),
                )
                self.state.flow_rate_uL_s = (dx_mm / max(dt, 1e-6)) * (self.CAP_AREA_M2 * 1e6)
            else:
                self.state.flow_rate_uL_s = 0.0
        else:
            # Closed stopcock: negative transpiration pressure pulls bubble & beaker water toward shoot (+mm)
            self.state.capillary_pressure_pa = p_transp
            v_bubble_m_s = q_transp_m3_s / self.CAP_AREA_M2
            dx_mm = v_bubble_m_s * 1000.0 * dt
            new_pos = min(148.0, self.state.bubble_pos_mm + dx_mm)
            actual_dx_m = (new_pos - self.state.bubble_pos_mm) / 1000.0
            self.state.bubble_pos_mm = new_pos
            self.state.flow_rate_uL_s = (actual_dx_m / max(dt, 1e-6)) * self.CAP_AREA_M2 * 1e9
            # Exact volume conservation in distal 25 mL beaker
            dv_beaker_m3 = actual_dx_m * self.CAP_AREA_M2
            self.state.beaker_water_level_ratio = max(
                0.50,
                self.state.beaker_water_level_ratio - dv_beaker_m3 / (self.BEAKER_AREA_M2 * self.BEAKER_INIT_HEIGHT_M),
            )

        # 6. Real-time 1x countdown timer integration
        if self.state.timer_running:
            self.state._timer_valid &= (
                not self.state.stopcock_open and
                self.state._timer_fan_speed == self.state.fan_speed and
                (self.state.fan_speed == 0 or self.state.fan_speed == 1 and self.state.fan_plugged_in))
            self.state.timer_remaining_s = max(0.0, self.state.timer_remaining_s - dt)
            if self.state.timer_remaining_s <= 0.0:
                self.state.timer_running = False
                self.state.timer_completed_count += 1
                delta = self.state.bubble_pos_mm - self.state._timer_start_bubble_mm
                if self.state._timer_valid and self.state._timer_fan_speed == 0:
                    self.state.still_delta_mm = round(delta, 2)
                elif self.state._timer_valid and self.state._timer_fan_speed == 1:
                    self.state.wind_delta_mm = round(delta, 2)

        self._apply_visuals()
        return self.state

    def query_state(self) -> dict:
        s = self.state
        return {
            "sim_time_s": round(s.sim_time_s, 3),
            "bubble_pos_mm": round(s.bubble_pos_mm, 2),
            "stopcock_angle_deg": round(s.stopcock_angle_deg, 2),
            "stopcock_open": s.stopcock_open,
            "fan_speed": s.fan_speed,
            "fan_plugged_in": s.fan_plugged_in,
            "wind_stabilize_elapsed_s": round(s.wind_stabilize_elapsed_s, 3),
            "capillary_pressure_pa": round(s.capillary_pressure_pa, 1),
            "flow_rate_uL_s": round(s.flow_rate_uL_s, 3),
            "water_transpired_uL": round(s.water_transpired_uL, 2),
            "reservoir_water_level_ratio": round(s.reservoir_water_level_ratio, 4),
            "beaker_water_level_ratio": round(s.beaker_water_level_ratio, 5),
            "timer_running": s.timer_running,
            "timer_remaining_s": round(s.timer_remaining_s, 2),
            "timer_completed_count": s.timer_completed_count,
            "still_delta_mm": s.still_delta_mm,
            "wind_delta_mm": s.wind_delta_mm,
        }
