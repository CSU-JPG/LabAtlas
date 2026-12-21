"""Independently check potometer resets and fresh, uninterrupted timed readings."""
import numpy as np
from pxr import Usd, UsdGeom


class IndependentPotometerVerifier:
    STEPS = ('stage1_open_valve_and_reset_bubble', 'stage2_close_valve_and_start_still_timer', 'stage3_retract_clear_still_wait', 'stage4_reset_bubble_and_close_valve', 'stabilize_fan', 'stage5_fan_on_stabilize_rezero_and_start_wind_timer', 'stage6_wind_wait_and_turn_off_fan')

    def __init__(self, stage, cfg):
        self.duration = float(cfg["process_model"]["countdown_duration_s"])
        self.stabilize_duration = float(cfg["process_model"]["airflow_stabilize_s"])
        self.prims = {
            "tcp": stage.GetPrimAtPath("/World/UR5eRobot/Gripper/Robotiq_2F_85/base_link/grip_frame"),
            "potometer_base": stage.GetPrimAtPath("/World/TaskObjects/Potometer/FixedBase"),
            "water_beaker": stage.GetPrimAtPath("/World/TaskObjects/DistalWaterBeaker"),
            "timer_body": stage.GetPrimAtPath("/World/TaskObjects/Timer/FixedBody"),
            "fan_body": stage.GetPrimAtPath("/World/TaskObjects/Fan/FixedBody"),
            "fan_rotor": stage.GetPrimAtPath("/World/TaskObjects/Fan/FanRotor"),
        }
        self.instruments = {name: self.prims[name] for name in (
            "potometer_base", "water_beaker", "timer_body", "fan_body") if self.prims[name]}
        self.previous_rotor = None
        self.previous_time = None
        self.rotor_speed = 0.
        self.fan_run_started = None
        self.fan_run_peak = 0.
        self.reset_count = 0
        self.opened_at_zero = False
        self.opened_at_zero_with_airflow = False
        self.wind_zeroed = False
        self.previous_timer_running = False
        self.countdown = None
        self.timer_outcomes = {}
        self.accepted_still = None
        self.accepted_wind = None
        self.completed = {}
        self.latest = {}

    @staticmethod
    def _world_pos(prim) -> np.ndarray:
        t = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        return np.array([float(t[0]), float(t[1]), float(t[2])], dtype=np.float64)

    def _rotor_angle_deg(self) -> float:
        p = self.prims["fan_rotor"]
        b = self.prims["fan_body"]
        if not p or not b:
            return 0.0
        mb = UsdGeom.Xformable(b).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        mr = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        rel = mr * mb.GetInverse()
        # Extract rotation around local Y
        # Use rotation matrix directly for clean angle in (-180, 180]
        x_dir = rel.TransformDir((1.0, 0.0, 0.0))
        return float(np.degrees(np.arctan2(-x_dir[2], x_dir[0])))

    def _is_tcp_clear_of_scale(self, tcp_pos: np.ndarray) -> bool:
        in_xy = (-0.12 <= tcp_pos[0] <= 0.26) and (0.68 <= tcp_pos[1] <= 0.88)
        return (not in_xy) or (tcp_pos[2] >= 1.09)

    def _credit(self, index, evidence):
        self.completed.setdefault(self.STEPS[index], dict(evidence))

    def update(self, state):
        t = state["sim_time_s"]
        angle = self._rotor_angle_deg()
        if self.previous_time is not None and t > self.previous_time:
            self.rotor_speed = abs((angle - self.previous_rotor + 180.) % 360. - 180.) / (t - self.previous_time)
        self.previous_time, self.previous_rotor = t, angle
        tcp = self._world_pos(self.prims["tcp"]) if self.prims["tcp"] else np.zeros(3)
        clear = bool(self._is_tcp_clear_of_scale(tcp))
        fan = state["fan_speed"]
        connected = state["fan_plugged_in"]
        opened = state["stopcock_open"]
        running = state["timer_running"]
        count = state["timer_completed_count"]
        self.latest = {
            "time_s": t, "fan_speed": fan, "fan_plugged_in": connected,
            "rotor_speed_deg_s": self.rotor_speed, "stopcock_angle_deg": state["stopcock_angle_deg"],
            "bubble_pos_mm": state["bubble_pos_mm"], "timer_running": running,
            "timer_remaining_s": state["timer_remaining_s"], "timer_completed_count": count,
        }

        if fan != 1 or not connected:
            self.fan_run_started = None
            self.fan_run_peak = 0.
            self.wind_zeroed = self.opened_at_zero_with_airflow = False
        elif self.fan_run_started is None:
            self.fan_run_started = t
        self.fan_run_peak = max(self.fan_run_peak, self.rotor_speed) if self.fan_run_started is not None else 0.
        airflow_elapsed = t - self.fan_run_started if self.fan_run_started is not None else 0.
        airflow_ready = airflow_elapsed + 1e-9 >= self.stabilize_duration and self.fan_run_peak > 200.
        if airflow_ready:
            self._credit(4, {**self.latest, "wind_stabilize_elapsed_s": airflow_elapsed,
                             "peak_rotor_deg_s": self.fan_run_peak})

        if opened:
            self.wind_zeroed = False
            if state["bubble_pos_mm"] <= 7.:
                self.opened_at_zero = True
                self.opened_at_zero_with_airflow |= airflow_ready
                self._credit(0, self.latest)
        elif self.opened_at_zero:
            self.reset_count += 1
            if self.reset_count >= 2 and fan == 0:
                self._credit(3, {**self.latest, "reset_and_close_count": self.reset_count})
            self.wind_zeroed = self.opened_at_zero_with_airflow and airflow_ready
            self.opened_at_zero = self.opened_at_zero_with_airflow = False
        self.latest.update(reset_and_close_count=self.reset_count,
                           wind_zeroed_after_stabilization=self.wind_zeroed,
                           wind_stabilize_elapsed_s=airflow_elapsed)

        if running and not self.previous_timer_running:
            speed = 0 if fan == 0 and self.reset_count else 1 if airflow_ready and self.wind_zeroed else None
            self.countdown = None
            full_start = state["timer_remaining_s"] >= self.duration - .02
            if not opened and full_start and speed is not None:
                self._credit(1 if speed == 0 else 5, self.latest)
                self.countdown = {"fan_speed": speed, "start_s": t, "completion_before": count,
                                  "valid_conditions": True, "tcp_clear": True, "min_tcp_z_m": None,
                                  "instrument_drifts_mm": dict.fromkeys(self.instruments, 0.)}
                if speed == 1:
                    self.countdown["instrument_start_m"] = {
                        name: self._world_pos(prim).tolist() for name, prim in self.instruments.items()}
        self.previous_timer_running = running
        if self.countdown is not None:
            self._update_countdown(state, clear, float(tcp[2]))
        if self.accepted_wind is not None and fan == 0 and self.rotor_speed < 40. and clear:
            self._credit(6, {**self.accepted_wind, **self.latest,
                             "fan_speed_final": fan, "rotor_deg_s_final": self.rotor_speed})

    def _update_countdown(self, state, clear, tcp_z):
        run = self.countdown
        t = state["sim_time_s"]
        speed = run["fan_speed"]
        run["valid_conditions"] &= (not state["stopcock_open"] and state["fan_speed"] == speed
                                    and (speed == 0 or state["fan_plugged_in"]))
        if t - run["start_s"] > 2.5:
            run["tcp_clear"] &= clear
            current = run["min_tcp_z_m"]
            run["min_tcp_z_m"] = tcp_z if current is None else min(tcp_z, current)
        if speed == 1:
            for name, start in run["instrument_start_m"].items():
                drift = 1000. * float(np.linalg.norm(self._world_pos(self.instruments[name]) - start))
                run["instrument_drifts_mm"][name] = max(run["instrument_drifts_mm"][name], drift)
        if state["timer_running"]:
            return
        self.countdown = None
        reading = state["still_delta_mm" if speed == 0 else "wind_delta_mm"]
        fresh = state["timer_completed_count"] > run["completion_before"]
        evidence = {**run, "ended_s": t, "duration_s": t - run["start_s"],
                    "reading_mm": reading, "fresh_completion": fresh}
        self.timer_outcomes[speed] = evidence
        if not (fresh and t - run["start_s"] >= self.duration - .01
                and reading is not None and run["valid_conditions"] and run["tcp_clear"]):
            return
        if speed == 0:
            self.accepted_still = reading
            self._credit(2, {**evidence, "time_s": t, "still_delta_mm": reading})
        elif all(value < 15. for value in run["instrument_drifts_mm"].values()):
            self.accepted_wind = {**evidence, "wind_delta_mm": reading}

    def result(self, state):
        checks = {}
        for i, step in enumerate(self.STEPS):
            passed = step in self.completed
            evidence = dict(self.completed.get(step, self.latest))
            timer_speed = {2: 0, 6: 1}.get(i)
            if not passed and timer_speed in self.timer_outcomes:
                evidence["last_timer_outcome"] = self.timer_outcomes[timer_speed]
            if i == 6:
                passed = passed and state["fan_speed"] == 0 and self.rotor_speed < 40.
                still = self.accepted_still
                wind = evidence.get("wind_delta_mm")
                if wind is None and self.accepted_wind is not None:
                    wind = self.accepted_wind["wind_delta_mm"]
                evidence.update(
                    still_delta_mm=still, wind_delta_mm=wind, fan_speed_final=state["fan_speed"],
                    rotor_deg_s_final=self.rotor_speed,
                    wind_vs_still_ratio=round(wind / still, 2) if wind is not None and still else None,
                )
            checks[step] = {"passed": passed, "evidence": {"status": "passed" if passed else "failed", **evidence}}
        return {"scoring_policy": "independent_progress",
                "success": all(row["passed"] for row in checks.values()), "scoring_checks": checks}
