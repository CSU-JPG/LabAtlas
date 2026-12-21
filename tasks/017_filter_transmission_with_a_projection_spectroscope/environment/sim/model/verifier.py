"""Independent placement and optical checks for the projection bench."""
import numpy as np


class IndependentVerifier:
    """Score physical placement, alignment and optical observations."""

    STEPS = ('step1_insert_empty_frame', 'step2_slide_marker_red_end', 'step3_withdraw_observe_full_spectrum', 'step4_return_empty_frame_to_rack', 'step5_insert_red_filter_frame', 'step6_withdraw_observe_red_band')

    def __init__(self, cfg):
        v = cfg['verification']
        bpos = np.asarray(cfg['instruments']['bench']['position_m'], dtype=np.float64)
        bcfg = cfg['instruments']['bench']
        rpos = np.asarray(cfg['instruments']['rack']['position_m'], dtype=np.float64)
        rcfg = cfg['instruments']['rack']

        self.slot_target = np.array([bpos[0] + bcfg['slot_x_local_m'], bpos[1], bpos[2] + bcfg['slot_stop_z_local_m']])
        self.rack_empty = rpos + np.asarray(rcfg['empty_bay_local_m'], dtype=np.float64)
        self.marker_red_y = float(bpos[1] + bcfg['marker_red_end_y_local_m'])

        self.slot_xy_tol = float(v['slot_xy_tol_m'])
        self.slot_z_tol = float(v['slot_z_tol_m'])
        self.rack_xy_tol = float(v['rack_xy_tol_m'])
        self.rack_z_tol = float(v['rack_z_tol_m'])
        self.tilt_tol = float(v['frame_tilt_tol_deg'])
        self.marker_tol = float(v['marker_red_end_tol_m'])
        self.beam_clear_hold_s = float(v['beam_clear_hold_s'])
        self.final_hold_s = float(v['final_observe_hold_s'])

        self.empty_was_seated = False
        self.started = [None] * len(self.STEPS)
        self.completed = {}
        self.observed = {}

    def _in_slot(self, pos, tilt_deg: float) -> bool:
        if pos is None:
            return False
        p = np.asarray(pos, dtype=np.float64)
        return (
            abs(p[0] - self.slot_target[0]) <= self.slot_xy_tol
            and abs(p[1] - self.slot_target[1]) <= self.slot_xy_tol
            and abs(p[2] - self.slot_target[2]) <= self.slot_z_tol
            and tilt_deg <= self.tilt_tol
        )

    def _in_empty_rack(self, pos, tilt_deg: float) -> bool:
        if pos is None:
            return False
        p = np.asarray(pos, dtype=np.float64)
        return (
            abs(p[0] - self.rack_empty[0]) <= self.rack_xy_tol
            and abs(p[1] - self.rack_empty[1]) <= self.rack_xy_tol
            and abs(p[2] - self.rack_empty[2]) <= self.rack_z_tol
            and tilt_deg <= self.tilt_tol
        )

    @staticmethod
    def _grip_released(gripper_opening_m: float, tcp_pos: np.ndarray, frame_pos) -> bool:
        """Frame is genuinely released (not supported by closed fingers)."""
        if frame_pos is None:
            return False
        handle_center = np.asarray(frame_pos, dtype=np.float64) + np.array([0.0, 0.0, 0.070])
        dist = float(np.linalg.norm(tcp_pos - handle_center))
        return (gripper_opening_m >= 0.014) or (dist >= 0.035)

    def update(self, sim_time_s, opt_state, tcp_pos, gripper_opening_m):
        empty = opt_state["empty_frame_pos"]
        red = opt_state["red_frame_pos"]
        empty_tilt = opt_state["empty_frame_tilt_deg"]
        red_tilt = opt_state["red_frame_tilt_deg"]
        marker = opt_state["marker_position_m"]
        marker_error = opt_state["marker_dist_to_red_end_m"]
        marker_released = marker is not None and np.linalg.norm(tcp_pos - marker) >= .035
        empty_seated = bool(self._in_slot(empty, empty_tilt))
        self.empty_was_seated |= empty_seated
        empty_released = self._grip_released(gripper_opening_m, tcp_pos, empty)
        red_released = self._grip_released(gripper_opening_m, tcp_pos, red)
        clear = opt_state["beam_clear"] and opt_state["screen_obs_clear"]
        coverage = opt_state["red_filter_coverage"]
        transmission = opt_state["beam_transmission"]
        short = opt_state["blue_green_relative_intensity"]
        long = opt_state["red_band_relative_intensity"]
        red_seated = self._in_slot(red, red_tilt) and red_released and coverage >= .95
        conditions = (
            empty_seated and empty_released,
            marker_error <= self.marker_tol and marker_released,
            empty_seated and empty_released and clear and coverage < .05 and transmission > .95,
            self.empty_was_seated and self._in_empty_rack(empty, empty_tilt) and empty_released,
            red_seated,
            red_seated and clear and short < .02 and long > .85,
        )
        durations = (.15, .15, self.beam_clear_hold_s, .15, .15, self.final_hold_s)
        evidence = (
            {"empty_frame_pos_m": empty, "slot_stop_z_m": float(self.slot_target[2]),
             "tilt_deg": empty_tilt, "gripper_opening_m": gripper_opening_m, "frame_released": empty_released},
            {"marker_y_world_m": opt_state["marker_y_world"], "red_end_target_y_m": self.marker_red_y,
             "marker_error_mm": marker_error * 1000., "marker_released": bool(marker_released)},
            {"empty_frame_seated": empty_seated, "frame_released": empty_released, "view_clear": clear,
             "beam_transmission": transmission, "red_filter_coverage": coverage,
             "blue_green_intensity": short, "red_band_intensity": long},
            {"empty_frame_rack_pos_m": empty, "rack_empty_bay_m": self.rack_empty.tolist(),
             "tilt_deg": empty_tilt, "empty_frame_was_seated": self.empty_was_seated, "frame_released": empty_released},
            {"red_frame_pos_m": red, "red_filter_coverage": coverage, "tilt_deg": red_tilt,
             "gripper_opening_m": gripper_opening_m, "frame_released": red_released},
            {"red_frame_pos_m": red, "red_filter_coverage": coverage, "frame_released": red_released,
             "view_clear": clear, "blue_green_intensity_darkened": short, "red_band_intensity_bright": long},
        )
        for i, (step, valid, duration, reading) in enumerate(zip(self.STEPS, conditions, durations, evidence)):
            if not valid:
                self.started[i] = None
            elif self.started[i] is None:
                self.started[i] = sim_time_s
            held = 0. if self.started[i] is None else sim_time_s - self.started[i]
            sample = {"time_s": sim_time_s, "hold_duration_s": held, **reading}
            self.observed[step] = sample
            if valid and held + 1e-9 >= duration:
                self.completed.setdefault(step, sample)

    def result(self):
        checks = {}
        for step in self.STEPS:
            passed = step in self.completed
            reading = self.completed.get(step, self.observed.get(step, {}))
            checks[step] = {"passed": passed,
                            "evidence": {"status": "passed" if passed else "failed", **reading}}
        return {"scoring_policy": "independent_progress",
                "success": all(row["passed"] for row in checks.values()), "scoring_checks": checks}
