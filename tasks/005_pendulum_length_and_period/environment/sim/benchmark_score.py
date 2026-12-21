"""Independent pendulum checkpoints derived from the independent physical validator."""

import math


CRITERIA = (
    "hold_short_at_rest",
    "release_short_and_withdraw",
    "measure_short_period",
    "recapture_and_brake",
    "turn_reel_while_supporting",
    "release_reel_and_stabilize",
    "hold_long_at_rest",
    "release_long_and_withdraw",
    "measure_long_period",
)

EXPERT_ONLY_TRIAL_CHECKS = ("held_motion_started_near_zero", "opening_attachment_point_nearly_stationary")

HOLD_CHECKS = (
    "same_bob_grasped_with_both_fingers",
    "actual_held_motion_reached_30deg",
)
RELEASE_CHECKS = (
    "opening_registered",
    "measured_stationary_hold_precedes_opening",
    "opening_3d_inclination_within_tolerance",
    "opening_actual_COM_length_matches_group",
    "opening_translation_nearly_stationary",
    "opening_orbital_motion_nearly_stationary",
    "opening_orbital_amplitude_matches_30deg",
    "hands_clear_full_sweep_before_timing",
)
LENGTH_CHECKS = (
    "joint_and_body_rotation_agree",
    "actual_long_length",
)
TURN_CHECKS = (
    *LENGTH_CHECKS,
    "ball_continuously_held",
    "ball_still_held",
)
SETTLE_CHECKS = (
    "wheel_hand_released_for_stability_window",
    "actual_length_stable_after_wheel_release",
    "actual_wheel_position_stable",
)


def _select(checks, names):
    return {name: checks.get(name) for name in names}


def reel_turn_checks(checks, measurements):
    return {**_select(checks, TURN_CHECKS),
            "wheel_paid_out_with_finger_contact": measurements.get("wheel_paid_out_with_finger_contact")}


def _passed(checks):
    return bool(checks) and all(value is True for value in checks.values())


def _pendulum_pose(row):
    state = row.get("mechanism", {})
    pose = {key: state.get(key) for key in ("angle_deg", "length_m", "linear_speed_m_s", "orbital_rate_rad_s")}
    if "attachment_velocity_m_s" in state:
        pose["attachment_speed_m_s"] = math.hypot(*state["attachment_velocity_m_s"])
    return pose


def _preparation_passed(hold, release):
    return (hold[0] is not None and release[0] is not None and hold[0] <= release[0]
            and _passed(hold[1]) and _passed(release[1]))


def _trial_steps(group, *, end_checks=()):
    checks = group["checks"]
    hold, opening, free = (group.get(key) or {} for key in ("hold", "opening", "free_start"))
    hold_checks = {"measured_rest_pose": bool(hold), **_select(checks, HOLD_CHECKS)}
    release_names = (*RELEASE_CHECKS, "matched_actual_release_angles") if "matched_actual_release_angles" in checks else RELEASE_CHECKS
    release_checks = _select(checks, release_names)
    measurement_checks = {
        name: value for name, value in checks.items()
        if name not in (*HOLD_CHECKS, *release_names, *EXPERT_ONLY_TRIAL_CHECKS)
    }
    measurement_checks.update(end_checks)
    hold_step = (hold.get("time_s"), hold_checks, {
        "pose": _pendulum_pose(hold),
        "bilateral_contact_s": group.get("bilateral_contact_s"),
    })
    release_step = (free.get("time_s"), release_checks, {
        "opening": _pendulum_pose(opening),
        "opening_time_s": opening.get("time_s"),
        "minimum_clearance_m": min(free.get("hand_sweep_clearance_m", {}).values(), default=None),
    })
    measurement_checks["valid_release_for_this_measurement"] = _preparation_passed(hold_step, release_step)
    return (
        hold_step,
        release_step,
        (group.get("closed_s"), measurement_checks, {
            "nominal_length_m": group.get("nominal_length_m"),
            "actual_mean_length_m": group.get("actual_mean_length_m"),
            "period_s": group.get("period_mean_s"),
            "period_relative_error": group.get("period_relative_error"),
            "period_cv": group.get("period_cv"),
            "same_direction_crossings": len(group["crossings"]),
        }),
    )


def _keep_completed_preparation(steps, previous):
    if previous is not None and not _preparation_passed(*steps[:2]):
        return (*previous, steps[2])
    return steps


def completed_preparation(group):
    hold, release, _ = _trial_steps(group)
    if _preparation_passed(hold, release):
        return hold, release
    return None


def score(raw, *, turn=None, preparations=(None, None)):
    short, long = raw["trials"]
    checks = raw["checks"]
    capture = raw.get("capture") or {}
    adjustment = raw.get("adjustment") or {}
    end_checks = adjustment.get("end_checks") or {}
    measurements = adjustment.get("measurements") or {}
    turn = turn or {"time_s": adjustment.get("end_s"), "checks": reel_turn_checks(end_checks, measurements),
                    "measurements": measurements}
    steps = (
        *_keep_completed_preparation(_trial_steps(short), preparations[0]),
        (adjustment.get("start_s"), {
            **(adjustment.get("start_checks") or {}),
            "recaptured_and_braked": checks.get("physical_capture_and_braking_between_groups"),
        }, {
            "bilateral_contact_s": capture.get("bilateral_contact_s"),
            "capture_pose": _pendulum_pose({"mechanism": capture.get("braked") or {}}),
        }),
        (turn.get("time_s"), turn["checks"], _select(turn["measurements"], (
            "actual_length_m", "actual_net_turns", "delta_actual_length_m",
            "hold_coverage_fraction", "reel_motion_started_s",
        ))),
        (adjustment.get("end_s"), {
            **_select(end_checks, SETTLE_CHECKS),
            "completed_supported_adjustment": checks.get("true_two_turn_length_adjustment_completed"),
        }, _select(measurements, ("stability_length_span_m", "stability_wheel_angular_span_rad"))),
        *_keep_completed_preparation(
            _trial_steps(long, end_checks=_select(checks, ("finished_after_second_measurement",))), preparations[1],
        ),
    )
    scoring = {}
    for criterion, (time_s, evidence_checks, details) in zip(CRITERIA, steps, strict=True):
        passed = time_s is not None and time_s >= 0 and _passed(evidence_checks)
        evidence = {"status": "passed" if passed else "failed",
                    "time_s": time_s, "checks": evidence_checks, **details}
        scoring[criterion] = {"passed": passed, "evidence": evidence}
    success = all(result["passed"] for result in scoring.values())
    if raw["success"] and not success:
        raise ValueError("Step scoring disagrees with the native physical verdict")
    failed = [name for name, result in scoring.items() if result["evidence"]["status"] == "failed"]
    limits = dict(raw.get("limits", {}))
    if "length_change_tolerance_m" in limits:
        limits["wheel_stability_length_tolerance_m"] = limits.pop("length_change_tolerance_m")
    return {"success": success, "scoring_checks": scoring, "limits": limits,
            "failed": failed, "simulated_s": raw["physical_end_time_s"]}
