"""Map outward fingertip travel onto the original signed joint coordinates."""
from simbench.workcell.native_session import NativeSession


class SignedJawSession(NativeSession):
    def __init__(self, app, workcell, config, setup, *, frame_checked=False):
        from pxr import UsdPhysics

        super().__init__(app, workcell, config, setup, frame_checked=frame_checked)
        for side, signs in setup["finger_signs"].items():
            ranges = []
            for name, sign in zip(setup["finger_joints"][side], signs, strict=True):
                joint = UsdPhysics.PrismaticJoint.Get(self.stage, setup["joints"][name])
                ranges.append(sorted(sign * bound for bound in
                    (joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get())))
            self.gripper_limits[side] = [max(pair[0] for pair in ranges), min(pair[1] for pair in ranges)]
        self.joint_limits.update(getattr(workcell, "joint_limits", {}))
