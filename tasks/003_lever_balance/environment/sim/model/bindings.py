import json
import numpy as np
from scipy.spatial.transform import Rotation
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationManager as SM
from pxr import PhysicsSchemaTools, PhysxSchema, UsdPhysics, UsdShade
from . import robot, scene

def rot(q):
    return Rotation.from_quat(np.roll(np.asarray(q), -1))

def state(body):
    p, q = body.get_world_poses()
    return p.numpy()[0].astype(float), q.numpy()[0].astype(float)


class Expert:
    def __init__(self, metadata, callback=None):
        self.metadata = metadata
        self.system = robot.create_view(metadata)
        self.indices = [metadata["indices"][s]["arm"] for s in ["left", "right"]]
        self.finger_indices = [
            metadata["indices"][s]["fingers"] for s in ["left", "right"]
        ]
        self.hands = [RigidPrim(metadata["arms"][s]["hand"]) for s in ["left", "right"]]
        self.fingers = [
            [RigidPrim(metadata["arms"][s][f]) for f in ["left_finger", "right_finger"]]
            for s in ["left", "right"]
        ]
        self.loads = [RigidPrim(scene.BASE + "/Mass" + str(i)) for i in range(2)]
        self.beam = RigidPrim(scene.BASE + "/Lever/Beam")

        self.targets = [state(h)[0] for h in self.hands]
        self.orient = [rot(state(h)[1]) for h in self.hands]

        self.command_velocity = np.zeros(18)

        self.ee_velocity = [np.zeros(3), np.zeros(3)]
        self.ee_angular = [np.zeros(3), np.zeros(3)]
        self.grip = [0.035, 0.035]

        self.steps = 0
        self.callback = callback
        self.events = []
        self.max_speed = 0.0
        self.max_acceleration = 0.0
        self.last_velocity = None

        self.limit = np.zeros(18)
        for a, f in zip(self.indices, self.finger_indices):
            self.limit[a] = robot.EFFORT_LIMITS
            self.limit[f] = 7.2

        self.hand_rows = [
            metadata["hand_jacobian_indices"][s] for s in ["left", "right"]
        ]
        self.contacts = []
        self.current_phase = "initial"

        self.joint_speed_limit = 1.1
        self.joint_acceleration_limit = 4.4
        self.metadata["task_motion_command_limits"] = {
            "joint_speed_rad_s": 1.1,
            "joint_acceleration_rad_s2": 4.4,
            "quintic_transit_fraction": 0.95,
            "relevel_joint_speed_rad_s": 0.4,
            "relevel_joint_acceleration_rad_s2": 2.5,
            "thread_feedback_joint_speed_rad_s": 0.8,
            "thread_feedback_joint_acceleration_rad_s2": 3.0,
            "thread_schedule_speed_rad_s": 0.55,
            "thread_schedule_acceleration_rad_s2": 1.8,
        }

    def init(self):
        left_q = np.asarray(
            self.metadata.get("initial_left_joint_positions", scene.INITIAL_LEFT_Q),
            dtype=float,
        )
        right_q = np.asarray(
            self.metadata.get("initial_right_joint_positions", scene.INITIAL_RIGHT_Q),
            dtype=float,
        )

        q = robot.home_targets(self.metadata)
        q[0, self.indices[0]] = left_q
        q[0, self.indices[1]] = right_q
        self.metadata["initial_right_joint_positions"] = right_q.tolist()
        self.metadata["initial_left_joint_positions"] = left_q.tolist()
        self.system.set_dof_positions(q)
        self.system.set_dof_position_targets(q)

        for _ in range(240):
            robot.gravity_compensate(self.system, self.metadata)

            SM.step()

        self.targets = [state(h)[0] for h in self.hands]
        self.orient = [rot(state(h)[1]) for h in self.hands]

        initial_q = self.system.get_dof_positions().numpy()[0]
        self.metadata["initial_joint_max_error_rad"] = float(
            np.max(
                np.abs(
                    initial_q[np.r_[self.indices[0], self.indices[1]]]
                    - q[0, np.r_[self.indices[0], self.indices[1]]]
                )
            )
        )
        if self.metadata["initial_joint_max_error_rad"] > 0.005:
            raise RuntimeError(
                "Initial arm preparation configuration physically blocked"
            )

        self.null_reference = [initial_q[idx].copy() for idx in self.indices]

        self.steps = 0
        self.null_gain = 0.0


def verify_native_hook_materials(meta, e):
    """Reject initialization if PhysX did not parse the authored per-shape materials."""
    from isaacsim.core.experimental.prims import RigidPrim

    material_meta = meta["hook_contact_materials"]
    results = []
    errors = []
    loads = {scene.BASE + "/Mass" + str(i): body for i, body in enumerate(e.loads)}

    for expected in material_meta["bodies"]:
        path = expected["body_path"]
        body = loads.get(path)
        if body is None:
            body = RigidPrim(path)
        body.get_world_poses()
        values = body._physics_rigid_body_view.get_material_properties()
        values = np.asarray(
            values.numpy() if hasattr(values, "numpy") else values, dtype=float
        ).reshape(-1, 3)

        unique, counts = np.unique(values, axis=0, return_counts=True)
        expected_count = sum(g["count"] for g in expected["expected_native_materials"])
        record = {
            "body_path": path,
            "native_shape_count": len(values),
            "expected_shape_count_from_USD": expected_count,
            "native_properties_and_counts": [
                {"properties": a.tolist(), "count": int(n)}
                for a, n in zip(unique, counts)
            ],
            "groups": [],
        }
        if len(values) != expected_count:
            errors.append(path + ": native shape count differs from USD colliders")

        matched = np.zeros(len(values), dtype=bool)
        for group in expected["expected_native_materials"]:
            mask = np.all(
                np.isclose(values, np.asarray(group["properties"]), atol=1e-7, rtol=0),
                axis=1,
            )
            actual = int(mask.sum())
            matched |= mask
            record["groups"].append(
                {
                    "role": group["role"],
                    "expected_count": group["count"],
                    "actual_count": actual,
                    "expected_properties": group["properties"],
                }
            )
            if actual != group["count"]:
                errors.append(
                    path
                    + ": "
                    + group["role"]
                    + " material count "
                    + str(actual)
                    + " != "
                    + str(group["count"])
                )
        if not np.all(matched):
            errors.append(path + ": unexpected native material values")
        results.append(record)

    material_meta["native_material_verification"] = {
        "verified": not errors,
        "at_task_step": int(e.steps),
        "phase": "after World.reset and Expert.init, before task execution",
        "bodies": results,
        "errors": errors,
    }
    if errors:
        raise RuntimeError(
            "Native hook/eye material initialization failed: "
            + json.dumps(material_meta["native_material_verification"])
        )


def contact_callback(e):
    def on_contact(headers, data):
        for h in headers:
            a = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
            b = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            apparatus_contact = a.startswith(scene.BASE + "/") or b.startswith(
                scene.BASE + "/"
            )
            robot_contact = a.startswith("/World/DualArm/") or b.startswith(
                "/World/DualArm/"
            )
            environment_contact = any(
                path.startswith(("/World/Laboratory/", "/World/MigratedLab/", "/World/DualArmLiftBase/"))
                for path in (a, b)
            )
            if not (apparatus_contact or (robot_contact and environment_contact)):
                continue
            impulse = np.zeros(3)
            for k in range(
                h.contact_data_offset, h.contact_data_offset + h.num_contact_data
            ):
                try:
                    impulse += np.asarray(data[k].impulse, dtype=float)
                except (AttributeError, TypeError):
                    pass
            if np.linalg.norm(impulse) > 1e-9:
                e.contacts.append(
                    {
                        "time_s": e.steps * scene.DT,
                        "phase": e.current_phase,
                        "actor0": a,
                        "actor1": b,
                        "impulse_Ns": impulse.tolist(),
                    }
                )

    return on_contact
