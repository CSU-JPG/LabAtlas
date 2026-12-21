import numpy as np
import omni.physx
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationManager as SM
from . import robot

DT = 1/240
SAMPLERS = ("starch_sampler", "water_sampler")
SAMPLER_LINEAR_SPEED = 3.0
SAMPLER_ANGULAR_SPEED = 30.0

def array(value):
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=float)


class State:
    def _clear_state_cache(self):
        self._state_cache_step = None
        self._state_cache = None

    def _setup_state_reader(self):
        """One native view; SDK-resolved paths define the row map."""
        groups = {
            "objects": {name: info["root"] for name, info in self.meta["objects"].items()},
            "actuators": {name: info["actuator_root"] for name, info in self.meta["objects"].items()
                          if "actuator_root" in info},
            "hands": {side: self.meta["robot"]["arms"][side]["hand"] for side in ("left", "right")},
            "fingers": {side+"_"+finger: self.meta["robot"]["arms"][side][finger]
                        for side in ("left", "right") for finger in ("left_finger", "right_finger")},
        }
        requested = [path for group in groups.values() for path in group.values()]
        if len(requested) != len(set(requested)):
            raise RuntimeError("State reader requires distinct rigid-body paths")
        self.state_bodies = RigidPrim(requested, resolve_paths=False)
        actual = [str(path) for path in self.state_bodies.paths]
        if len(actual) != len(requested) or set(actual) != set(requested):
            raise RuntimeError("Native state view resolved unexpected paths: " + str(actual))
        self.state_body_indices = {path: index for index, path in enumerate(actual)}
        self._state_group_indices = {
            name: {key: self.state_body_indices[path] for key, path in group.items()}
            for name, group in groups.items()
        }
        self._clear_state_cache()

    def _read_body_arrays(self):
        """Always perform fresh native pose/velocity reads, including for recording."""
        p, q = self.state_bodies.get_world_poses()
        v, w = self.state_bodies.get_velocities()
        return tuple(array(value).copy() for value in (p, q, v, w))

    def _frame_body_arrays(self):
        if self._state_cache is None or self._state_cache_step != self.steps:
            self._state_cache = self._read_body_arrays()
            self._state_cache_step = self.steps
        return self._state_cache

    def _group_states(self, group, frame=None):
        p, q, v, w = self._frame_body_arrays() if frame is None else frame
        # Fresh dictionaries preserve the old getters' ownership; only native data is reused.
        return {name: dict(position_m=p[index].tolist(), quaternion_wxyz=q[index].tolist(),
                           linear_velocity_mps=v[index].tolist(), angular_velocity_radps=w[index].tolist())
                for name, index in self._state_group_indices[group].items()}

    def object_states(self):
        return self._group_states("objects")

    def actuator_states(self):
        return self._group_states("actuators")

    def update_contents_mass(self, name, volume_ml, center_local_m=None):
        info = self.meta["objects"][name]
        radius = float(info.get("inner_radius_m", info.get("liquid_cavity_radius_m", .006)))
        bottom = float(info.get("inner_floor_local_m", info.get("liquid_cavity_bottom_z_m", .05)))
        height = max(0., float(volume_ml)) * 1e-6 / (np.pi * radius**2)
        center = np.asarray(center_local_m if center_local_m is not None else [0, 0, bottom + height/2], dtype=float)
        key = (float(volume_ml), tuple(center.tolist()))
        if self.material_mass_cache.get(name) == key:
            return
        props = info["empty_mass_properties"]
        base = float(props["mass_kg"])
        old = np.asarray(props["center_of_mass_m"])
        inertia = np.asarray(props["inertia_tensor_kg_m2"]).copy()
        added = max(0., float(volume_ml)) * .001
        total = base + added
        com = (base * old + added * center) / total
        for mass, position in [(base, old), (added, center)]:
            delta = position - com
            inertia += mass * (np.dot(delta, delta) * np.eye(3) - np.outer(delta, delta))
        inertia += np.diag([added * (3*radius**2 + height**2)/12]*2 + [added*radius**2/2])
        body = self.body_views[name]
        body.set_masses([[total]])
        body.set_coms(com[None, :], [[1, 0, 0, 0]])
        body.set_inertias(inertia.reshape(1, 9))
        self.material_mass_cache[name] = key

    def _bound_sampler_velocities(self):
        _, _, linear, angular = self._frame_body_arrays()
        for name, articulation in self.sampler_assemblies.items():
            index = self._state_group_indices["objects"][name]
            linear_speed = np.linalg.norm(linear[index])
            angular_speed = np.linalg.norm(angular[index])
            if linear_speed <= SAMPLER_LINEAR_SPEED and angular_speed <= SAMPLER_ANGULAR_SPEED:
                continue
            # Rigid-body limits are not enforced on this floating articulation by PhysX.
            v, omega = (array(part) for part in articulation.get_velocities())
            articulation.set_velocities(
                v * min(1., SAMPLER_LINEAR_SPEED / max(linear_speed, 1e-9)),
                omega * min(1., SAMPLER_ANGULAR_SPEED / max(angular_speed, 1e-9)),
            )
            self.sampler_clip_counts[name] += 1
            if self.sampler_clip_counts[name] == 1:
                print(f"{name} exceeded its articulation velocity limits at tick {self.steps}", flush=True)
            self._clear_state_cache()

    def step(self, n=1):
        for _ in range(int(n)):
            robot.gravity_compensate(self.system, self.meta["robot"])
            SM.step()
            self.steps += 1
            if self.model is not None:
                self._bound_sampler_velocities()
                self.model.update(DT)

    def read_state(self):
        frame = self._frame_body_arrays()
        result = dict(objects=self._group_states("objects", frame),
            actuators=self._group_states("actuators", frame), hands=self._group_states("hands", frame),
            time_s=self.steps*DT, physics_steps=self.steps)
        if self.model is not None:
            result.update(self.model.state())
        return result

    def sync_render_state(self):
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)
        if self.model is not None:
            self.model.sync_visuals()
