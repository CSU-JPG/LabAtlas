"""Frozen buffer apparatus, native contacts and conservative liquid transfer."""

import math
from pathlib import Path

import numpy as np

from model.liquid_mass import prepare_initial_mass, sync_inventory
from model.process import BufferProcess
from scoring import Checks
from simbench.workcell.native_session import DT, HZ, launch
from simbench.workcell.prismatic_panda import PrismaticPandaWorkcell

SIM = Path(__file__).resolve().parent
BASE = "/World/Experiment"


def rot(quaternion):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(quaternion, scalar_first=True)


class Workcell(PrismaticPandaWorkcell):
    def __init__(self, app, path, setup):
        import omni.physx
        from isaacsim.core.experimental.prims import RigidPrim
        from pxr import UsdPhysics
        from model.visuals import Visuals

        super().__init__(app, path, setup)
        self.meta = {"objects": setup["objects"]}
        self.origin = np.array(setup["origin_m"])
        self.parameters = setup["experiment"]
        self.validation = setup["validation"]
        self.layout = setup["layout"]
        funnel = self.stage.GetPrimAtPath(self.meta["objects"]["Funnel"]["body"])
        self.funnel_mouth = np.asarray(funnel.GetAttribute("funnel:openingCenter").Get(), dtype=float)
        self.funnel_radius = float(funnel.GetAttribute("funnel:openingClearRadius").Get())
        self.settle(.25)
        bodies = {n: RigidPrim(item["body"]) for n, item in self.meta["objects"].items()
                  if self.stage.GetPrimAtPath(item["body"]).HasAPI(UsdPhysics.RigidBodyAPI)}
        self.mass_model = prepare_initial_mass(self.stage, self.meta, bodies, self.parameters)
        self.settle(2.)
        self.mass_model.bind(bodies, self.mass_model.states)
        self.body_index = {name: i for i, name in enumerate(bodies)}
        self.body_reader = RigidPrim([self.meta["objects"][n]["body"] for n in bodies])
        self.process = BufferProcess(self.parameters)
        self.checks = Checks(self.parameters, self.validation)
        self.contacts = {}
        self.actor_paths = {}
        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.on_contact)
        self.time = 0.
        self.last_ph = None
        self.read_bodies()
        self.visual = Visuals(self)

    def on_contact(self, headers, data):
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools

        for h in headers:
            key = tuple(sorted((h.collider0, h.collider1)))
            if h.type == ContactEventType.CONTACT_LOST:
                self.contacts.pop(key, None)
                continue
            actors = []
            for code in (h.actor0, h.actor1):
                if code not in self.actor_paths:
                    self.actor_paths[code] = str(PhysicsSchemaTools.intToSdfPath(code))
                actors.append(self.actor_paths[code])
            if not any(a.startswith("/World/DualArm/") and "finger" in a for a in actors):
                continue
            if not any(a.startswith(BASE + "/") for a in actors):
                continue
            n_impulse = 0.
            for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                d = data[i]
                n_impulse += abs(sum(float(a) * float(b) for a, b in zip(d.impulse, d.normal)))
            colliders = [str(PhysicsSchemaTools.intToSdfPath(code)) for code in (h.collider0, h.collider1)]
            self.contacts[key] = {"actors": actors, "colliders": colliders, "normal_impulse_Ns": n_impulse}

    def read_bodies(self):
        p, q = self.body_reader.get_world_poses()
        self.body_positions = p.numpy().astype(float)
        self.body_quaternions = q.numpy().astype(float)
        self.body_velocities = self.body_reader.get_velocities()[0].numpy().astype(float)

    def body_pose(self, name):
        i = self.body_index[name]
        return (self.body_positions[i], self.body_quaternions[i])

    def point(self, name, local):
        p, q = self.body_pose(name)
        return p + rot(q).apply(local)

    def axis(self, name):
        return rot(self.body_pose(name)[1]).apply([0, 0, 1])

    def grasped(self, name, side=None):
        body = self.meta['objects'][name]['body']
        fingers = set()
        for ct in self.contacts.values():
            if body not in ct['actors']:
                continue
            for actor in ct['actors']:
                if 'finger' in actor and (side is None or side.capitalize() + 'Arm' in actor):
                    fingers.add(actor)
        return len(fingers) >= 2

    def finger_contact(self, name):
        body = self.meta['objects'][name]['body']
        return any((body in x['actors'] and any(('finger' in a for a in x['actors'])) for x in self.contacts.values()))

    def normal_grip_force(self, name):
        body = self.meta['objects'][name]['body']
        return sum((ct['normal_impulse_Ns'] for ct in self.contacts.values() if body in ct['actors'] and any(('finger' in a for a in ct['actors'])))) / DT

    def speed(self, name):
        return float(np.linalg.norm(self.body_velocities[self.body_index[name]]))

    def observation(self):
        b, bq = self.body_pose('Beaker')
        f, fq = self.body_pose('Flask')
        tip = self.point('Dispenser', [0, 0, 0])
        ep = self.point('Electrode', [0, 0, 0.006])
        sp, spq = self.body_pose('Stopper')
        to_beaker = rot(bq).inv()
        normal = to_beaker.apply([0, 0, 1])
        beaker_cavity = self.mass_model.entries['Beaker']['cavity']
        retained = beaker_cavity.volume_below(normal, float(normal @ np.array([-0.0309, 0, 0.0708])))
        lip = self.point('Beaker', [-0.0309, 0, 0.0708])
        fun = self.point('Funnel', self.funnel_mouth)
        funtip = self.point('Funnel', [0, 0, 0])
        washroot = self.stage.GetPrimAtPath(self.meta['objects']['WashBottle']['body'])
        a = washroot.GetAttribute('washbottle:nozzleLocal')
        local = np.asarray(a.Get() if a else [0, 0.07, 0.1255], float)
        wtip = self.point('WashBottle', local)
        direction = rot(self.body_pose('WashBottle')[1]).apply(np.asarray(washroot.GetAttribute('washbottle:nozzleDirectionLocal').Get(), float))
        nozzle_radius = float(washroot.GetAttribute('washbottle:nozzleInnerRadiusM').Get())
        velocity = direction * self.parameters['wash_rate_ml_s'] * 1e-06 / (math.pi * nozzle_radius ** 2)
        funnel_up = self.axis("Funnel")
        height = float((wtip - fun) @ funnel_up)
        gravity = 9.81 * funnel_up[2]
        vertical_speed = float(velocity @ funnel_up)
        flight = ((vertical_speed + math.sqrt(vertical_speed ** 2 + 2 * gravity * height)) / gravity
                  if height >= 0. and gravity > 0. else 0.)
        impact = wtip + velocity * flight + [0, 0, -0.5 * 9.81 * flight ** 2]
        offset = impact - fun
        radial = float(np.linalg.norm(offset - float(offset @ funnel_up) * funnel_up))
        wash_force = self.normal_grip_force('WashBottle')
        wash_grasped = self.grasped('WashBottle')
        bp, bpq = self.body_pose('Dispenser')
        plunger = self.body_pose('Plunger')[0]
        travel = -float((plunger - bp) @ self.axis('Dispenser'))
        local_stopper = rot(fq).inv().apply(sp - f)
        depth = 0.17 - local_stopper[2]
        sealed = bool(np.linalg.norm(local_stopper[:2]) < 0.001 and abs(depth - self.parameters['stopper_insertion_m']) < self.parameters['stopper_depth_tolerance_m'] and (self.axis('Stopper') @ self.axis('Flask') > 0.995))
        flask_cavity = self.mass_model.entries['Flask']['cavity']
        flask_retained, flask_drain = self.process.flask_ml, 0.
        if not sealed and self.process.flask_ml > 0.:
            normal = rot(fq).inv().apply([0, 0, 1])
            flask_retained, flask_drain = flask_cavity.open_flask_drain(self.process.flask_ml, normal)
        funtip_local = rot(fq).inv().apply(funtip - f)
        inserted = bool(np.linalg.norm(funtip_local[:2]) < 0.004 and 0.09 < funtip_local[2] < 0.145 and (self.axis('Funnel')[2] > 0.99))
        stop = any((any(('/Stirrer/Collision/StopControl' in p for p in ct['colliders'])) and any(('finger' in p for p in ct['actors'])) for ct in self.contacts.values()))
        junction = self.point('Electrode', [0, 0, 0.019])
        local_tip, local_junction = to_beaker.apply([ep - b, junction - b])
        immersed = bool(local_tip[2] > beaker_cavity.table[0, 0] and
                        beaker_cavity.submerged(local_junction, normal, self.process.beaker_ml))
        home = np.asarray(self.layout['dispenser']) + self.origin
        park = np.asarray(self.layout['electrode_park']) + self.origin
        return {
            'dispenser_grasped': self.grasped('Dispenser'),
            'dispenser_lift_m': float(bp[2] - home[2]),
            'dispenser_in_stand': bool(np.linalg.norm(bp - home) < 0.003 and self.axis('Dispenser')[2] >= math.cos(math.radians(self.validation['upright_tolerance_deg']))),
            'dispenser_speed_m_s': self.speed('Dispenser'),
            'plunger_travel_m': travel,
            'plunger_contact': self.finger_contact('Plunger'),
            'tip_over_beaker': bool(np.linalg.norm(tip[:2] - b[:2]) < 0.019 and b[2] + 0.074 < tip[2] < b[2] + 0.14),
            'stop_contact': stop,
            'electrode_immersed': immersed,
            'electrode_grasped': self.grasped('Electrode'),
            'electrode_tip_clear_beaker': bool(ep[2] > b[2] + 0.09),
            'electrode_in_stand': bool(np.linalg.norm(self.body_pose('Electrode')[0] - park) < 0.003 and self.speed('Electrode') < 0.01 and (self.axis('Electrode')[2] >= math.cos(math.radians(self.validation['upright_tolerance_deg'])))),
            'beaker_grasped': self.grasped('Beaker'),
            'beaker_normal_force_N': self.normal_grip_force('Beaker'),
            'beaker_retained_ml': float(retained),
            'beaker_tilt_deg': float(math.degrees(math.acos(np.clip(self.axis('Beaker')[2], -1, 1)))),
            'funnel_inserted': inserted,
            'pour_aligned': bool(np.linalg.norm(lip[:2] - fun[:2]) < 0.024 and 0.008 < lip[2] - fun[2] < 0.08),
            'wash_nozzle_world_m': wtip.tolist(),
            'wash_jet_impact_world_m': impact.tolist(),
            'wash_nozzle_height_m': height,
            'wash_direction_world': direction.tolist(),
            'wash_grasped': wash_grasped,
            'wash_normal_force_N': wash_force,
            'wash_squeezed': self.process.pressure_from_contact(wash_force, wash_grasped),
            'wash_aligned': bool(flight > 0. and radial <= self.funnel_radius),
            'sealed': sealed,
            'flask_capacity_ml': flask_cavity.capacity_ml,
            'flask_retained_ml': flask_retained,
            'flask_drain_ml_s': flask_drain,
            'stopper_depth_m': float(depth),
            'stopper_press_contact': self.finger_contact('Stopper'),
            'flask_axis_z': float(self.axis('Flask')[2]),
            'flask_grasped': self.grasped('Flask'),
            'flask_normal_force_N': self.normal_grip_force('Flask'),
            'dispenser_finger_contact': self.finger_contact('Dispenser'),
            'electrode_finger_contact': self.finger_contact('Electrode'),
        }

    def advance(self, q, dq, step):
        self.drive(q, dq)
        self.time = step / HZ
        self.read_bodies()
        obs = self.observation()
        self.process.advance(DT, obs)
        if self.process.last_flows or step % 10 == 0:
            sync_inventory(self.mass_model, self.process, self.parameters["liquid_density_kg_m3"])
        self.checks.observe(step, obs, self.process.state())

    def refresh_visuals(self):
        from model.display import update_display

        self.visual.update()
        value = round(self.process.ph, 2)
        if value != self.last_ph:
            update_display(self.stage, value)
            self.last_ph = value

    def close(self):
        self.subscription = None
        super().close()


def create_session(seed):
    return launch(SIM, seed, Workcell)
