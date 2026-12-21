"""Measure the dilution, reaction, and settling in the native silicic-acid workcell."""
from collections import Counter
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simbench.runtime.cameras import RenderChangedPhysics
from simbench.workcell.native_session import NativeSession, launch
from simbench.runtime.trial_video import FPS


class ArmChain:
    def __init__(self, kin):
        self.kin = kin

    def forward(self, q):
        p, r = self.kin.forward(q)
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = r.as_matrix(), p
        return transform


class Checks:
    criteria = ("silicate_measured", "water_measured", "diluted", "sample_measured",
                "sample_transferred", "indicator_red", "endpoint", "gel_set")

    def __init__(self, cfg, process, poses, hz):
        self.cfg, self.process, self.hz = cfg, process, hz
        self.starts = {n: poses[n][0].copy() for n in process.pourers}
        self.volumes = Counter()
        self.drop_counts = Counter()
        self.event_cursor = self.agitated_drops = 0
        self.last_receipt = Counter()
        self.passed, self.observed = {}, {}
        self.red_before_acid = False

    def update(self, tick, poses, seated):
        p, cfg = self.process, self.cfg
        tol = cfg["volume_fraction_tolerance"]
        stock = cfg["metered_ml"]
        tube = p.contents["tube"]
        has_sample = tube["silicate"] > 1e-6 and tube["water"] > 1e-6
        if not has_sample:
            self.red_before_acid = False
            self.agitated_drops = 0
        for row in p.events[self.event_cursor:]:
            if row["event"] != "liquid_contact":
                continue
            src, dst = row["source"], row["destination"]
            self.volumes[src,dst] += row["volume_ml"]
            self.last_receipt[dst] = row["tick"]
            if src in ("indicator","acid") and dst == "tube":
                self.drop_counts[src] += 1
                if (src == "acid" and self.red_before_acid
                        and row["angular_speed_rad_s"] >= p.cfg["min_mixing_rate_rad_s"]):
                    self.agitated_drops += 1
        self.event_cursor = len(p.events)
        def near(value, target):
            return abs(value-target) <= tol*target
        def metered(name, target):
            return (near(p.graduation_reading(name)["volume_ml"], target) and
                    poses[name][1].apply([0,0,1])[2] >= cfg["cylinder_upright"] and
                    tick-self.last_receipt[name] >= self.hz*cfg["cylinder_settle_s"])
        liquid = tube["silicate"] + tube["water"]
        ratio = tube["water"]/tube["silicate"] if tube["silicate"] > 1e-6 else None
        sample_good = near(liquid,stock["mixture"]) and ratio is not None and near(ratio,2.)
        mixture = p.contents["mixture"]
        mixture_ratio = mixture["water"] / mixture["silicate"] if mixture["silicate"] > 1e-6 else None
        source_good = all(near(self.volumes[k+"_cylinder","mixture"], stock[k]) for k in ("silicate","water"))
        red_seen = (has_sample
                    and p.red >= cfg["indicator_min_red"] and tube["acid"] <= 1e-6)
        self.red_before_acid |= red_seen
        chemical_endpoint = (p.equivalence_ml > 0 and p.red <= p.cfg["endpoint_max_red_fraction"]
                             and p.acid_fraction >= p.cfg["endpoint_min_acid_fraction"]
                             and tube["acid"] / p.equivalence_ml <= p.cfg["max_endpoint_dose_fraction"])
        endpoint = chemical_endpoint and self.red_before_acid and self.agitated_drops > 0
        clean = max(p.spill_ml.values()) <= cfg["spill_ml"]
        cups_back = all(np.linalg.norm(poses[n][0]-start) <= cfg["cup_return_m"] and
                        poses[n][1].apply([0,0,1])[2] >= cfg["cup_upright"] for n,start in self.starts.items())
        final = (chemical_endpoint and seated and cups_back and p.still_s >= p.cfg["resting_s"] and
                 p.gel >= p.cfg["min_gel_fraction_at_end"])
        self.observed = {"tick":tick,"time_s":tick/self.hz,"mixture_ml":p.contents["mixture"].copy(),
                         "tube_ml":tube.copy(),"ratio_water_to_silicate":ratio,"red_fraction":p.red,
                         "mixture_uniformity":float(p.mixture_progress),"mixture_ratio_water_to_silicate":mixture_ratio,
                         "cylinder_ml":{n:float(p.ml(n)) for n in p.cylinders},
                         "seated":seated,"cups_returned":bool(cups_back),"rest_s":p.still_s,
                         "gel_fraction":float(p.gel),"spill_ml":p.spill_ml.copy(),
                         "indicator_drops":self.drop_counts["indicator"],"acid_drops":self.drop_counts["acid"],
                         "agitated_acid_drops":self.agitated_drops,"mixed_acid_fraction":float(p.acid_fraction),
                         "red_before_acid":bool(self.red_before_acid),"acid_equivalence_ml":float(p.equivalence_ml),
                         "metered_transfer_ml":{"silicate_to_mixture":float(self.volumes["silicate_cylinder","mixture"]),
                            "water_to_mixture":float(self.volumes["water_cylinder","mixture"]),
                            "mixture_to_sample_cylinder":float(self.volumes["mixture","sample_cylinder"]),
                            "sample_cylinder_to_tube":float(self.volumes["sample_cylinder","tube"])}}
        sample_cylinder = p.contents["sample_cylinder"]
        sample_stock = sample_cylinder["silicate"]
        sample_mix_ok = sample_stock > 1e-6 and near(sample_cylinder["water"] / sample_stock, 2.)
        measurements = {
            reagent + "_measured": metered(reagent + "_cylinder", stock[reagent])
            and near(p.contents[reagent + "_cylinder"][reagent], stock[reagent])
            for reagent in ("silicate", "water")
        }
        gates = {
            **measurements,
            "diluted": source_good and mixture_ratio is not None and near(mixture_ratio, 2.)
            and p.mixture_progress >= cfg["mixing_min_fraction"],
            "sample_measured": sample_mix_ok and metered("sample_cylinder", stock["mixture"])
            and near(self.volumes["mixture", "sample_cylinder"], stock["mixture"]),
            "sample_transferred": sample_good and near(self.volumes["sample_cylinder", "tube"], stock["mixture"]),
            "indicator_red": red_seen and self.drop_counts["indicator"] == p.cfg["indicator_drops"],
            "endpoint": endpoint,
            "gel_set": final and clean,
        }
        if not gates["gel_set"]:
            self.passed.pop("gel_set", None)
        for key, valid in gates.items():
            if valid and key not in self.passed:
                self.passed[key] = {"status": "passed", **self.observed}
                print(f"{key} at {tick / self.hz:.3f}s", flush=True)

    def result(self):
        return {"scoring_policy": "independent_progress", "success": len(self.passed) == len(self.criteria),
                "scoring_checks": {key: {"passed": key in self.passed,
                    "evidence": self.passed.get(key, {"status": "failed", **self.observed})}
                    for key in self.criteria}}


class Workcell:
    def __init__(self, app, path, setup):
        import omni.timeline
        import omni.usd
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import PhysxSchema, UsdPhysics
        from model.look import apply_look_properties
        from model.process import Process
        from model.robot import ROOT, SIDES, OPEN_GAP, Arm, Kinematics, arm_path, fingers, travel
        from model.scene import CONTAINERS, DROPPERS, RACK, TUBE, bulbs, pipette
        from model.visuals import Visuals

        self.sim = SimulationManager
        self.timeline = omni.timeline.get_timeline_interface()
        ctx = omni.usd.get_context()
        if not ctx.open_stage(str(path)):
            raise RuntimeError(f"Cannot open frozen workcell {path}")
        while ctx.get_stage_loading_status()[2]:
            app.update()
        self.stage = ctx.get_stage()
        scenes = [p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if len(scenes) != 1:
            raise RuntimeError(f"Expected one physics scene, found {len(scenes)}")
        cfg, meta = setup["source_config"], setup["apparatus"]
        self.hz, self.dt = setup["physics_hz"], 1/setup["physics_hz"]
        self.record_video = os.environ.get("LABATLAS_RECORD_VIDEO") == "1"
        self.video_stride = self.hz // FPS
        self.cfg, self.meta = cfg, meta
        vessels = {n:CONTAINERS[n] for n in meta["cups"]}
        droppers = {n:DROPPERS[n] for n in meta["bottles"]}
        initial = {n:float(self.stage.GetPrimAtPath(p).GetAttribute("p036:initialMl").Get())
                   for n,p in (vessels|{"tube":TUBE}|droppers).items()}
        paths = vessels|{"tube":TUBE}
        self.bulbs = {n:set(bulbs(n)) for n in droppers}
        self.finger_paths = {side:fingers(side) for side in SIDES}
        self.support_pair = tuple(sorted((TUBE,RACK)))
        for n in droppers:
            left,right = bulbs(n)
            paths |= {n+"_pipe":pipette(n), n+"_bulbL":left, n+"_bulbR":right}
        for side in SIDES:
            for prim in self.stage.GetPrimAtPath(arm_path(side)).GetChildren():
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    paths[side+":"+str(prim.GetName())] = str(prim.GetPath())
        for body in {*paths.values(),RACK}:
            prim = self.stage.GetPrimAtPath(body)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            if any(body.startswith(p+"/") for p in droppers.values()):
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.)

        kin = {side:Kinematics(self.stage,side) for side in SIDES}
        self.bench_z = float(meta["bench_bounds_m"][1][2])
        self.support_contact = False
        self.sim.switch_physics_engine("physx")
        self.timeline.set_auto_update(False)
        self.sim.set_default_physics_scene("/World/Physics")
        self.timeline.play()
        self.timeline.commit_silently()
        device = int(os.environ.get("LABATLAS_GPU", "0"))
        self.sim.setup_simulation(dt=self.dt, device=f"cuda:{device}")
        self.sim.initialize_physics()
        self.timeline.set_auto_update(False)
        self.timeline.commit_silently()
        if [str(s.prim.GetPath()) for s in self.sim.get_physics_scenes()] != ["/World/Physics"]:
            raise RuntimeError("Expected the native workcell PhysX scene")
        origin = self.sim.get_num_physics_steps()
        self.sim.step(steps=1,update_fabric=False)
        self.system = Articulation(ROOT)
        self.arms = {side:Arm(self.system,kin[side],meta["home_q_rad"][side]) for side in SIDES}
        self.arm_ids = [i for arm in self.arms.values() for i in arm.joints]
        self.jaw_ids = [i for arm in self.arms.values() for i in arm.jaws]
        self.force_limits = np.array(cfg["robot"]["arm_effort_nm"]*2)
        mapping = {p:n for n,p in setup["joints"].items()}
        self.names = [mapping[str(p)] for p in self.system.dof_paths[0]]
        self.home = np.empty(len(self.names),dtype=np.float32)
        for arm in self.arms.values():
            self.home[arm.joints], self.home[arm.jaws] = arm.target, travel(OPEN_GAP)
        self.system.set_dof_positions(self.home)
        self.system.set_dof_velocities(0.)
        self.rigids = RigidPrim(list(paths.values()))
        name_by_path = {p:n for n,p in paths.items()}
        self.rigid_names = [name_by_path[str(p)] for p in self.rigids.paths]

        sensors = sorted([p for k,p in paths.items() if ":" in k and not p.endswith("/base_link")]+[TUBE])
        filters = sorted(set(paths.values()) | {RACK,"/World/Laboratory/"+cfg["bench"]["top"],
            "/World/Laboratory/"+cfg["bench"]["floor"],*[p+"/Bottle/BottleGlass" for p in droppers.values()]})
        self.contact_view = self.sim.get_physics_simulation_view().create_rigid_contact_view(
            sensors, filter_patterns=[filters for _ in sensors])
        self.sensors = list(map(str,self.contact_view.sensor_paths))
        reported = self.contact_view.filter_paths
        if len(reported)==len(sensors) and all(len(row)==len(filters) for row in reported):
            self.filters = [list(map(str,row)) for row in reported]
        elif len(reported)==len(sensors)*len(filters):
            flat = list(map(str,reported))
            self.filters = [flat[i:i+len(filters)] for i in range(0,len(flat),len(filters))]
        elif len(reported)==len(filters) and set(map(str,reported))==set(filters):
            self.filters = [list(map(str,reported)) for _ in sensors]
        else:
            raise RuntimeError("Unexpected contact filter layout")
        if set(self.sensors)!=set(sensors) or any(set(row)!=set(filters) for row in self.filters):
            raise RuntimeError("Unexpected native contact paths")
        for step in range(300):
            self.command(self.home)
            self.sim.step(steps=1, update_fabric=self.record_video and step == 299)
            self.read_contacts()
            self.support_contact |= self.contacts.get(self.support_pair,0.)>.025
        if self.sim.get_num_physics_steps()-origin != 301:
            raise RuntimeError("The native settling sequence advanced a wrong number of ticks")
        apply_look_properties(self.stage,path.with_name("approved_look.usdc"))
        self.read_vessels()
        self.model = Process(cfg,meta,initial)
        self.model.advance(0,self.poses,self.on_rack(),self.bench_z)
        self.checks = Checks(setup["score_limits"],self.model,self.poses,self.hz)
        self.kinematic_chains = {side:ArmChain(k) for side,k in kin.items()}
        self.visuals = Visuals(self.stage,self.model,self.poses)
        self.refresh_visuals()

    def command(self, q):
        forces = self.system.get_dof_gravity_compensation_forces().numpy()[0,-16:]
        ff = np.clip(forces[self.arm_ids],-self.force_limits,self.force_limits)
        self.system.set_dof_efforts(ff,dof_indices=self.arm_ids)
        self.system.set_dof_position_targets(q[self.arm_ids],dof_indices=self.arm_ids)
        self.system.set_dof_position_targets(q[self.jaw_ids],dof_indices=self.jaw_ids)

    def read_contacts(self):
        force = np.linalg.norm(self.contact_view.get_contact_force_matrix(self.dt).numpy(),axis=-1)
        self.contacts = {}
        for i,j in np.argwhere(force>.004):
            key = tuple(sorted((self.sensors[i],self.filters[i][j])))
            self.contacts[key] = max(self.contacts.get(key,0.),float(force[i,j]))

    def read_vessels(self):
        positions,quats = self.rigids.get_world_poses()
        rotations = Rotation.from_quat(np.roll(quats.numpy().astype(float),-1,axis=1))
        self.poses = dict(zip(self.rigid_names,zip(positions.numpy().astype(float),rotations)))

    def on_rack(self):
        p,r = self.poses["tube"]
        seated = (np.linalg.norm(p[:2]-self.meta["rack_slot_xy_m"])<.0045 and
                  abs(p[2]-self.bench_z)<.012 and r.apply([0,0,1])[2]>.996)
        if not seated:
            self.support_contact = False
        elif self.contacts.get(self.support_pair,0.)>.025:
            self.support_contact = True
        return bool(seated and self.support_contact)

    def advance(self, q, dq, tick):
        self.command(q)
        self.sim.step(steps=1, update_fabric=self.record_video and tick % self.video_stride == 0)
        self.read_contacts()
        self.read_vessels()
        pressed = [n for n, bulbs in self.bulbs.items() if any(
            min(sum(self.contacts.get(tuple(sorted((f,b))),0.) for b in bulbs) for f in fingers)>.04
            for fingers in self.finger_paths.values())]
        seated = self.on_rack()
        self.model.advance(tick,self.poses,seated,self.bench_z,pressed)
        self.checks.update(tick,self.poses,seated)

    def read(self):
        return tuple(fn().numpy()[0] for fn in (self.system.get_dof_positions,
                     self.system.get_dof_velocities,self.system.get_dof_efforts))

    def read_hands(self):
        from model.robot import REST_GAP,TCP

        q = self.system.get_dof_positions().numpy()[0]
        poses, gaps = {}, {}
        for side, arm in self.arms.items():
            p, r = self.poses[side+":link6"]
            poses[side] = {"position_m":(p+r.apply(TCP)).tolist(),
                           "quaternion_wxyz":np.roll(r.as_quat(),1).tolist()}
            gaps[side] = float(np.sum(q[arm.jaws])+REST_GAP)
        return poses, gaps

    def refresh_visuals(self):
        self.visuals.update(self.model,self.poses)

    def close(self):
        self.timeline.stop()
        self.timeline.commit()


class FabricSession(NativeSession):
    # This GPU workcell renders the Fabric transforms published by the physics step.
    sync_camera_usd = False

    def refresh_visuals(self):
        self.workcell.refresh_visuals()

    def _render(self, orchestrator, subframes):
        physics = self.workcell.sim
        timeline = self.workcell.timeline
        tick = physics.get_num_physics_steps()
        time = timeline.get_current_time()
        if not timeline.is_playing():
            raise RenderChangedPhysics("The manual physics timeline must stay playing")
        # Manual stepping keeps the physics clock stopped during zero-delta capture.
        orchestrator.step(delta_time=0.0, rt_subframes=subframes, pause_timeline=False)
        if (physics.get_num_physics_steps() != tick or not timeline.is_playing()
                or timeline.get_current_time() != time):
            raise RenderChangedPhysics("Camera capture advanced the manual physics timeline")


def create_session(seed):
    from model.look import apply_look_properties

    sim = Path(__file__).resolve().parent

    def prepare_warmup(stage):
        apply_look_properties(stage, sim / "scene/approved_look.usdc")

    return launch(sim, seed, Workcell, warm_before_physics=True,
                  session_type=FabricSession, create_new_stage=False, prepare_warmup=prepare_warmup)

