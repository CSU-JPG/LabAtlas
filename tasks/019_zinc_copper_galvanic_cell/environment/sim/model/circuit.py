import math

import numpy as np
from scipy.spatial.transform import Rotation
from .cell_circuit import CellParameters, Lead, solve_cell
from .gel_contact import gel_wetting
from .robot import ARM, WRIST
BRIDGE='/World/SaltBridge'

LEADS = {"black": ("/World/BlackLead", "/World/ZincClip", "/World/ComClip"),
         "red": ("/World/RedLead", "/World/CopperClip", "/World/G1Clip")}

CLIPS = tuple(c for _, a, b in LEADS.values() for c in (a, b))

SHEETS = tuple("/World/"+m+"Electrode" for m in ("Zinc", "Copper"))

PADS = (ARM+"/"+WRIST+"/link7", ARM+"/"+WRIST+"/link8")

MAX_ANCHOR_GAP = .001

def _pose_at(points, rotations, indices, local_points):
    return points[indices] + np.einsum("nij,nj->ni",rotations[indices],local_points)

def electrode_cups(ends, cups, bottom, surface, radius):
    """Detect positive-length sheet centreline inside each finite cylindrical volume."""
    result=[]
    for base,tip in ends:
        x0,y0,z0=base
        dx,dy,dz=(tip[0]-x0,tip[1]-y0,tip[2]-z0)
        if abs(dz)<1e-12:
            if not bottom<z0<surface:
                result.append(None)
                continue
            lo,hi=0.,1.
        else:
            t0,t1=(bottom-z0)/dz,(surface-z0)/dz
            lo,hi=max(0.,min(t0,t1)),min(1.,max(t0,t1))
            if hi<=lo:
                result.append(None)
                continue
        # First clip against the two horizontal planes, then find the
        # closest point of that remaining centreline to each cylinder axis.
        radial_length=dx*dx+dy*dy
        places=[]
        for name,(cx,cy) in cups.items():
            x,y=x0-cx,y0-cy
            u=lo if radial_length<1e-24 else max(lo,min(hi,-(x*dx+y*dy)/radial_length))
            if (x+u*dx)**2+(y+u*dy)**2 < radius*radius:
                places.append(name)
        result.append(places[0] if len(places)==1 else None)
    return result

def nominal_volumes(config):
    bench=float(config["robot"]["base_m"][2])
    cups={n+"Cup":np.asarray(config["beakers"][n.lower()+"_xy"]) for n in ("Zinc","Copper")}
    return cups, bench+.0042, bench+config["beakers"]["solution_surface_above_bench_m"]

def volume_alignment(cups, bottom, surface, config):
    expected, bottom_ref, surface_ref=nominal_volumes(config)
    return max(abs(bottom-bottom_ref),abs(surface-surface_ref),
               *(np.linalg.norm(cups[n]-xy) for n,xy in expected.items()))

class ReactionLedger:
    """Ideal two-electron chemistry of the single, correctly wired G1 discharge path."""
    def __init__(self, geometry, config):
        self.volumes={n:math.pi*r*r*(top-floor)*1000 for n,(floor,top,r) in geometry.items()}
        self.initial_copper=config.get("chemistry",{}).get("initial_copper_mol_L")
        if self.initial_copper is not None and (not math.isfinite(self.initial_copper) or self.initial_copper<=0):
            raise ValueError("Initial Cu(II) concentration must be positive and finite")
        self.charge=0.
        self.excluded=0
        self.reacting=0

    def state(self):
        amount=self.charge/(2*96485.33212331002)
        decrease=amount/self.volumes["CopperCup"]
        fraction=None if self.initial_copper is None else 1.-decrease/self.initial_copper
        if fraction is not None and fraction<0:
            raise ValueError("Cu(II) inventory exhausted: fixed-activity Daniell approximation exceeded")
        return dict(charge_C=self.charge,reaction_extent_mol=amount,copper_deposited_kg=amount*.063546,
                    zinc_consumed_kg=amount*.06538,copper_ion_decrease_mol_L=decrease,
                    zinc_ion_increase_mol_L=amount/self.volumes["ZincCup"],
                    delta_absorbance_over_epsilon_path_mol_L=-decrease,
                    copper_absorbance_fraction_remaining=fraction,
                    current_copper_mol_L=None if fraction is None else self.initial_copper-decrease,
                    excluded_nonstandard_current_ticks=self.excluded,reacting_ticks=self.reacting)

    def advance(self,circuit,hz):
        source=circuit["cell_current_A"]
        coil=circuit["coil_current_A"]
        if abs(source)<1e-15:
            mode="inactive"
        elif (circuit["ionic_path_closed"] and circuit["p115_wiring"] and circuit["meter_branch"]=="G1"
                and source>0 and math.isclose(source,coil,rel_tol=1e-9,abs_tol=1e-14)):
            self.charge+=source/hz
            self.reacting+=1
            mode="standard_discharge"
        else:
            self.excluded+=1
            mode="unmodelled_current_path"
        return dict(mode=mode,cell_current_A=source,**self.state())

class LiveCircuit:
    @staticmethod
    def prepare(stage):
        """Enable contact events before initializing the one simulation."""
        from pxr import PhysxSchema
        for path in (*SHEETS, BRIDGE, "/World/Meter/Body", *PADS,
                     *(clip+"/"+part for clip in CLIPS for part in ("Base","Lever"))):
            prim=stage.GetPrimAtPath(path)
            if not prim:
                raise ValueError("Whole-cell workcell is missing "+path)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            if path != "/World/Meter/Body":
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.)

    def __init__(self, stage, config):
        from isaacsim.core.experimental.prims import RigidPrim
        from omni.physx import get_physx_simulation_interface
        from pxr import UsdGeom, UsdPhysics, PhysicsSchemaTools
        from .meter import Meter
        self.hz=config["physics_hz"]
        self.meter=Meter(stage,"/World/Meter")
        self.parameters=CellParameters(**config.get("cell_parameters",{}))
        self.cups={}
        geometry={}
        cache=UsdGeom.XformCache()
        for name in ("ZincCup","CopperCup"):
            liquid=UsdGeom.Cylinder.Get(stage,"/World/"+name+"/Solution")
            world=cache.GetLocalToWorldTransform(liquid.GetPrim())
            centre=np.array(world.ExtractTranslation())
            self.cups[name]=centre[:2]
            geometry[name]=(float(centre[2]-liquid.GetHeightAttr().Get()/2),
                            float(centre[2]+liquid.GetHeightAttr().Get()/2),float(liquid.GetRadiusAttr().Get()))
        self.ledger=ReactionLedger(geometry,config)
        self.bottom,self.surface,self.radius=geometry["ZincCup"]
        placement_error=volume_alignment(self.cups,self.bottom,self.surface,config)
        if placement_error > .001:
            raise ValueError(f"Authored solution is displaced from its physical reaction cup by {placement_error:.6g} m")
        if not np.allclose(geometry["CopperCup"], geometry["ZincCup"]):
            raise ValueError("Both fixed reaction cups must use the P115 matched solution geometry")

        paths=set(SHEETS)|{BRIDGE}
        joint_specs=[]
        self.spans={}
        for colour,(root,first,second) in LEADS.items():
            jp=stage.GetPrimAtPath(root+"/Joints")
            if not jp: raise ValueError("Missing wire joint assembly "+root)
            joints={p.GetName():UsdPhysics.Joint(p) for p in jp.GetChildren() if p.IsA(UsdPhysics.Joint)}
            names=["FirstCrimp","SecondCrimp"]+sorted(n for n in joints if n.startswith("Bend"))
            if len(names)<3: raise ValueError("Missing flexible segments in "+root)
            start=len(joint_specs)
            for name in names:
                joint=joints[name]
                if not joint.GetJointEnabledAttr().Get(): raise ValueError("Disabled lead joint "+str(joint.GetPath()))
                a,b=[str(rel.GetTargets()[0]) for rel in (joint.GetBody0Rel(),joint.GetBody1Rel())]
                paths.update([a,b])
                joint_specs.append((a,b,list(joint.GetLocalPos0Attr().Get()),list(joint.GetLocalPos1Attr().Get())))
            self.spans[colour]=slice(start,len(joint_specs))
        self.view=RigidPrim(sorted(paths))
        self.body_index={p:i for i,p in enumerate(self.view.paths)}
        self.a=np.array([self.body_index[s[0]] for s in joint_specs])
        self.b=np.array([self.body_index[s[1]] for s in joint_specs])
        self.pa=np.array([s[2] for s in joint_specs])
        self.pb=np.array([s[3] for s in joint_specs])
        self.contact_pairs=set()
        self.decoded={}
        self.decode_path=PhysicsSchemaTools.intToSdfPath
        self.actors=set(SHEETS)|{BRIDGE,"/World/Meter/Body"}|set(PADS)|{
            clip+"/"+part for clip in CLIPS for part in ("Base","Lever")}
        self.sub=get_physx_simulation_interface().subscribe_contact_report_events(self._contact)
        self.tick=0
        self.last_command=None

    def _decode(self, value):
        key=int(value)
        if key not in self.decoded: self.decoded[key]=str(self.decode_path(value))
        return self.decoded[key]

    def _contact(self, headers, data):
        for h in headers:
            if not h.num_contact_data: continue
            a,b=self._decode(h.actor0),self._decode(h.actor1)
            if a not in self.actors and b not in self.actors: continue
            paths=tuple(sorted((self._decode(h.collider0),self._decode(h.collider1))))
            for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                p=data[i]
                impulse=float(np.linalg.norm(p.impulse))
                sep=float(p.separation)
                if impulse<=1e-8 or sep>.00010: continue
                self.contact_pairs.add(paths)
                break

    def before_step(self):
        self.contact_pairs.clear()

    def after_step(self, tick):
        if int(tick)!=self.tick+1:
            raise RuntimeError(f"Whole-cell clock discontinuity from {self.tick} to {tick}")
        self.tick=int(tick)
        pos,quat=self.view.get_world_poses()
        xyz=pos.numpy().astype(float)
        xyzw=np.roll(quat.numpy(),-1,axis=1)
        mats=Rotation.from_quat(xyzw).as_matrix()
        anchors_a=_pose_at(xyz,mats,self.a,self.pa)
        gaps=np.linalg.norm(anchors_a-_pose_at(xyz,mats,self.b,self.pb),axis=1)
        leads={}
        for colour,(_,first,second) in LEADS.items():
            local=gaps[self.spans[colour]]
            leads[colour]=Lead(first,second,local[0]<MAX_ANCHOR_GAP,local[1]<MAX_ANCHOR_GAP,
                               np.max(local[2:])<MAX_ANCHOR_GAP)
        def ends(path):
            i=self.body_index[path]
            return [xyz[i].tolist(),(xyz[i]+.1*mats[i,:,2]).tolist()]
        sheets=[ends(n) for n in SHEETS]
        wet=electrode_cups(sheets,self.cups,self.bottom,self.surface,self.radius)
        ib=self.body_index[BRIDGE]
        bridge, _ = gel_wetting(xyz[ib],Rotation.from_quat(xyzw[ib]),self.cups,
                                       self.bottom,self.surface,self.radius)
        tips=[(xyz[ib]+x*mats[ib,:,0]).tolist() for x in (-.025,.025)]
        circuit=solve_cell(self.contact_pairs,leads,electrode_cups=wet,bridge_cups=bridge,parameters=self.parameters)
        chemistry=self.ledger.advance(circuit,self.hz)
        needle=self.meter.read()
        cmd=circuit["commanded_divisions"]
        if self.last_command != cmd:
            self.meter.command_divisions(cmd)
            self.last_command=cmd
        return dict(time_s=self.tick/self.hz,circuit=circuit,needle=needle,
                    chemistry=chemistry,contacts=self.contact_pairs,
                    electrode_cups=wet,bridge_cups=bridge,bridge_tips_m=tips,
                    electrode_ends=sheets,bridge_position=xyz[ib],
                    bridge_rotation=Rotation.from_quat(xyzw[ib]))
