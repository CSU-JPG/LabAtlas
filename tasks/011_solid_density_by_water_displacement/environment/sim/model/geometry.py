import numpy as np
from scipy.spatial.transform import Rotation
from .state import array

def under(path,root):return path==root or path.startswith(root+'/')

def pose(body):
 p,q=body.get_world_poses();return array(p).reshape(-1,3)[0],Rotation.from_quat(np.roll(array(q).reshape(-1,4)[0],-1))

def rotation(state):return Rotation.from_quat(np.roll(state["quaternion_wxyz"],-1))

def speed(state):return np.linalg.norm(state["linear_velocity_mps"])


class Geometry:
 def pairs(self):return list(self.r.contact_pairs.values())

 def touches(self,a,b,collider=False):
  k="collider" if collider else "actor"
  return any((under(p[k+"0"],a) and under(p[k+"1"],b)) or (under(p[k+"1"],a) and under(p[k+"0"],b)) for p in self.pairs())

 def robot_contact(self,name):
  root=self.roots[name]
  # CONTACT_FOUND includes positive-gap contact-offset proximity. Physical
  # handling uses the same measured impulse threshold as collisions(); raw
  # pairs remain available for diagnosis, including zero-impulse headers.
  return any(np.linalg.norm(p["impulse_Ns"])>1e-6 and ((under(p["actor0"],root) and p["actor1"].startswith("/World/DualArm/")) or (under(p["actor1"],root) and p["actor0"].startswith("/World/DualArm/"))) for p in self.pairs())

 def home(self,name,s):
  o=s["objects"][name];m=self.r.meta["objects"][name]
  return np.linalg.norm(np.asarray(o["position_m"])-m["home_position_m"])<=self.a["home_position_tolerance_m"] and (rotation(o)*Rotation.from_quat(np.roll(m["home_quaternion_wxyz"],-1)).inv()).magnitude()<=np.deg2rad(self.a["home_angle_tolerance_deg"]) and speed(o)<=self.a["released_speed_max_mps"] and not self.robot_contact(name)

 def withdrawn(self,name,s,clearance=.04):
  p=np.asarray(s["objects"][name]["position_m"])
  return not self.robot_contact(name) and all(np.linalg.norm(np.asarray(h["position_m"])+rotation(h).apply([0,0,.109])-p)>=clearance for h in s["hands"].values())

 def grippers_above_water(self,height):
  return all(float((rot.apply(points)+p)[:,2].min())>height+.003 for _,view,points in self.gripper_geometry for p,rot in [pose(view)])
