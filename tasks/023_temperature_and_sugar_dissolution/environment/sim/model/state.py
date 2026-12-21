import numpy as np

def array(x):return np.asarray(x.numpy() if hasattr(x,"numpy") else x,dtype=float)

def body_state(view):
    p,q=view.get_world_poses();v,w=view.get_velocities()
    return {"position_m":array(p).reshape(-1,3)[0].tolist(),"quaternion_wxyz":array(q).reshape(-1,4)[0].tolist(),"linear_velocity_mps":array(v).reshape(-1,3)[0].tolist(),"angular_velocity_radps":array(w).reshape(-1,3)[0].tolist()}
