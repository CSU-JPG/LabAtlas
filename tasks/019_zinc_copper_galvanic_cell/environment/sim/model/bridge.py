import math

import numpy as np

BRIDGE="/World/SaltBridge"

ROOT=BRIDGE+"/RetainedSolutionAppearance"

SIDES=("Left","Right")

X=np.array([-.025,.025])

HEIGHT=.045

OFFSET=.000025

N=64

def _geometry():
    """Subdivide the real 8/8.5/8 mm outer profile and the 6.7 mm exposed agar disk."""
    angles=np.arange(N)*2*np.pi/N
    radial=np.column_stack((np.cos(angles),np.sin(angles)))
    physical=[]
    surface=[]
    triangles=[]
    def ring(radius,height,outer=0.,lower=0.):
        start=len(physical)
        physical.extend([*xy,height] for xy in radial*radius)
        surface.extend([*xy,height-lower] for xy in radial*(radius+outer))
        return np.arange(start,start+N)
    def connect(lower,upper,reverse=False):
        for i in range(N):
            j=(i+1)%N
            faces=((lower[i],lower[j],upper[j]),(lower[i],upper[j],upper[i]))
            triangles.extend(tuple(reversed(f)) if reverse else f for f in faces)
    previous=ring(.008,0.,outer=OFFSET)
    for level in range(1,46):
        current=ring(.0085 if level==1 else .008,level*.001,outer=OFFSET)
        connect(previous,current)
        previous=current
    # An outward offset separates colour from the existing optical surfaces
    # only. Wetting tests always use the undisturbed physical vertices.
    center=len(physical)
    physical.append([0.,0.,0.])
    surface.append([0.,0.,-OFFSET])
    previous=ring(.0067/4,0.,lower=OFFSET)
    for i in range(N):
        triangles.append((center,previous[(i+1)%N],previous[i]))
    for j in range(2,5):
        current=ring(.0067*j/4,0.,lower=OFFSET)
        connect(previous,current)
        previous=current
    return np.array(physical),np.array(surface),np.array(triangles,dtype=np.int32)

def _mesh_path(side):
    return ROOT+"/"+side

def _cup_geometry(stage):
    from pxr import UsdGeom
    cups={}
    cache=UsdGeom.XformCache()
    for name in ("ZincCup","CopperCup"):
        shape=UsdGeom.Cylinder.Get(stage,"/World/"+name+"/Solution")
        m=np.asarray(cache.GetLocalToWorldTransform(shape.GetPrim()))
        if shape.GetAxisAttr().Get()!="Z" or not np.allclose(m[:3,:3],np.eye(3),atol=1e-6):
            raise ValueError("Wetting observer expects the task's fixed, level, metre-scale liquid cylinders")
        z=float(m[3,2]);h=shape.GetHeightAttr().Get()
        cups[name]={"xy":m[3,:2].tolist(),"bottom":z-h/2,"surface":z+h/2,"radius":shape.GetRadiusAttr().Get()}
    return cups

def _possible(midpoint,cup):
    # Bounding sphere for the 45 mm distal segment including the opening bead.
    reach=math.hypot(HEIGHT/2,.0085)+1e-7
    return (midpoint[2]+reach>cup["bottom"] and midpoint[2]-reach<cup["surface"] and
            np.hypot(midpoint[0]-cup["xy"][0],midpoint[1]-cup["xy"][1])<cup["radius"]+reach)

class BridgeWetting:
    """Call tick immediately after acquiring the bridge rigid pose, before capturing an image."""
    def __init__(self,stage):
        from pxr import UsdGeom
        self.cups=_cup_geometry(stage)
        self.pts,_,self.faces=_geometry()
        self.masks=np.zeros((2,len(self.faces)),dtype=bool)
        self.meshes=[UsdGeom.Mesh.Get(stage,_mesh_path(n)) for n in SIDES]
        self.t=0

    def tick(self,tick,position,rotation):
        from pxr import UsdGeom,Vt
        if tick!=self.t+1: raise ValueError("Bridge wetting clock gap")
        self.t=int(tick)
        origin=np.asarray(position);R=rotation.as_matrix()
        cu=self.cups["CopperCup"]
        for i,(x,mesh) in enumerate(zip(X,self.meshes)):
            center=origin+x*R[:,0]
            if not _possible(center+(HEIGHT/2)*R[:,2],cu): continue
            world=self.pts@R.T+center
            xy=world[:,:2]-cu["xy"]
            wet=((xy[:,0]**2+xy[:,1]**2<cu["radius"]**2)&(world[:,2]>cu["bottom"])&(world[:,2]<cu["surface"]))
            new=np.flatnonzero(wet[self.faces].all(axis=1)&~self.masks[i])
            if not len(new): continue
            self.masks[i,new]=True
            active=self.faces[self.masks[i]]
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(active),3,dtype=np.int32)))
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(active.ravel()))
            mesh.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)
