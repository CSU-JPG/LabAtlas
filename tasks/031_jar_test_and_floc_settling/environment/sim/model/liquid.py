"""Volume-conserving beaker meshes and measured impact wave packets."""
from math import pi

import numpy as np
from pxr import UsdGeom, UsdShade, Vt

BOTTOM_CLEARANCE = .00005
WALL_CLEARANCE = .00005
MENISCUS = .00070
ANGLES = np.arange(64)*2*pi/64
CIRCLE = np.c_[np.cos(ANGLES), np.sin(ANGLES)]
TALL_BOTTOM = ((0.,.0043),(.045,.0043),(.048,.006),(.0496,.009))


def arrays(points):
    return Vt.Vec3fArray.FromNumpy(np.asarray(points,dtype=np.float32))


def tall_levels():
    """Capacity table integrated along the authored interior section."""
    radii,z = np.asarray(TALL_BOTTOM[1:]).T
    z=np.r_[z,np.linspace(z[-1]+.001,.141,133)]
    r=np.interp(z,np.asarray(TALL_BOTTOM[1:])[:,1],radii)
    steps=pi/3*np.diff(z)*(r[:-1]**2+r[:-1]*r[1:]+r[1:]**2)
    return np.c_[z,np.r_[0.,np.cumsum(steps)]*1e6,r]


def wave_height(xy,radius,packets,now):
    wall=np.clip((radius-np.linalg.norm(xy,axis=1))/.004,0.,1.)
    result=np.zeros(len(xy))
    for emitted,impact,amplitude in packets:
        age=now-emitted
        if not 0. <= age < 2.2:
            continue
        distance=np.linalg.norm(xy-impact,axis=1)
        packet=np.exp(-((distance-.19*age)/.026)**2)
        envelope=(1-np.exp(-age/.045))*np.exp(-age/.66)*(1-(age/2.2)**4)
        oscillation=np.sin(2*pi*(distance-.25*age)/.033)
        result+=amplitude*packet*envelope*oscillation*wall
    return result


class Liquid:
    def __init__(self,stage,path,container,bottom,rim,material):
        self.levels=np.asarray(container.GetAttribute("beaker:levelVolume").Get(),dtype=float)
        self.radius=float(container.GetAttribute("beaker:openingClearRadius").Get())-WALL_CLEARANCE
        self.rim=rim-BOTTOM_CLEARANCE
        # Add separate close radial loops at the wall for the wetting meniscus.
        radii=np.unique(np.r_[np.linspace(0,self.radius,16),
                              self.radius-np.array([.002,.0014,.0007,.00025]),
                              np.asarray(bottom)[:,0].clip(0,self.radius)])
        self.xy=np.vstack(([[0,0]],(radii[1:,None,None]*CIRCLE).reshape(-1,2)))
        self.radial=np.linalg.norm(self.xy,axis=1)
        self.base=np.interp(self.radial,*np.asarray(bottom).T)+BOTTOM_CLEARANCE
        self.meniscus=np.interp(self.radius-self.radial,
                               [0.,.00025,.0007,.0014,.002],
                               [MENISCUS,.00043,.00019,.00004,0.])
        n=len(CIRCLE)
        k=np.arange(n)
        nxt=(k+1)%n
        top=[np.c_[np.zeros(n,dtype=int),1+k,1+nxt]]
        for ring in range(len(radii)-2):
            a,b,d,e=1+ring*n+k,1+ring*n+nxt,1+(ring+1)*n+k,1+(ring+1)*n+nxt
            top.extend((np.c_[a,d,e],np.c_[a,e,b]))
        top=np.vstack(top)
        incident=self.xy[top]
        vector1=incident[:,1]-incident[:,0]
        vector2=incident[:,2]-incident[:,0]
        areas=(vector1[:,0]*vector2[:,1]-vector1[:,1]*vector2[:,0])/2
        self.weights=np.zeros(len(self.xy))
        for vertex in top.T:
            np.add.at(self.weights,vertex,areas/3)
        self.area=self.weights.sum()
        point_count=len(self.xy)
        last=point_count-n+k
        next_last=point_count-n+nxt
        self.faces=np.vstack((top[:,::-1],top+point_count,
            np.c_[last,next_last,next_last+point_count],
            np.c_[last,next_last+point_count,last+point_count]))
        self.mesh=UsdGeom.Mesh.Define(stage,path)
        initial=np.vstack((np.c_[self.xy,self.base],np.c_[self.xy,self.base+.00001]))
        self.mesh.CreatePointsAttr(arrays(initial))
        self.mesh.CreateVisibilityAttr("invisible")
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.mesh.CreateFaceVertexCountsAttr([3]*len(self.faces))
        self.mesh.CreateFaceVertexIndicesAttr(self.faces.ravel().tolist())
        self.mesh.SetNormalsInterpolation("vertex")
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(material)
        self.last=None
        self.level=float(self.levels[0,0])
        self.volume_ml=0.
        self.visible=False

    def shape(self,volume_ml,normal=(0,0,1),disturbance=None):
        offset=np.interp(volume_ml,self.levels[:,1],self.levels[:,0])
        n=np.asarray(normal)
        visible=volume_ml>.0001
        if not visible:
            return None
        target=volume_ml*1e-6
        floor=self.base
        if n[2]>.99999:
            wave=self.meniscus if disturbance is None else self.meniscus+disturbance
            top=offset+wave
            top+=(target-np.dot(self.weights,top-floor))/self.area
            return floor,top
        sign=1 if n[2]>=0 else -1
        vert=max(.001,abs(n[2]))
        columns=self.xy@n[:2]
        rim=np.full_like(floor,self.rim)
        bottom_planes=columns+sign*vert*floor
        top_planes=columns+sign*vert*rim
        lo=min(np.min(bottom_planes),np.min(top_planes))
        hi=max(np.max(bottom_planes),np.max(top_planes))+vert*MENISCUS
        for _ in range(21):
            offset=(lo+hi)/2
            boundary=(offset-columns)/(sign*vert)+sign*self.meniscus
            if sign>0:
                lower,upper=floor,np.clip(boundary,floor,rim)
            else:
                lower,upper=np.clip(boundary,floor,rim),rim
            volume=np.dot(self.weights,upper-lower)
            if volume<target:
                lo=offset
            else:
                hi=offset
        return lower,upper

    def update(self,volume_ml,normal=(0,0,1),disturbance=None):
        pair=self.shape(volume_ml,normal,disturbance)
        if pair is None:
            if self.visible or self.last is None:
                self.mesh.GetVisibilityAttr().Set("invisible")
            self.visible=False
            return
        lower,upper=pair
        self.level=float(upper[0])
        self.volume_ml=float(np.dot(self.weights,upper-lower)*1e6)
        # Keep the mesh closed at the wetting line, with submicron thickness
        # where the shaped volume does not touch a column of the vessel.
        roundoff=np.maximum(0,1e-7-(upper-lower))
        points=np.vstack((np.c_[self.xy,lower],np.c_[self.xy,upper+roundoff]))
        if not self.visible:
            self.mesh.GetVisibilityAttr().Set("inherited")
        self.visible=True
        if self.last is not None and np.max(abs(points-self.last))<2e-6:
            return
        a,b,c=points[self.faces].transpose(1,0,2)
        crosses=np.cross(b-a,c-a)
        normals=np.zeros_like(points)
        for indices in self.faces.T:
            np.add.at(normals,indices,crosses)
        normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-15)
        self.mesh.GetPointsAttr().Set(arrays(points))
        self.mesh.GetNormalsAttr().Set(arrays(normals))
        self.last=points
