"""Update the simulated LabQ display from the pump's measured state."""
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade

from .motion import NORMAL
from .scene import PUMP
from .usd_tools import material


DIGITS={
    "0":"abcdef","1":"bc","2":"abdeg","3":"abcdg","4":"bcfg",
    "5":"acdfg","6":"acdefg","7":"abc","8":"abcdefg","9":"abcdfg",
    ".":"p"," ":"",
}
SEGMENTS={
    "a":(0,2.4,2.0,.27),"b":(1.10,1.25,.27,1.9),"c":(1.10,-1.25,.27,1.9),
    "d":(0,-2.4,2.0,.27),"e":(-1.10,-1.25,.27,1.9),
    "f":(-1.10,1.25,.27,1.9),"g":(0,0,2.0,.27),"p":(-.8,-2.4,.36,.36),
}


class Display:
    def __init__(self,stage,ml_per_rev):
        self.ml_per_rev=ml_per_rev
        self.stage=stage
        for name in ("Initial_rpm","LCD_timer","Initial_flow"):
            UsdGeom.Imageable(stage.GetPrimAtPath(PUMP+"/"+name)).MakeInvisible()
        self.speed=UsdGeom.Mesh.Define(stage,PUMP+"/ReadoutRPM")
        self.flow=UsdGeom.Mesh.Define(stage,PUMP+"/DisplayFlow")
        self.time=UsdGeom.Mesh.Define(stage,PUMP+"/ReadoutTime")
        self.dot=UsdGeom.Mesh.Define(stage,PUMP+"/OperatingIndicator")
        ink=material(stage,PUMP+"/LCDInk",(.93,.93,.87),.47)
        green=material(stage,PUMP+"/LCDGreen",(.084,.31,.012),.46)
        for mesh,mat in [(self.speed,ink),(self.flow,green),(self.time,ink),(self.dot,green)]:
            mesh.CreateSubdivisionSchemeAttr("none")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        self.previous=None

    @staticmethod
    def draw(mesh,coords):
        up=np.cross(NORMAL,(1,0,0))
        center=np.array([0.,-.041,.105])+NORMAL*.00618
        vertices=[]
        for x,h,w,d in coords:
            for a,b in ((-1,-1),(1,-1),(1,1),(-1,1)):
                p=center+[x+a*w*.5,0,0]+up*(h+b*d*.5)
                vertices.append(Gf.Vec3f(*p))
        mesh.CreatePointsAttr().Set(vertices)
        mesh.CreateFaceVertexCountsAttr().Set([4]*len(coords))
        mesh.CreateFaceVertexIndicesAttr().Set(range(len(vertices)))

    def update(self,rpm,time_left,running):
        speed=f"{rpm:5.1f}"
        flow=f"{rpm*self.ml_per_rev:5.1f}"
        time=f"{time_left:4.1f}"
        key=(speed,time,running)
        if self.previous==key:
            return
        self.previous=key
        for label,mesh,x,h,k in ((speed,self.speed,-.0251,.0048,.78),
                                  (flow,self.flow,-.0251,.0128,.86),
                                  (time,self.time,-.0233,-.0099,.39)):
            coords=[]
            for i,d in enumerate(label):
                for name in DIGITS[d]:
                    a,b,w,l=SEGMENTS[name]
                    coords.append((x+(i*3.14+a)*.001*k,h+b*.001*k,w*.001*k,l*.001*k))
            self.draw(mesh,coords)
        if running:
            face = np.array([0., -.041, .105])+NORMAL*.00630
            up = np.cross(NORMAL, (1, 0, 0))
            x, z = -.0398, -.007
            arrow = ((x-.00066,z-.0010), (x+.00112,z), (x-.00066,z+.0010))
            self.dot.CreatePointsAttr().Set([Gf.Vec3f(*(face+[a,0,0]+b*up)) for a,b in arrow])
            self.dot.CreateFaceVertexCountsAttr().Set([3])
            self.dot.CreateFaceVertexIndicesAttr().Set([0,1,2])
            self.dot.MakeVisible()
        else:
            self.dot.MakeInvisible()
