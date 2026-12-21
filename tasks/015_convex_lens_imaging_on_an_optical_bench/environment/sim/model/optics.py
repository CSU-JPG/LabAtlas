"""Thin-lens pupil projection and the EP-3560's physical button state."""
import math

from pxr import Gf, Sdf, UsdGeom, UsdShade

AXIS_Z = 0.143
APPARATUS = "/World/OpticsAsset/OpticalBench"

EMITTERS=((0.,.008,(1.,.023,.015)),(.008,0.,(1.,.55,.035)),(0.,-.008,(.025,1.,.14)),
          (-.008,0.,(.015,.21,1.)),(0.,0.,(.91,.96,1.)))
PUPIL_DIAMETER=.048
EMITTER_RADIUS=.00072
# The manufacturer specifies long press without publishing its timing.
POWER_OFF_HOLD_S = 2.0
POWER_OFF_INDICATOR_S = 0.5
POWER_INDICATOR_COLORS = {
    "off": (0.0, 0.0, 0.0),
    "on": (0.12, 0.95, 0.30),
    "shutdown": (1.0, 0.04, 0.025),
}


def image_geometry(u,v,f):
    v_focus=f*u/(u-f) if u>f else math.inf
    # The signed vergence determines pupil spread even when no real image forms.
    pupil_scale = 1. - v * (u - f) / (f * u)
    return float(v_focus),float(PUPIL_DIAMETER*abs(pupil_scale)),float(-v/u)


class Circuit:
    def __init__(self, threshold, dt):
        self.threshold = threshold
        self.dt = dt
        self.pressed = {"Power": False, "Group": False}
        self.power = False
        self.group = 0
        self.power_hold_s = None
        self.shutdown_indicator_s = 0.0

    @property
    def illuminated(self):
        return self.power and self.group!=0

    @property
    def power_indicator(self):
        if self.shutdown_indicator_s > 0.0:
            return "shutdown"
        return "on" if self.power else "off"

    def step(self,deflections):
        for key in self.pressed:
            old=self.pressed[key]
            down=deflections[key]>(self.threshold*.50 if old else self.threshold)
            if key == "Power":
                if not down:
                    self.power_hold_s = None
                    self.shutdown_indicator_s = max(0.0, self.shutdown_indicator_s - self.dt)
                elif not old:
                    self.power_hold_s = self.dt if self.power else None
                    self.shutdown_indicator_s = 0.0
                    self.power = True
                elif self.power_hold_s is not None:
                    self.power_hold_s += self.dt
                    # The manual specifies a long press without giving its duration.
                    if self.power_hold_s + 1e-9 >= POWER_OFF_HOLD_S:
                        self.power = False
                        self.group = 0
                        self.power_hold_s = None
                        self.shutdown_indicator_s = POWER_OFF_INDICATOR_S
            elif down and not old and self.power:
                self.group = (self.group + 1) % 3
            self.pressed[key] = down


def preview(stage,path,color,opacity=None):
    material=UsdShade.Material.Define(stage,path)
    shader=UsdShade.Shader.Define(stage,path+"/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(.72)
    emission=shader.CreateInput("emissiveColor",Sdf.ValueTypeNames.Color3f)
    if opacity is not None:
        shader.CreateInput("opacity",Sdf.ValueTypeNames.Float).Set(opacity)
    shader.CreateOutput("surface",Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
    return material,emission


class Projection:
    """Reconstruct the optical image on the physical screen from measured coordinates."""

    def __init__(self,stage):
        self.lamps=[]
        self.dots=[]
        self.visible=None
        self.indicator_state = None
        status = stage.GetPrimAtPath(APPARATUS+"/Source/StatusLens0/StatusLens0")
        material, self.status_emission = preview(
            stage, APPARATUS+"/ImageMaterials/PowerIndicator", (.12, .12, .12)
        )
        UsdShade.MaterialBindingAPI.Apply(status).Bind(material)
        self.status_emission.Set(Gf.Vec3f(0.0))
        parent=APPARATUS+"/Screen"
        for i,(_,_,color) in enumerate(EMITTERS):
            prim=stage.GetPrimAtPath(APPARATUS+f"/Source/Emitter_{i}/Emitter_{i}")
            mat,em=preview(stage,APPARATUS+f"/ImageMaterials/Emitter_{i}",color)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
            em.Set(Gf.Vec3f(0.))
            self.lamps.append(em)
            dot=UsdGeom.Xform.Define(stage,parent+f"/ProjectedPoint_{i}")
            ops=(dot.AddTranslateOp(),dot.AddScaleOp())
            dot.MakeInvisible()
            layers=[]
            for s,opacity in enumerate((.30,.43,.62)):
                ring=UsdGeom.Mesh.Define(stage,str(dot.GetPath())+f"/Irradiance_{s}")
                n=40
                scale=(1.,.72,.41)[s]
                ring.CreatePointsAttr([Gf.Vec3f(-.00180-s*.000015,
                       scale*math.sin(j*2*math.pi/n),scale*math.cos(j*2*math.pi/n)) for j in range(n)])
                ring.CreateFaceVertexCountsAttr([n])
                ring.CreateFaceVertexIndicesAttr(list(range(n)))
                ring.CreateSubdivisionSchemeAttr("none")
                ring.CreateDoubleSidedAttr(True)
                m,e=preview(stage,APPARATUS+f"/ImageMaterials/Spot_{i}_{s}",color,opacity)
                UsdShade.MaterialBindingAPI.Apply(ring.GetPrim()).Bind(m)
                layers.append(e)
            self.dots.append((dot,ops,layers))

    def step(self,illumination,focus,magnification,blur, *, power_indicator="off"):
        if power_indicator != self.indicator_state:
            self.indicator_state = power_indicator
            self.status_emission.Set(Gf.Vec3f(*POWER_INDICATOR_COLORS[power_indicator]))
        if illumination!=self.visible:
            self.visible=illumination
            for i,(_,_,color) in enumerate(EMITTERS):
                active=illumination==1 or illumination==2 and i!=1
                self.lamps[i].Set(Gf.Vec3f(*(1.8*x if active else 0. for x in color)))
                (self.dots[i][0].MakeVisible if active else self.dots[i][0].MakeInvisible)()
        if not illumination:
            return
        intrinsic=abs(magnification)*EMITTER_RADIUS
        radius=math.hypot(intrinsic,.50*blur)
        relative_flux=(intrinsic/max(radius,.0001))**2
        for i,(y,z,color) in enumerate(EMITTERS):
            dot,ops,emissions=self.dots[i]
            ry,rz=y*magnification,z*magnification
            # The unframed screen is 50 mm wide. The bezel clips the illuminated region.
            raster_radius=min(radius,max(.0,.0243-math.hypot(ry,rz)))
            if raster_radius<.00015 or math.isnan(focus):
                dot.MakeInvisible()
            elif illumination==1 or i!=1:
                dot.MakeVisible()
                ops[0].Set(Gf.Vec3d(0,ry,AXIS_Z+rz))
                ops[1].Set(Gf.Vec3f(1.,raster_radius,raster_radius))
                for index,em in enumerate(emissions):
                    em.Set(Gf.Vec3f(*(x*relative_flux*(.4+.4*index) for x in color)))

