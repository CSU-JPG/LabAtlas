"""Update the front LCD surface from the live sensor result."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, UsdGeom, UsdShade, Vt

from .dimensions import panel_point

CARRIAGE = "/World/Viscometer/Model/Carriage"
LCD = CARRIAGE + "/LiveLCD"
COLS = 124
ROWS = 29

@lru_cache(maxsize=4)
def font(size):
    path=Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf")
    return ImageFont.truetype(str(path),size) if path.exists() else ImageFont.load_default(size=size)


def set_lcd(mesh, top, bottom):
    image=Image.new("1",(COLS,ROWS))
    draw=ImageDraw.Draw(image)
    for text,y,size in ((top,0,15),(bottom,15,11)):
        ft=font(size)
        box=draw.textbbox((0,0),text,font=ft)
        draw.text(((COLS-(box[2]-box[0]))*.5,y-box[1]),text,fill=1,font=ft)
    lit=np.flatnonzero(np.asarray(image).reshape(-1))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([4]*len(lit)))
    face=np.column_stack([4*lit+k for k in range(4)]).astype(np.int32)
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(face.ravel())))


def build_lcd(stage):
    old=UsdGeom.Imageable(stage.GetPrimAtPath(CARRIAGE+"/LCD"))
    old.MakeInvisible()
    mesh=UsdGeom.Mesh.Define(stage,LCD)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    vertices=[]
    du,dv=.068/COLS,.015/ROWS
    for row in range(ROWS):
        for col in range(COLS):
            u=-.034+du*(col+.5)
            v=.024+.0075-dv*(row+.5)
            for x,y in ((-.49,-.49),(.49,-.49),(.49,.49),(-.49,.49)):
                vertices.append(panel_point(u+x*du,v+y*dv,.00465))
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in vertices]))
    mesh.CreateFaceVertexCountsAttr()
    mesh.CreateFaceVertexIndicesAttr()
    mat=UsdShade.Material.Define(stage,LCD+"/BacklitSegments")
    s=UsdShade.Shader.Define(stage,LCD+"/BacklitSegments/Emission")
    s.CreateIdAttr("UsdPreviewSurface")
    from pxr import Sdf
    s.CreateInput("emissiveColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.56,.81,1.15))
    mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),"surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    set_lcd(mesh,"--- cP","60OFF  --%   s66")

