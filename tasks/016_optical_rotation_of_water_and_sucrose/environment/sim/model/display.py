from pathlib import Path
from pxr import Sdf, Usd, UsdShade
from .instrument_frames import BODY

class Display:
    def __init__(self,stage):
        self.inputs=[]
        for prim in Usd.PrimRange(stage.GetPrimAtPath(BODY)):
            if "Optical_readout" not in str(prim.GetPath()):
                continue
            source=UsdShade.Shader(prim)
            entry=source.GetInput("file")
            if entry and entry.Get().path.endswith("ready.png"):
                self.inputs.append(entry)
        if not self.inputs:
            raise RuntimeError("Instrument display texture is missing from the USD asset")
        self.name=None

    def show(self,name):
        if self.name!=name:
            image=Path(__file__).parent/"display_images"/f"{name}.png"
            for entry in self.inputs:
                entry.Set(Sdf.AssetPath(str(image)))
            self.name=name


