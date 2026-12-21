"""Mechanical dial response driven by the sealed chamber."""
import math

from pxr import UsdGeom

GAUGE = "/World/PressureGauge"


class PressureGauge:
    """Bourdon needle driven by gauge pressure and a finite mechanical response."""

    def __init__(self,stage,spec,ambient_kpa):
        self.scale=spec["range_bar"]
        self.start=-spec["span_deg"]/2
        self.span=spec["span_deg"]
        self.tau=spec["response_tau_s"]
        self.reading_increment=spec["reading_increment_bar"]
        self.ambient=ambient_kpa
        self.response=0.
        face=UsdGeom.Xformable(stage.GetPrimAtPath(GAUGE+"/Needle"))
        self.indicator=next(op for op in face.GetOrderedXformOps()
                            if op.GetOpType()==UsdGeom.XformOp.TypeRotateY)

    def advance(self,absolute_kpa,dt):
        pressure=(absolute_kpa-self.ambient)/100
        target=min(max(pressure,self.scale[0]),self.scale[1])
        self.response+=-math.expm1(-dt/self.tau)*(target-self.response)

    def show(self):
        angle=self.start+self.span*(self.response-self.scale[0])/(self.scale[1]-self.scale[0])
        self.indicator.Set(angle)

    def observe(self):
        angle=self.indicator.Get()
        bar=self.scale[0]+(angle-self.start)*(self.scale[1]-self.scale[0])/self.span
        reported=round(round(bar/self.reading_increment)*self.reading_increment, 4)
        return {"needle_angle_deg":angle,"gauge_bar":reported,
                "read_absolute_kpa":self.ambient+100*reported}
