"""Calibrated cross-sections and gravity-defined liquid planes for the glassware."""
import json
import math
from pathlib import Path

import numpy as np

class Vessel:
    def __init__(self, profile, outlet, calibration=None):
        self.profile=np.asarray(profile,dtype=float)
        self.outlet=np.asarray(outlet,dtype=float)
        self.z=(self.profile[:-1,0]+self.profile[1:,0])/2
        self.r=(self.profile[:-1,1]+self.profile[1:,1])/2
        self.dz=np.diff(self.profile[:,0])
        self.scale=1.
        if calibration is not None:
            z,volume=calibration
            self.scale=volume/self.volume(np.array([0,0,1]),z)

    def volume(self, up, plane, integrate_section=False):
        lateral=math.hypot(*up[:2])
        if lateral<1e-5:
            h=np.clip((plane-up[2]*self.profile[:-1,0])*np.sign(up[2]),0,self.dz)
            if up[2]<0:
                h=self.dz-np.clip((plane/up[2]-self.profile[:-1,0]),0,self.dz)
            area=math.pi*self.r**2
            return float(np.sum(area*h)*1e6*self.scale)
        offset=(plane-up[2]*self.z)/lateral
        r=np.maximum(1e-9,self.r)
        u=np.clip(offset/r,-1,1)
        area=r*r*(np.arccos(-u)+u*np.sqrt(np.maximum(0,1-u*u)))
        if integrate_section and abs(up[2])>.02:
            a=(plane-up[2]*self.profile[:-1,0])/(lateral*r)
            b=(plane-up[2]*self.profile[1:,0])/(lateral*r)
            partial=(np.maximum(a,b)>-1)&(np.minimum(a,b)<1)&(np.abs(a-b)>1e-7)
            def primitive(values):
                bounded=np.clip(values,-1.,1.)
                height=np.sqrt(1.-bounded*bounded)
                return bounded*np.arccos(-bounded)+height-height**3/3.+math.pi*np.maximum(0.,values-1.)
            left,right=a[partial],b[partial]
            area[partial]=r[partial]**2*(primitive(left)-primitive(right))/(left-right)
        return float(np.sum(area*self.dz)*1e6*self.scale)

    def plane(self, up, volume, integrate_section=False):
        low=float(np.min(up[2]*self.z-np.linalg.norm(up[:2])*self.r))-.002
        high=float(np.max(up[2]*self.z+np.linalg.norm(up[:2])*self.r))+.002
        for _ in range(25):
            mid=(low+high)/2
            if self.volume(up,mid,integrate_section)<volume:
                low=mid
            else:
                high=mid
        return (low+high)/2

    def upright_level(self, ml):
        return self.plane(np.array([0.,0.,1.]),ml)

def instruments():
    def profile(r0,r1,z0,z1):
        z=np.linspace(z0,z1,120)
        return np.c_[z,np.linspace(r0,r1,len(z))]
    flask=Path(__file__).with_name("flask_geometry.json")
    inner=np.asarray(json.loads(flask.read_text())["inner_profile"])
    return {
        "flask": Vessel(inner,[0,0,.170],(.125,100.)),
        "beaker": Vessel(profile(.0224,.0238,.003,.072),[-.0309,0,.0708]),
        "wash": Vessel(profile(.0301,.03065,.002,.091),[0,.07,.1255]),
        "rinse": Vessel(profile(.0224,.0238,.003,.072),[-.0309,0,.0708]),
        "funnel": Vessel(np.r_[profile(.00250,.00250,0,.0598),
                               profile(.00250,.02388,.0598,.09713)], [0,0,0]),
    }
