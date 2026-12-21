"""Optical process approximation driven by real sample seating and touchscreen contact."""
import math

import numpy as np


class Polarimetry:
    def __init__(self,spec):
        self.spec=spec
        self.pending=None
        self.elapsed=0.
        self.zero=None
        self.result=None
        self.events=[]

    def advance(self,t,dt,closed,seated,press):
        if press=="Zero" and closed and seated=="Water" and self.pending is None:
            self.zero=None
            self.result=None
            self.pending=("Zero","Water",self.spec["zero_time_s"])
            self.elapsed=0.
            self.events.append((t,"zero_start"))
        if press=="Start" and closed and seated=="Sucrose" and self.zero is not None and self.pending is None:
            self.result=None
            self.pending=("Start","Sucrose",self.spec["measuring_time_s"])
            self.elapsed=0.
            self.events.append((t,"measure_start"))
        if self.pending is None:
            return
        mode,required,duration=self.pending
        if not closed or seated!=required:
            self.events.append((t,mode.lower()+"_aborted"))
            self.pending=None
            self.elapsed=0.
            return
        self.elapsed+=dt
        if self.elapsed+1e-8<duration:
            return
        self.pending=None
        if mode=="Zero":
            self.zero=0.
            self.events.append((t,"water_zeroed"))
        else:
            self.result=round(self.spec["specific_rotation"]*self.spec["concentration_g_ml"]
                              *self.spec["pathlength_mm"]/100.-self.zero,2)
            self.events.append((t,"sucrose_recorded"))

    def display(self,closed):
        if not closed:
            return "open"
        if self.pending:
            return "zeroing" if self.pending[0]=="Zero" else "measuring"
        if self.result is not None:
            return "result"
        if self.zero is not None:
            return "blank"
        return "ready"


def level_cell(rotation,spec):
    angle=math.degrees(math.acos(float(np.clip(rotation[0,0],-1.,1.))))
    roll=math.degrees(math.acos(float(np.clip(rotation[2,2],-1.,1.))))
    return max(angle,roll)<=spec["cell_angle_tolerance_deg"]


def valid_seat(position,rotation,expected,spec):
    return (np.linalg.norm(np.asarray(position)-expected)<=spec["cell_tolerance_m"]
            and level_cell(rotation,spec))
