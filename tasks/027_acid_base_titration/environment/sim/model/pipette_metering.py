"""Quasi-static pipette volume follows measured passive-plunger travel.

The 8/12 mm nominal stops, 0.3 mm recognition bands and 0.15 mL blowout
remainder are task engineering assumptions, not manufacturer calibration.
No commanded robot target, elapsed animation time or inventory assignment
creates flow. Monotone measured travel prevents chatter from double pumping.
"""
from dataclasses import dataclass
import math

class PipetteStrokeCycle:
    def __init__(self, first_stop_m=.008, second_stop_m=.012, blowout_ml=.15):
        if not 0<first_stop_m<second_stop_m or blowout_ml<0:
            raise ValueError('Invalid metering stops')
        self.first_stop_m=first_stop_m
        self.second_stop_m=second_stop_m
        self.blowout_ml=blowout_ml
        self.reset()

    def reset(self, rest_position_m=0.):
        self.first_latched=False
        self.second_latched=False
        self.aspiration_armed=False
        self.rest_position_m=float(rest_position_m)
        self.phase=None
        self.aspiration_peak_m=None
        self.aspiration_fraction=0.
        self.cycle_setting_ml=0.
        self.initial_loaded_ml=0.
        self.first_requested_ml=0.
        self.blowout_requested_ml=0.

    @staticmethod
    def fraction(value):return max(0.,min(1.,float(value)))

    @staticmethod
    def at_rest(displacement_m):
        return displacement_m > -.0005

    def observe(self, displacement_m, loaded_ml, setting_ml, attached=True, submerged=False):
        if not all(math.isfinite(v) for v in (displacement_m,loaded_ml,setting_ml)):
            raise ValueError('Nonfinite pipette measurement')
        if loaded_ml<0 or setting_ml<=0:raise ValueError('Invalid pipette volume')
        if not attached:
            self.reset();return []
        actions=[]
        first=self.first_stop_m-.0003
        second=self.second_stop_m-.0003
        at_rest=self.at_rest(displacement_m)
        if self.aspiration_armed:
            self.aspiration_peak_m=min(self.aspiration_peak_m,displacement_m)
            excursion=displacement_m-self.aspiration_peak_m
            # Ignore small native contact chatter before a genuine return stroke.
            if excursion>.0002 or self.phase=='aspirating' or at_rest:
                self.phase='aspirating'
                progress=1. if at_rest else self.fraction(
                    excursion/max(1e-9,self.rest_position_m-self.aspiration_peak_m))
                delta=max(0.,progress-self.aspiration_fraction)*self.cycle_setting_ml
                self.aspiration_fraction=max(self.aspiration_fraction,progress)
                # Travel through air consumes capacity; later immersion cannot
                # retroactively fill the part of the stroke already used in air.
                if submerged and delta>1e-12:
                    actions.append(('aspirate',min(delta,max(0.,setting_ml-loaded_ml)),
                                    'actual_plunger_return_stroke_submerged'))
            self.first_latched|=displacement_m<=-first
            self.second_latched|=displacement_m<=-second
            if at_rest:self.reset(displacement_m)
            return [a for a in actions if a[1]>1e-12]
        if at_rest:
            self.reset(displacement_m);return []
        if self.phase is None:
            if loaded_ml>1e-9 and self.rest_position_m-displacement_m>.0002:
                self.phase='dispensing';self.initial_loaded_ml=loaded_ml
                self.cycle_setting_ml=setting_ml
            elif loaded_ml<=1e-9 and displacement_m<=-first:
                self.phase='prepressed';self.aspiration_armed=True
                self.aspiration_peak_m=displacement_m;self.cycle_setting_ml=setting_ml
        self.first_latched|=displacement_m<=-first
        self.second_latched|=displacement_m<=-second
        if self.phase=='dispensing':
            first_capacity=max(0.,min(self.initial_loaded_ml,self.cycle_setting_ml)-self.blowout_ml)
            first_fraction=self.fraction((self.rest_position_m-displacement_m)/
                                         max(1e-9,self.rest_position_m+first))
            target=first_capacity*first_fraction
            delta=min(loaded_ml,max(0.,target-self.first_requested_ml))
            self.first_requested_ml=max(self.first_requested_ml,target)
            if delta>1e-12:
                actions.append(('dispense',delta,'actual_plunger_dispense_stroke'));loaded_ml-=delta
            blowout_capacity=self.initial_loaded_ml-first_capacity
            target=blowout_capacity*self.fraction((-displacement_m-first)/(second-first))
            delta=min(loaded_ml,max(0.,target-self.blowout_requested_ml))
            self.blowout_requested_ml=max(self.blowout_requested_ml,target)
            if delta>1e-12:actions.append(('dispense',delta,'actual_plunger_blowout_stroke'))
        return actions



@dataclass
class PlungerHoldFeedback:
    target_m: float
    gain_per_s: float = 10.
    deadband_m: float = .00002
    max_offset_m: float = .0008
    max_speed_mps: float = .001
    offset_m: float = 0.

    def update(self, measured_m, dt):
        if not math.isfinite(measured_m) or not math.isfinite(dt) or dt<=0:
            raise ValueError('Finite plunger reading and positive dt are required')
        error=measured_m-self.target_m
        if abs(error)<=self.deadband_m:return self.offset_m
        speed=max(-self.max_speed_mps,min(self.max_speed_mps,-self.gain_per_s*error))
        candidate=self.offset_m+speed*dt
        if abs(candidate)>self.max_offset_m:
            raise RuntimeError('Plunger feedback exhausted its collision-checked offset')
        self.offset_m=candidate
        return candidate
