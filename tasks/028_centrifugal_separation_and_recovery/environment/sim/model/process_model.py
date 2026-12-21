"""Conservative material bookkeeping and operation-triggered separation state."""
from dataclasses import dataclass, field
from copy import deepcopy
import math

@dataclass
class Contents:
    carrier_ml: float = 0.0
    carrier_g: float = 0.0
    suspended_g: float = 0.0
    pellet_g: float = 0.0

    @property
    def mass_g(self):
        return self.carrier_g + self.suspended_g + self.pellet_g

    def add(self, other):
        self.carrier_ml += other.carrier_ml
        self.carrier_g += other.carrier_g
        self.suspended_g += other.suspended_g
        self.pellet_g += other.pellet_g

    def withdraw(self, volume_ml, pellet_fraction=0.0):
        fraction = min(1.0, max(0.0, volume_ml) / max(self.carrier_ml, 1e-15))
        result = Contents(self.carrier_ml * fraction, self.carrier_g * fraction, self.suspended_g * fraction, self.pellet_g * min(1.0, max(0.0, pellet_fraction)))
        self.carrier_ml -= result.carrier_ml
        self.carrier_g -= result.carrier_g
        self.suspended_g -= result.suspended_g
        self.pellet_g -= result.pellet_g
        return result

    def state(self):
        return {'volume_ml': self.carrier_ml, 'mass_g': self.mass_g, 'suspended_g': self.suspended_g, 'pellet_g': self.pellet_g}

@dataclass
class TubeState:
    contents: Contents = field(default_factory=Contents)
    initial_sample_ml: float = 0.0
    initial_solids_g: float = 0.0
    wash_added_ml: float = 0.0
    balance_added_ml: float = 0.0
    removed_ml: list = field(default_factory=lambda : [0.0, 0.0])
    disturbance: float = 0.0
    rock_extreme: int = 0
    rock_half_cycles: int = 0
    centrifuge_exposure_s: list = field(default_factory=lambda : [0.0, 0.0])

class ProcessModel:

    def __init__(self, parameters):
        self.p = deepcopy(parameters)
        source_ml = float(parameters['source_volume_ml'])
        wash_ml = float(parameters['wash_reservoir_ml'])
        solids = source_ml * parameters['initial_solids_g_ml']
        self.reservoirs = {'sample_bottle': Contents(source_ml, source_ml * parameters['sample_density_g_ml'] - solids, solids), 'wash_bottle': Contents(wash_ml, wash_ml * parameters['wash_density_g_ml']), 'waste': Contents(), 'spill': Contents()}
        self.tubes = {name: TubeState() for name in ('tube_1', 'tube_2')}
        self.tip = Contents()
        self.tip_origin = None
        self.tip_source_round = None
        self.time_s = 0.0
        self.round_index = 0
        self.running = False
        self.hold_s = 0.0
        self.last_rpm = 0.0
        self.completed_runs = []
        self.events = []
        self.violations = []
        self.last_observation = None
        self.initial_mass_g = sum((c.mass_g for c in self.reservoirs.values()))
        self.initial_volume_ml = sum((c.carrier_ml for c in self.reservoirs.values()))
        self.last_stroke_ml = None
        self.balance_stable = {name: 0.0 for name in self.tubes}
        self.balance_readings = {}
        self.last_scale_mass = None
        self.last_scale_tube = None
        self.last_material_change_s = {name: 0.0 for name in self.tubes}

        # Prepared initial load: one aliquot and an opposed sealed counterweight.
        sample=self.reservoirs['sample_bottle'].withdraw(self.p['sample_target_ml'])
        self.tubes['tube_1'].contents.add(sample)
        self.tubes['tube_1'].initial_sample_ml=sample.carrier_ml
        self.tubes['tube_1'].initial_solids_g=sample.suspended_g
        counter=self.reservoirs['wash_bottle'].withdraw(sample.mass_g/self.p['wash_density_g_ml'])
        self.tubes['tube_2'].contents.add(counter)

    def reset(self):
        self.__init__(self.p)

    def contents(self, name):
        return self.tubes[name].contents if name in self.tubes else self.reservoirs[name]

    def state(self):
        tubes = {}
        for (name, tube) in self.tubes.items():
            tubes[name] = {**tube.contents.state(), 'sample_added_ml': tube.initial_sample_ml, 'initial_solids_g': tube.initial_solids_g, 'wash_added_ml': tube.wash_added_ml, 'balance_added_ml': tube.balance_added_ml, 'last_material_change_s': self.last_material_change_s[name], 'supernatant_removed_ml': tube.removed_ml.copy(), 'rock_half_cycles': tube.rock_half_cycles, 'disturbance': tube.disturbance, 'centrifuge_exposure_s': tube.centrifuge_exposure_s.copy()}
        portions = list(self.reservoirs.values()) + [t.contents for t in self.tubes.values()] + [self.tip]
        mass = sum((c.mass_g for c in portions))
        volume = sum((c.carrier_ml for c in portions))
        return {'time_s': self.time_s, 'tubes': tubes, 'reservoirs': {n: c.state() for (n, c) in self.reservoirs.items()}, 'pipettor': self.tip.state(), 'balance_readings': deepcopy(self.balance_readings), 'centrifuge': {'running': self.running, 'round_index': self.round_index, 'modeled_rpm': self.last_rpm, 'hold_s': self.hold_s, 'completed_runs': deepcopy(self.completed_runs)}, 'material': {'initial_mass_g': self.initial_mass_g, 'accounted_mass_g': mass, 'mass_error_g': mass - self.initial_mass_g, 'volume_error_ml': volume - self.initial_volume_ml}, 'violations': deepcopy(self.violations)}
