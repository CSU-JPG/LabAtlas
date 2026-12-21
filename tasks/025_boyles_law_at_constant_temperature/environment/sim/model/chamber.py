"""Sealed air chamber and instrument response driven by measured piston travel."""
from math import exp, pi

GAMMA_AIR = 1.4
GAS_CONSTANT_J_MOL_K = 8.314462618
KELVIN_AT_ZERO_C = 273.15


class Chamber:
    """Lumped thermal model with compression work and heat loss to ambient."""

    def __init__(self, initial_barrel_ml, dead_volume_ml, ambient_c,
                 ambient_kpa, bore_m, thermal_time_s):
        self.dead_volume_ml = dead_volume_ml
        self.ambient_k = ambient_c + KELVIN_AT_ZERO_C
        self.ambient_kpa = ambient_kpa
        self.thermal_time_s = thermal_time_s
        self.piston_area_m2 = pi * (bore_m / 2)**2
        self.barrel_ml = initial_barrel_ml
        self.gas_k = self.ambient_k
        self.sensor_k = self.ambient_k
        # One kPa·mL equals 1e-3 J.
        self.moles = (ambient_kpa * self.total_ml * .001 /
                      (GAS_CONSTANT_J_MOL_K * self.ambient_k))

    @property
    def total_ml(self):
        return self.barrel_ml + self.dead_volume_ml

    @property
    def absolute_kpa(self):
        return self.moles * GAS_CONSTANT_J_MOL_K * self.gas_k / (self.total_ml * .001)

    @property
    def sensor_c(self):
        return self.sensor_k - KELVIN_AT_ZERO_C

    @property
    def outward_force_n(self):
        """Pressure load on the piston, positive toward increasing volume."""
        return (self.absolute_kpa - self.ambient_kpa) * 1000 * self.piston_area_m2

    def update(self, observed_barrel_ml, dt_s):
        if observed_barrel_ml <= 0 or dt_s <= 0:
            raise ValueError("Positive chamber volume and time step are required")
        former_total = self.total_ml
        self.barrel_ml = observed_barrel_ml
        after_work_k = self.gas_k * (former_total / self.total_ml)**(GAMMA_AIR - 1)
        cool = exp(-dt_s / self.thermal_time_s)
        self.gas_k = self.ambient_k + (after_work_k - self.ambient_k) * cool
        # Engineering one-pole approximation to the documented fast thermistor.
        thermistor_decay = exp(-dt_s / .5)
        self.sensor_k = self.gas_k + (self.sensor_k - self.gas_k) * thermistor_decay
