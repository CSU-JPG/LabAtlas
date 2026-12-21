"""State of the liquid film and neutral-atom emission on the actual platinum loop."""

from math import exp


class FlameTest:
    def __init__(self, cfg, dt):
        self.spec = cfg["flame"]
        self.dt = dt
        self.fractions = {name: 1 - exp(-cfg["flame"][attr] * dt) for name, attr in (
            ("pick", "sample_pickup_rate_s_inv"), ("wash", "wash_rate_s_inv"),
            ("dry", "thermal_dry_rate_s_inv"), ("volatile", "thermal_emission_decay_s_inv"),
        )}
        self.na = self.k = self.water = self.acid = self.heat = 0.
        self.carbonate = self.co2 = self.washed_na = 0.
        self.last = self.state(0., 0.)

    def state(self, na_light, k_light):
        return {
            "sodium_load": self.na, "potassium_load": self.k, "water_film": self.water,
            "acid_film": self.acid, "normalized_heat": self.heat,
            "carbonate_load": self.carbonate, "co2_equivalent": self.co2,
            "washed_sodium": self.washed_na, "na_emission": na_light, "k_emission": k_light,
            "observed_band": ("sodium_yellow" if na_light >= self.spec["color_switch_floor"]
                              else "potassium_violet" if k_light >= self.spec["color_switch_floor"]
                              else "baseline"),
        }

    def advance(self, liquid, heat_zone, wet_fraction):
        f = self.fractions
        wet_rate = f["pick"] * wet_fraction
        if liquid is not None:
            self.water += (1. - self.water) * wet_rate
            if liquid == "sodium":
                retained = (1. - self.na) * wet_rate
                self.na += retained
                self.carbonate += retained
            elif liquid == "potassium":
                retained = (1. - self.k) * wet_rate
                self.k += retained
                self.carbonate += retained
            else:
                # CO3²⁻ + 2 H⁺ → CO2 + H2O. Acid is in excess for the
                # thin film. The ions released into the bath are washed off.
                wash = f["wash"] * wet_fraction
                converted = self.carbonate * wash
                self.carbonate -= converted
                self.co2 += converted
                removed_na = self.na * wash
                self.washed_na += removed_na
                self.na -= removed_na
                self.k *= 1. - wash
                self.acid += (1. - self.acid) * wet_rate

        target = float(heat_zone)
        tau = self.spec["heat_tau_s"] if heat_zone else (.15 if liquid else .36)
        self.heat += (target - self.heat) * (1 - exp(-self.dt / tau))

        na_light = k_light = 0.
        if heat_zone:
            self.water *= 1. - f["dry"]*self.heat
            self.acid *= 1. - f["dry"]*self.heat
            excitation = self.heat * (1. - self.water)
            na_light = self.na * excitation
            k_light = self.k * excitation
            drawdown = 1. - f["volatile"] * excitation
            self.na *= drawdown
            self.k *= drawdown
            self.carbonate *= drawdown
        self.last = self.state(na_light, k_light)
        return self.last
