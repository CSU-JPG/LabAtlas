"""Beer-Lambert process approximation, gated by measured instrument interaction."""
class AbsorbanceProcess:
 def __init__(self,config,samples):
  self.config=config;self.samples=samples;self.status="ready";self.active=None;self.elapsed=0.;self.readings={};self.events=[];self.pressed=False;self.start_count=0;self.error=None
 def tick(self,dt,time,*,lid_closed,seated_sample,button_down,button_released,button_contact):
  if button_released:self.pressed=False
  if self.active:
   if not lid_closed or seated_sample!=self.active:
    self.error="Sample or lid changed during acquisition";self.status="invalid";self.active=None;return
   self.elapsed+=dt
   if self.elapsed+1e-9>=self.config["measurement_duration_s"]:
    sample=self.active
    value=round(self.config["absorbance_per_mg_l"]*self.samples[sample]["concentration_mg_l"],3)
    self.readings[sample]=dict(absorbance=value,wavelength_nm=self.config["wavelength_nm"],completed_at_s=time)
    self.events.append(dict(kind="reading",sample=sample,time_s=time,absorbance=value));self.status="result_"+sample;self.active=None
  if button_down and button_contact and not self.pressed:
   self.pressed=True
   if lid_closed and seated_sample and not self.active and all(self.config[k] for k in ("blank_corrected","first_standard_complete","preset_checked")):
    self.active=seated_sample;self.elapsed=0.;self.start_count+=1;self.status="measuring"
    self.events.append(dict(kind="measure_press",sample=seated_sample,time_s=time))
 def state(self):
  calibration=None;unknown=None
  if "S2" in self.readings:
   first=self.config["first_standard"];second=self.samples["S2"]
   slope=(self.readings["S2"]["absorbance"]-first["absorbance"])/(second["concentration_mg_l"]-first["concentration_mg_l"])
   intercept=first["absorbance"]-slope*first["concentration_mg_l"]
   calibration=dict(slope_A_per_mg_l=slope,intercept_A=intercept,standard_points=[dict(concentration_mg_l=first["concentration_mg_l"],absorbance=first["absorbance"]),dict(concentration_mg_l=second["concentration_mg_l"],absorbance=self.readings["S2"]["absorbance"])],blank_residual_A=self.config["blank_absorbance"]-intercept)
   if "U" in self.readings:unknown=(self.readings["U"]["absorbance"]-intercept)/slope
  return dict(calibration=calibration,unknown_concentration_mg_l=unknown,status=self.status,active=self.active,elapsed_s=self.elapsed,start_count=self.start_count,readings=dict(self.readings),events=list(self.events),error=self.error,lamp_active=self.active is not None)

