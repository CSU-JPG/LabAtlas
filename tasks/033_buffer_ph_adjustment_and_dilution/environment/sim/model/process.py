"""Conservative process approximation driven only by measured apparatus observations."""
import math

class BufferProcess:
    def __init__(self,parameters):
        self.p=parameters;self.beaker_ml=float(parameters['initial_volume_ml']);self.flask_ml=0.
        self.water_ml=float(parameters['initial_water_ml']);self.reagent_ml=1.;self.spill_ml=0.
        self.flask_buffer_ml=0.
        self.ph=float(parameters['initial_ph']);self.ph_equilibrium=self.ph
        self.stirring=True;self.ph_stable_s=0.;self.doses=0;self.cycles=0;self.armed=True
        self.dose_pending=False;self.stop_touches=0;self.last_stop=False;self.delivered_ml=0.
        self.last_flows={};self.errors=[];self.wash_pressurized=False

    def pressure_from_contact(self,normal_force_N,grasped):
        threshold=self.p['wash_pressure_off_normal_force_N'] if self.wash_pressurized else self.p['wash_pressure_on_normal_force_N']
        return bool(grasped and normal_force_N>=threshold)

    def record_flask_spill(self, ml):
        self.spill_ml += ml
        self.last_flows['flask_spill'] = self.last_flows.get('flask_spill', 0.) + ml

    def receive_flask(self, ml, capacity_ml):
        received = min(ml, max(0., capacity_ml - self.flask_ml))
        self.flask_ml += received
        if received < ml:
            self.record_flask_spill(ml - received)
        return received

    def advance(self,dt,o):
        self.last_flows={}
        flask_capacity = o.get('flask_capacity_ml', math.inf)
        stop=bool(o['stop_contact'])
        if stop and not self.last_stop:
            self.stop_touches+=1;self.stirring=False
        self.last_stop=stop
        if o['plunger_travel_m']>=.0058 and self.armed and o['plunger_contact']:
            self.armed=False;self.doses+=1;self.dose_pending=True
            amount=min(self.reagent_ml,self.p['dose_ml']);self.reagent_ml-=amount
            if o['tip_over_beaker'] and o['dispenser_grasped']:
                self.beaker_ml+=amount;self.delivered_ml+=amount
                self.ph_equilibrium+=self.p['ph_response_per_dose']*amount/self.p['dose_ml']
                self.last_flows['dose']=amount
            else:
                self.spill_ml+=amount;self.errors.append('Dose discharged outside the supported buffer beaker')
        if o['plunger_travel_m']<=.0004 and not self.armed:
            self.armed=True
            if self.dose_pending:self.cycles+=1;self.dose_pending=False
        if self.stirring and o['electrode_immersed']:
            self.ph+=(self.ph_equilibrium-self.ph)*(1-math.exp(-dt/self.p['ph_time_constant_s']))
        in_range=abs(self.ph-self.p['target_ph'])<=self.p['ph_tolerance']
        self.ph_stable_s=self.ph_stable_s+dt if in_range and self.cycles == 1 and self.stirring and o['electrode_immersed'] else 0.
        # Stream transfer needs an actual tipped beaker, a directed spout and inserted funnel.
        if o['beaker_tilt_deg']>=60 and self.beaker_ml>0 and o['beaker_grasped']:
            amount=min(max(0.,self.beaker_ml-o.get('beaker_retained_ml',0.)),self.p['pour_rate_ml_s']*dt)
            if amount>0:
                self.beaker_ml-=amount
                if o['pour_aligned'] and o['funnel_inserted']:
                    received = self.receive_flask(amount, flask_capacity)
                    self.flask_buffer_ml += received
                    self.last_flows['pour']=amount
                else:self.spill_ml+=amount;self.last_flows['spill']=amount
        # Rigid-shell pressure is a calibrated force proxy, not a receiver gate.
        self.wash_pressurized=bool(o['wash_squeezed'])
        if self.wash_pressurized and self.water_ml>0:
            amount=min(self.water_ml,self.p['wash_rate_ml_s']*dt);self.water_ml-=amount
            if o['wash_aligned'] and o['funnel_inserted'] and not o['sealed']:
                self.receive_flask(amount, flask_capacity)
                self.last_flows['water']=amount
            else:
                self.spill_ml+=amount;self.last_flows['water_spill']=amount
        # Opening the neck removes gravity retention above the lowest rim.
        # The measured stopper pose gates leakage independently of hand contact.
        if not o['sealed'] and self.flask_ml > 0.:
            retained = o.get('flask_retained_ml', self.flask_ml)
            rate = o.get('flask_drain_ml_s', 0.)
            amount = min(max(0., self.flask_ml - retained), rate * dt)
            if amount > 0.:
                self.flask_buffer_ml *= 1. - amount / self.flask_ml
                self.flask_ml -= amount
                self.record_flask_spill(amount)
        if self.doses>1 and 'More than one dose' not in self.errors:self.errors.append('More than one dose')

    def state(self):
        return {k:getattr(self,k) for k in ('beaker_ml','flask_ml','flask_buffer_ml','water_ml','reagent_ml','spill_ml','ph','ph_equilibrium','stirring','ph_stable_s','doses','cycles','delivered_ml','stop_touches','wash_pressurized')}
