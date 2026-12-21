"""Linear capillary-gravity free surface in the upright cylindrical beaker."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import jnp_zeros, jv

from .dimensions import BEAKER_FLOOR, BEAKER_INNER_RADIUS, ROTOR_LENGTH, fill_height
from .fluid import GRAVITY, MEASURING_BOTTOM, MEASURING_RADIUS, MEASURING_TOP

WET_SECTIONS = ((-ROTOR_LENGTH, MEASURING_BOTTOM, .0016),
                (MEASURING_BOTTOM, MEASURING_TOP, MEASURING_RADIUS),
                (MEASURING_TOP, 0., .0016))
RADIUS = BEAKER_INNER_RADIUS
AREA = math.pi*RADIUS**2
GAUSS_X = np.array([-.7745966692414834, 0., .7745966692414834])
GAUSS_W = np.array([5., 8., 5.])/18.


class CupSurface:
    """Advance surface elevation and potential on the physics clock.

    J'_m(k R)=0 enforces no radial wall flow. The dispersion relation includes
    capillarity, and dissipation includes the bulk and the no-slip wall layer.
    A moving spindle drives the kinematic boundary condition through the
    depth-weighted volume it displaces in each mode.
    """

    def __init__(self, material, volume_ml, surface_tension, dt):
        self.dt = dt
        self.volume_m3 = volume_ml*1.e-6
        self.nominal_level = fill_height(volume_ml)
        self.level = self.nominal_level
        depth = self.nominal_level-BEAKER_FLOOR
        modes = [(m, root, sine) for m in range(5)
                 for root in jnp_zeros(m, 2 if m<4 else 1)
                 for sine in ((False, True) if m else (False,))]
        self.orders, roots, sine = np.asarray(modes, dtype=float).T
        self.sine = sine.astype(bool)
        self.k = roots/RADIUS
        beta = 1.-(self.orders/roots)**2
        self.normalization = 1./np.sqrt(beta*jv(self.orders,roots)**2 *
                                        np.where(self.orders>0.,.5,1.))
        self.k_depth = self.k*depth
        cosh2 = np.cosh(self.k_depth)**2
        vertical = np.tanh(self.k_depth)
        self.dispersion = self.k*vertical*(GRAVITY + surface_tension/material.density_kg_m3*self.k**2)
        self.omega = np.sqrt(self.dispersion)
        kin_viscosity = material.viscosity_pa_s/material.density_kg_m3
        even = vertical/(2.*self.k)+depth/(2.*cosh2)
        odd = vertical/(2.*self.k)-depth/(2.*cosh2)
        floor = self.k/(vertical*cosh2)
        wall = 2.*((self.orders/RADIUS)**2*even+self.k**2*odd)/(RADIUS*beta*self.k*vertical)
        self.damping = 2.*kin_viscosity*self.k**2 + .5*np.sqrt(kin_viscosity*self.omega/2.)*(wall+floor)
        self.decay = np.exp(-self.damping*dt)
        damped_frequency2 = self.dispersion-self.damping**2
        frequency = np.sqrt(np.abs(damped_frequency2))
        phi = frequency*dt
        oscillates = damped_frequency2>=0.
        self.cosine = np.where(oscillates,np.cos(phi),np.cosh(phi))
        self.sine_per_omega = np.divide(np.where(oscillates,np.sin(phi),np.sinh(phi)),frequency,
                                        out=np.full_like(frequency,dt),where=frequency>1.e-12)
        self.heights = np.zeros_like(self.k)
        self.rates = np.zeros_like(self.k)
        self.last_displacement = np.zeros_like(self.k)
        self.tilt_x = np.where((self.orders==1)&~self.sine,self.normalization*jv(2,roots)/self.k,0.)
        self.tilt_y = np.where((self.orders==1)&self.sine,self.normalization*jv(2,roots)/self.k,0.)
        self.swirl = np.zeros_like(self.k)
        self.swirl_target = np.zeros_like(self.k)
        self.swirl_filter = -math.expm1(-dt/.32)
        self.capillary_length = math.sqrt(surface_tension/(material.density_kg_m3*GRAVITY))
        self.time = 0.
        self.peak_wave_m = 0.
        self.wave_m = 0.
        self.last_wave_over_tolerance_s = 0.
        self.coherent_rest_m = .00007
        bin_count = 12
        self.radial_grid = (np.arange(bin_count)+.5)*RADIUS/bin_count
        xy = np.column_stack((self.radial_grid,np.zeros(bin_count)))
        self.swirl_basis = self.modes(xy).T*(2.*self.radial_grid/(RADIUS*bin_count))
        self.swirl_basis[self.orders!=0] = 0.

    def modes(self,xy):
        r = np.hypot(xy[:,0],xy[:,1])
        theta = np.arctan2(xy[:,1],xy[:,0])
        angles = theta[:,None]*self.orders
        angular = np.where(self.sine,np.sin(angles),np.cos(angles))
        return jv(self.orders,r[:,None]*self.k)*angular*self.normalization

    def displacement(self, origin, axis):
        wet_end = (self.nominal_level-origin[2])/max(.2,axis[2])
        sample, weights, widths = [], [], []
        for low,high,radius in WET_SECTIONS:
            end = min(high,wet_end)
            if end>low:
                midpoint = .5*(end+low)
                length = end-low
                sample.extend(origin+(midpoint+GAUSS_X*length/2.)[:,None]*axis)
                weights.extend(math.pi*radius**2*length*GAUSS_W)
                widths.extend((radius,)*3)
        if not sample:
            return 0., np.zeros_like(self.k)
        q = np.asarray(sample)
        vol = np.asarray(weights)
        depth = np.maximum(0.,q[:,2]-BEAKER_FLOOR)
        shape = np.cosh(depth[:,None]*self.k)/np.cosh(self.k_depth)
        kr = np.asarray(widths)[:,None]*self.k
        finite_width = 2.*jv(1,kr)/kr
        flux = (vol @ (self.modes(q[:,:2])*shape*finite_width))/AREA
        return float(vol.sum()),flux

    def update_swirl(self, position, velocity, rotor_centered):
        # Coherent azimuthal velocity in the solved upper layer supplies the
        # small radial pressure gradient while the spindle is turning.
        if not rotor_centered:
            self.swirl_target.fill(0.)
            return
        x,y,z=position.T
        r=np.hypot(x,y)
        selected=(z>self.nominal_level-.018)&(r<.99*RADIUS)&(r>.0038)
        r=r[selected]
        u=velocity[selected]
        azimuth=(x[selected]*u[:,1]-y[selected]*u[:,0])/r
        shell=np.minimum((r/RADIUS*len(self.radial_grid)).astype(int),len(self.radial_grid)-1)
        count=np.bincount(shell,minlength=len(self.radial_grid))
        angular=np.divide(np.bincount(shell,weights=azimuth,minlength=len(count)),count,
                          out=np.zeros(len(count)),where=count>8)
        head=np.cumsum(angular**2/self.radial_grid)*(RADIUS/len(count))/GRAVITY
        self.swirl_target = self.swirl_basis @ head

    def step(self, gravity, rotor, axis, contained):
        excluded, displacement = (self.displacement(rotor,axis) if contained
                                  else (0., np.zeros_like(self.k)))
        self.level = self.nominal_level + excluded/AREA
        self.swirl += self.swirl_filter*(self.swirl_target-self.swirl)
        equilibrium = (self.tilt_x*gravity[0]+self.tilt_y*gravity[1])/max(1.,-gravity[2]) + self.swirl
        # Exact unforced propagation of each damped oscillator over a step,
        # with the imposed displacement split symmetrically about that step.
        delta = .5*(displacement-self.last_displacement)
        offset = self.heights+delta-equilibrium
        self.heights = equilibrium + delta + self.decay*(
            offset*self.cosine+(self.rates+self.damping*offset)*self.sine_per_omega)
        self.rates = self.decay*(self.rates*(self.cosine-self.damping*self.sine_per_omega)
                                - self.dispersion*offset*self.sine_per_omega)
        self.last_displacement = displacement
        self.wave_m = float(np.linalg.norm(np.r_[self.heights-equilibrium,self.rates/self.omega]))
        self.peak_wave_m = max(self.peak_wave_m,self.wave_m)
        self.time += self.dt
        if self.wave_m > self.coherent_rest_m:
            self.last_wave_over_tolerance_s = self.time

    def meniscus(self,xy,height):
        radius = np.hypot(xy[:,0],xy[:,1])
        # The mean-lift subtraction leaves the calibrated volume unchanged.
        scale = self.capillary_length
        mean = 2.*scale/RADIUS*(1.-scale/RADIUS*(1.-math.exp(-RADIUS/scale)))
        return height*(np.exp((radius-RADIUS)/scale)-mean)

    def height_near(self,xy):
        return self.level+float(self.modes(np.asarray(xy)[None,:])[0]@self.heights)
