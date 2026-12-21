"""GPU free-surface particle liquid with SI viscosity and spindle reactions.

Density projection follows Position Based Fluids (Macklin & Müller, SIGGRAPH 2013).
The neighbor search and SPH viscosity use NVIDIA Warp, following its SPH example.
Solid-boundary samples carry occupied volume, and the spindle receives the
opposite fluid impulses from the moving-wall solve.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import warp as wp

from .dimensions import BEAKER_FLOOR, BEAKER_HEIGHT, BEAKER_INNER_RADIUS, ROTOR_LENGTH
from .dimensions import fill_height, mixture_viscosity_cp

GRAVITY = 9.80665
MEASURING_RADIUS = .005125
MEASURING_BOTTOM = -ROTOR_LENGTH + .0022
MEASURING_TOP = MEASURING_BOTTOM + .05395


@dataclass(frozen=True)
class FluidMaterial:
    density_kg_m3: float
    viscosity_pa_s: float

    @classmethod
    def from_solution(cls, glycerol_fraction, temperature_c):
        """Volk and Kähler density with contraction, Cheng dynamic viscosity."""
        t = temperature_c
        w = glycerol_fraction
        water = 1000.0 * (1.0 - abs((t - 3.98) / 615.0)**1.71)
        glycerol = 1273.0 - 0.612 * t
        contraction = 1.0 + (1.78e-6*t*t - 1.82e-4*t + 0.0141) * math.sin(math.pi*w**1.31)**0.81
        return cls(contraction / ((1-w)/water + w/glycerol),
                   1.0e-3 * mixture_viscosity_cp(w, t))


@wp.func
def inner_radius(z: float):
    a = wp.float32(.0370)
    if z > .0042:
        a = wp.lerp(.0370, .0405, wp.clamp((z-.0042)/.0013,0.,1.))
    if z > .0055:
        a = wp.lerp(.0405, .0419, wp.clamp((z-.0055)/.0015,0.,1.))
    if z > .007:
        a = wp.lerp(.0419, .04265, wp.clamp((z-.007)/.003,0.,1.))
    if z > .115:
        a = wp.lerp(.04265, .0436, wp.clamp((z-.115)/.0093,0.,1.))
    return a


@wp.func
def w_density(r2: float, h2: float, scale: float):
    q = wp.max(h2-r2, 0.)
    return scale*q*q*q


@wp.func
def w_gradient(r: wp.vec3, h2: float, scale: float):
    q = wp.max(h2-wp.dot(r,r),0.)
    return scale*q*q*r


@wp.func
def viscosity_gradient(r: wp.vec3, h: float, scale: float):
    # Radial derivative of the compact cubic spline, divided by radius.
    # The negative radial gradient dissipates relative velocity symmetrically.
    a = wp.length(r)
    q = a/h
    if q < .5:
        return scale*(-12.+18.*q)
    if q < 1.:
        return -6.*scale*(1.-q)*(1.-q)/q
    return wp.float32(0.)


@wp.kernel
def transform_ghosts(
    local: wp.array(dtype=wp.vec3), boundary: wp.array(dtype=wp.vec3),
    out: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3), pose: wp.transform,
    linear: wp.vec3, angular: wp.vec3,
):
    i = wp.tid()
    offset = wp.transform_vector(pose,local[i])
    out[i] = wp.transform_get_translation(pose)+offset
    vel[i] = linear+wp.cross(angular,wp.transform_vector(pose,boundary[i]))


@wp.kernel
def transport(
    x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
    predicted: wp.array(dtype=wp.vec3),
    liquid_grid: wp.uint64, wall_grid: wp.uint64, rotor_grid: wp.uint64,
    wall: wp.array(dtype=wp.vec3), rotor: wp.array(dtype=wp.vec3),
    rotor_v: wp.array(dtype=wp.vec3), origin: wp.vec3, omega: wp.vec3, euler: wp.vec3,
    rotor_on: bool, gravity: wp.vec3, h: float, grad_scale: float,
    density_grad_scale: float, rest_height: float, support_floor: float,
    volume: float, mass: float, nu: float, dt: float,
    reaction: wp.array(dtype=wp.spatial_vector),
):
    i = wp.tid()
    xi = x[i]
    ui = v[i]
    lap = wp.vec3(0.)
    kinematic = 2.*nu*volume
    # Split hydrostatic reference pressure from the iterative dynamic pressure.
    # An exact static column has zero net acceleration after this term and g.
    h2 = h*h
    gz = wp.max(-gravity[2],0.)
    pi = gz*wp.max(rest_height-xi[2],0.)
    prior = wp.float32(0.)
    completeness = wp.float32(0.)
    for j in wp.hash_grid_query(liquid_grid, xi, h):
        factor = viscosity_gradient(xi-x[j],h,grad_scale)
        lap += factor*(ui-v[j])
        offset=xi-x[j]
        grad_z=w_gradient(offset,h2,density_grad_scale)[2]
        prior -= (gz*wp.max(rest_height-x[j][2],0.)-pi)*grad_z
        completeness -= offset[2]*grad_z
    for j in wp.hash_grid_query(wall_grid, xi, h):
        factor = viscosity_gradient(xi-wall[j],h,grad_scale)
        lap += 2.*factor*ui
        offset=xi-wall[j]
        grad_z=w_gradient(offset,h2,density_grad_scale)[2]
        prior -= (gz*wp.max(rest_height-wall[j][2],0.)-pi)*grad_z
        completeness -= offset[2]*grad_z
    if rotor_on:
        rotor_lap = wp.vec3(0.)
        for j in wp.hash_grid_query(rotor_grid, xi, h):
            q = rotor[j]
            factor = viscosity_gradient(xi-q,h,grad_scale)
            term = 2.*factor*(ui-rotor_v[j])
            rotor_lap += term
            offset=xi-q
            grad_z=w_gradient(offset,h2,density_grad_scale)[2]
            prior -= (gz*wp.max(rest_height-q[2],0.)-pi)*grad_z
            completeness -= offset[2]*grad_z
        # These noncentral viscous impulses act at the liquid sample. The
        # opposing moment uses that same point to balance angular momentum.
        rotor_torque = wp.cross(xi-origin,rotor_lap)
        lap += rotor_lap
        impulse_factor = -mass*dt*kinematic
        if wp.length_sq(rotor_lap)+wp.length_sq(rotor_torque)>0.:
            wp.atomic_add(reaction,0,wp.spatial_vector(impulse_factor*rotor_lap,impulse_factor*rotor_torque))

    frame = gravity-2.*wp.cross(omega,ui)-wp.cross(euler,xi)-wp.cross(omega,wp.cross(omega,xi))
    # Correct excess discrete kernel support without amplifying a deficient
    # stencil near the free surface. Gravity acts on under-filled regions.
    hydrostatic=volume*prior/wp.max(support_floor,volume*completeness)
    frame[2]+=hydrostatic
    predicted[i] = xi+dt*(ui+dt*(frame+kinematic*lap))


@wp.kernel
def density_constraint(
    x: wp.array(dtype=wp.vec3), lagrange: wp.array(dtype=float),
    liquid_grid: wp.uint64, wall_grid: wp.uint64, rotor_grid: wp.uint64,
    wall: wp.array(dtype=wp.vec3), rotor: wp.array(dtype=wp.vec3),
    rotor_on: bool, h: float, density_scale: float, grad_scale: float,
    inv_density_volume: float, target: float,
):
    i = wp.tid()
    p = x[i]
    h2 = h*h
    rho = wp.float32(0.)
    grad = wp.vec3(0.)
    denom = wp.float32(0.)
    for j in wp.hash_grid_query(liquid_grid, p, h):
        r = p-x[j]
        rho += w_density(wp.dot(r,r),h2,density_scale)
        gij = inv_density_volume*w_gradient(r,h2,grad_scale)
        grad += gij
        denom += wp.dot(gij,gij)
    for j in wp.hash_grid_query(wall_grid, p, h):
        r = p-wall[j]
        rho += w_density(wp.dot(r,r),h2,density_scale)
        grad += inv_density_volume*w_gradient(r,h2,grad_scale)
    if rotor_on:
        for j in wp.hash_grid_query(rotor_grid, p, h):
            r = p-rotor[j]
            rho += w_density(wp.dot(r,r),h2,density_scale)
            grad += inv_density_volume*w_gradient(r,h2,grad_scale)
    c = wp.max(rho*inv_density_volume-target,0.)
    lagrange[i] = -c/(denom+wp.dot(grad,grad)+.01/(h*h))


@wp.func
def cylinder_offset(p: wp.vec3, r: float, lo: float, hi: float, buffer: float):
    xy = wp.vec3(p[0],p[1],0.)
    radius = wp.length(xy)
    side = r+buffer-radius
    bottom = p[2]-lo+buffer
    top = hi+buffer-p[2]
    shift = wp.vec3(0.)
    if side > 0. and bottom > 0. and top > 0.:
        if side < wp.min(bottom,top):
            direction = wp.vec3(1.,0.,0.)
            if radius>1.e-7:
                direction = xy/radius
            shift = side*direction
        elif bottom < top:
            shift = wp.vec3(0.,0.,-bottom)
        else:
            shift = wp.vec3(0.,0.,top)
    return shift


@wp.kernel
def correction(
    x: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3),
    lagrange: wp.array(dtype=float),
    liquid_grid: wp.uint64, wall_grid: wp.uint64, rotor_grid: wp.uint64,
    wall: wp.array(dtype=wp.vec3), rotor: wp.array(dtype=wp.vec3),
    pose: wp.transform, rotor_on: bool, h: float, grad_scale: float,
    volume: float, mass_dt: float, buffer: float, max_delta: float,
    reaction: wp.array(dtype=wp.spatial_vector),
):
    i = wp.tid()
    p = x[i]
    h2 = h*h
    delta = wp.vec3(0.)
    l = lagrange[i]
    for j in wp.hash_grid_query(liquid_grid,p,h):
        delta += (l+lagrange[j])*w_gradient(p-x[j],h2,grad_scale)
    for j in wp.hash_grid_query(wall_grid,p,h):
        delta += l*w_gradient(p-wall[j],h2,grad_scale)
    rotor_delta = wp.vec3(0.)
    if rotor_on:
        for j in wp.hash_grid_query(rotor_grid,p,h):
            rotor_delta += l*w_gradient(p-rotor[j],h2,grad_scale)
    delta = volume*(delta+rotor_delta)
    scale = wp.min(1.,max_delta/wp.max(wp.length(delta),1.e-10))
    q = p+scale*delta
    if q[2] < .125:
        q[2] = wp.max(q[2],.0042+buffer)
        rxy = wp.length(wp.vec2(q[0],q[1]))
        limit = inner_radius(q[2])-buffer
        if rxy > limit:
            q[0] = q[0]*limit/rxy
            q[1] = q[1]*limit/rxy
    if rotor_on:
        inv = wp.transform_inverse(pose)
        local = wp.transform_point(inv,q)
        offset = cylinder_offset(local,.005125,-.1128,-.05885,buffer)
        local = local+offset
        small = cylinder_offset(local,.0016,-.115,0.,buffer)
        projection = wp.transform_vector(pose,offset+small)
        q += projection
        # The circular surface's pressure cannot exert axial spin torque.
        # Centred smooth normals keep the pressure term independent of the
        # discrete ghost layout; viscous torque is collected in transport().
        pressure = -mass_dt*(scale*volume*rotor_delta+projection)
        torque = wp.cross(q-wp.transform_get_translation(pose),pressure)
        axis = wp.transform_vector(pose,wp.vec3(0.,0.,1.))
        torque -= wp.dot(torque,axis)*axis
        if wp.length_sq(pressure)>0.:
            wp.atomic_add(reaction,0,wp.spatial_vector(pressure,torque))
    out[i] = q


@wp.kernel
def commit(
    q: wp.array(dtype=wp.vec3), x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3), inv_dt: float,
):
    i = wp.tid()
    v[i] = inv_dt*(q[i]-x[i])
    x[i] = q[i]


@wp.func
def annular_weight(p: wp.vec3, radius: float, half_width: float):
    r = wp.sqrt(p[0]*p[0]+p[1]*p[1])
    return wp.max(0.,1.-wp.abs(r-radius)/half_width)


@wp.kernel
def sample_annular_spin(
    x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
    inv: wp.transform, linear: wp.vec3,
    lo: float, dz: float, slices: int, radius: float, half_width: float,
    samples: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    p = wp.transform_point(inv,x[i])
    b = wp.int32(wp.floor((p[2]-lo)/dz))
    if b>=0 and b<slices:
        weight = annular_weight(p,radius,half_width)
        if weight>0.:
            r2 = p[0]*p[0]+p[1]*p[1]
            u = wp.transform_vector(inv,v[i]-linear)
            angular = (p[0]*u[1]-p[1]*u[0])/r2
            wp.atomic_add(samples,b,wp.vec3(weight*angular,weight,weight*r2))


@wp.kernel
def exchange_annular_angular_momentum(
    x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
    tr: wp.transform, lo: float, hi: float, radius: float, half_width: float,
    angular_speed_increment: float,
):
    i = wp.tid()
    p = wp.transform_point(wp.transform_inverse(tr),x[i])
    if p[2]>=lo and p[2]<hi:
        w = annular_weight(p,radius,half_width)
        tangent = wp.vec3(-p[1],p[0],0.)
        v[i] += wp.transform_vector(tr,w*angular_speed_increment*tangent)


def lattice(lo, hi, spacing):
    coords = [np.arange(a+.5*spacing,b,spacing,dtype=np.float32) for a,b in zip(lo,hi)]
    return np.stack(np.meshgrid(*coords,indexing="ij"),axis=-1).reshape(-1,3)


def radii_at(z):
    return np.interp(z,[.0042,.0055,.007,.010,.115,.1243],
                     [.037,.0405,.0419,BEAKER_INNER_RADIUS,BEAKER_INNER_RADIUS,.0436])


def solid_samples(spacing,h):
    outer = BEAKER_INNER_RADIUS+3.*spacing
    q = lattice((-outer,-outer,BEAKER_FLOOR-3.*spacing),(outer,outer,BEAKER_HEIGHT),spacing)
    dist = np.hypot(q[:,0],q[:,1])
    r = radii_at(q[:,2])
    wall = q[(dist<r+h+spacing) & ((q[:,2]<BEAKER_FLOOR) | (dist>=r))]
    # Layered rings also sample the narrow upper stem and the wetted end faces.
    start = np.array([0.,0.,-ROTOR_LENGTH])
    end = np.array([0.,0.,0.])
    sections = ((start[2],MEASURING_BOTTOM,.0016),(MEASURING_BOTTOM,MEASURING_TOP,MEASURING_RADIUS),
                (MEASURING_TOP,end[2],.0016))
    rotor = []
    boundary = []
    for lo,hi,radius in sections:
        dz = (hi-lo)/max(1,round((hi-lo)/spacing))
        for z in np.arange(lo+.5*dz,hi,dz):
            ring_count = max(1,round(radius/spacing))
            for rr in np.arange(.5,ring_count+.5)*radius/ring_count:
                n = max(1,round(math.tau*rr/spacing))
                d = math.tau*np.arange(n)/n
                directions=np.column_stack((np.cos(d),np.sin(d),np.zeros(n)))
                points=rr*directions+np.array([0.,0.,z])
                rotor.extend(points)
                top_distance=hi-z if hi!=MEASURING_BOTTOM else math.inf
                bottom_distance=z-lo if lo!=MEASURING_TOP else math.inf
                if min(top_distance,bottom_distance)<radius-rr:
                    boundary.extend(np.column_stack((points[:,:2],np.full(n,hi if top_distance<bottom_distance else lo))))
                else:
                    boundary.extend(radius*directions+np.array([0.,0.,z]))

    return tuple(np.asarray(points,dtype=np.float32) for points in (wall,rotor,boundary))


class CupLiquid:
    def __init__(self, material, volume_ml, cfg, device, seed):
        self.material = material
        self.volume_m3 = volume_ml*1.e-6
        self.dt = 1. / cfg["frequency_hz"]
        self.dx = cfg["particle_spacing_m"]
        self.h = self.dx*cfg["support_in_spacings"]
        self.iterations = cfg["pressure_iterations"]
        self.support_floor = cfg.get("hydrostatic_support_floor", .50)
        self.device = wp.get_device(device)
        self.plane = fill_height(volume_ml)
        r = BEAKER_INNER_RADIUS
        q = lattice((-r,-r,BEAKER_FLOOR),(r,r,self.plane),self.dx)
        rng = np.random.default_rng(seed)
        q += rng.uniform(-.027,.027,q.shape).astype(np.float32)*self.dx
        q = q[np.hypot(q[:,0],q[:,1]) < radii_at(q[:,2])-.19*self.dx]
        self.count = len(q)
        self.volume_per_particle = self.volume_m3/self.count
        self.mass = self.volume_per_particle*material.density_kg_m3
        self.positions = wp.array(q,dtype=wp.vec3,device=self.device)
        self.velocity = wp.zeros(self.count,dtype=wp.vec3,device=self.device)
        self.work = [wp.empty_like(self.positions) for _ in range(2)]
        self.lagrange = wp.zeros(self.count,dtype=float,device=self.device)
        wall,spindle,boundary = solid_samples(self.dx,self.h)
        self.wall = wp.array(wall,dtype=wp.vec3,device=self.device)
        self.spindle = wp.array(spindle,dtype=wp.vec3,device=self.device)
        self.spindle_boundary = wp.array(boundary,dtype=wp.vec3,device=self.device)
        self.solid = wp.empty_like(self.spindle)
        self.solid_velocity = wp.empty_like(self.spindle)
        self.grid, self.wall_grid, self.rotor_grid = [wp.HashGrid(48,48,64,device=self.device) for _ in range(3)]
        self.grid.reserve(self.count)
        self.wall_grid.build(self.wall,self.h)
        self.rotor_grid.reserve(len(spindle))
        self.pressure_impulse = wp.zeros(1,dtype=wp.spatial_vector,device=self.device)
        self.viscous_impulse = wp.zeros_like(self.pressure_impulse)
        self.density_scale = 315./(64.*math.pi*self.h**9)
        self.grad_scale = -6.*self.density_scale
        self.visc_grad_scale = 8./(math.pi*self.h**5)
        self.steps = 0
        self.last_wrench = np.zeros((2,6))
        # The gap beside the measured cylinder is only about two particle
        # spacings. Match laminar Couette shear to the resolved liquid velocity
        # on a wider annulus, while keeping the remaining SPH force components.
        self.spin_sections = 12
        self.spin_spacing = (MEASURING_TOP-MEASURING_BOTTOM)/self.spin_sections
        self.spin_probe_radius = MEASURING_RADIUS+4.*self.dx
        self.spin_probe_half_width = 1.40*self.dx
        self.spin_samples = wp.zeros(self.spin_sections,dtype=wp.vec3,device=self.device)
        self.spin_section_weight = math.tau*self.spin_probe_radius*self.spin_probe_half_width*self.spin_spacing/self.volume_per_particle

    def couple_spindle_spin(self,tr,linear,angular):
        """Close the unresolved angular shear using the measured annular flow."""
        self.spin_samples.zero_()
        axis = np.asarray(wp.transform_vector(tr,wp.vec3(0.,0.,1.)),dtype=float)
        wp.launch(sample_annular_spin,self.count,inputs=[
            self.positions,self.velocity,wp.transform_inverse(tr),wp.vec3(*linear),
            MEASURING_BOTTOM,self.spin_spacing,self.spin_sections,self.spin_probe_radius,
            self.spin_probe_half_width,self.spin_samples,
        ],device=self.device)
        resolved = self.spin_samples.numpy().astype(float)
        angular_momentum_weight = float(resolved[:,2].sum())
        if angular_momentum_weight<=1.e-8:
            return
        omega = float(np.dot(angular,axis))
        relative = omega-np.divide(resolved[:,0],resolved[:,1],out=np.zeros(self.spin_sections),
                                   where=resolved[:,1]>0.)
        wetted = np.minimum(resolved[:,1]/self.spin_section_weight,1.)
        mu = self.material.viscosity_pa_s
        resistance = (4.*math.pi*mu*MEASURING_RADIUS**2*self.spin_spacing/
                      (1.-(MEASURING_RADIUS/self.spin_probe_radius)**2))
        reaction = -resistance*float(np.dot(wetted,relative))
        extra = reaction-float(np.dot(self.last_wrench[1,3:],axis))
        increment = -extra*self.dt/(self.mass*angular_momentum_weight)
        wp.launch(exchange_annular_angular_momentum,self.count,inputs=[
            self.positions,self.velocity,tr,MEASURING_BOTTOM,MEASURING_TOP,self.spin_probe_radius,
            self.spin_probe_half_width,increment,
        ],device=self.device)
        self.last_wrench[1,3:] += extra*axis

    def step(self, pose, velocity, gravity=(0.,0.,-GRAVITY), collect=True,
             cup_angular=(0.,0.,0.), cup_euler=(0.,0.,0.)):
        pos = wp.vec3(*map(float,pose[:3]))
        tr = wp.transform(pos,wp.quat(*map(float,pose[3:])))
        origin = np.asarray(pose[:3])
        rotor_on = origin[2] < self.plane + ROTOR_LENGTH + self.h and np.linalg.norm(origin[:2]) < .067
        if rotor_on:
            wp.launch(transform_ghosts,len(self.spindle),
                      inputs=[self.spindle,self.spindle_boundary,self.solid,self.solid_velocity,tr,
                              wp.vec3(*map(float,velocity[:3])),wp.vec3(*map(float,velocity[3:]))],device=self.device)
            self.rotor_grid.build(self.solid,self.h)
        self.pressure_impulse.zero_()
        self.viscous_impulse.zero_()
        self.grid.build(self.positions,self.h)
        wp.launch(transport,self.count,inputs=[
            self.positions,self.velocity,self.work[0],self.grid.id,self.wall_grid.id,self.rotor_grid.id,
            self.wall,self.solid,self.solid_velocity,pos,wp.vec3(*cup_angular),wp.vec3(*cup_euler),
            rotor_on,wp.vec3(*gravity),self.h,self.visc_grad_scale,self.grad_scale,self.plane,self.support_floor,self.volume_per_particle,
            self.mass,self.material.viscosity_pa_s/self.material.density_kg_m3,self.dt,self.viscous_impulse,
        ],device=self.device)
        q,extra = self.work
        for _ in range(self.iterations):
            self.grid.build(q,self.h)
            wp.launch(density_constraint,self.count,inputs=[
                q,self.lagrange,self.grid.id,self.wall_grid.id,self.rotor_grid.id,self.wall,self.solid,
                rotor_on,self.h,self.density_scale,self.grad_scale,self.volume_per_particle,1.01,
            ],device=self.device)
            wp.launch(correction,self.count,inputs=[
                q,extra,self.lagrange,self.grid.id,self.wall_grid.id,self.rotor_grid.id,self.wall,self.solid,
                tr,rotor_on,self.h,self.grad_scale,self.volume_per_particle,self.mass/self.dt,
                .22*self.dx,.22*self.dx,self.pressure_impulse,
            ],device=self.device)
            q,extra = extra,q
        wp.launch(commit,self.count,inputs=[q,self.positions,self.velocity,1./self.dt],device=self.device)
        self.steps += 1
        if rotor_on and collect:
            self.last_wrench[0] = self.pressure_impulse.numpy()[0]/self.dt
            self.last_wrench[1] = self.viscous_impulse.numpy()[0]/self.dt
            self.couple_spindle_spin(tr,velocity[:3],velocity[3:])
            if not np.isfinite(self.last_wrench).all():
                raise RuntimeError("Free-surface particle solve produced a non-finite spindle wrench.")
        else:
            self.last_wrench.fill(0.)
        return self.last_wrench.sum(axis=0)

    def positions_m(self):
        return self.positions.numpy()

