"""Calibrated axisymmetric cavity volumes, independent of visual wall margins.

The authored cumulative-volume table is authoritative. Within each z segment,
volume follows the linear-radius frustum, scaled to that segment's calibrated
volume. Tilted surfaces integrate circular segment areas, not a polygon mesh.
This is a static gravity surface approximation, not CFD or meniscus simulation.
"""
import numpy as np
from functools import lru_cache

@lru_cache(maxsize=4)
def _quadrature(order):
    return np.polynomial.legendre.leggauss(order)

class CavityProfile:
    def __init__(self, table):
        self.table=np.array(table,dtype=float,copy=True)
        t=self.table
        if t.ndim!=2 or t.shape[1]!=3 or len(t)<2 or not np.isfinite(t).all():
            raise ValueError('Expected finite [height_m, cumulative_ml, radius_m] rows')
        if np.any(np.diff(t[:,0])<=0) or np.any(np.diff(t[:,1])<0) or np.any(t[:,2]<0) or abs(t[0,1])>1e-8:
            raise ValueError('Invalid monotonic cavity calibration')
        self.z0=t[:-1,0];self.z1=t[1:,0];self.r0=t[:-1,2];self.r1=t[1:,2]
        self.dz=self.z1-self.z0;self.dv=np.diff(t[:,1]);self.slope=(self.r1-self.r0)/self.dz
        geometric=np.pi*self.dz*(self.r0**2+self.r0*self.r1+self.r1**2)/3*1e6
        if np.any((geometric<=0)&(self.dv>0)):raise ValueError('Positive volume in a zero-radius interval')
        self.scale=np.divide(self.dv,geometric,out=np.zeros_like(self.dv),where=geometric>0)
        self.capacity_ml=float(t[-1,1])
        # USD float3 calibration and decimal task capacities can differ by a
        # float32 rounding unit. This is only a rendering boundary tolerance.
        self.capacity_rounding_ml=2*float(np.spacing(np.float32(self.capacity_ml)))

    @staticmethod
    def unit(normal):
        n=np.asarray(normal,dtype=float)
        if n.shape!=(3,) or not np.isfinite(n).all() or np.linalg.norm(n)<1e-12:
            raise ValueError('Invalid free-surface normal')
        n=n/np.linalg.norm(n)
        # Float32 pose noise below 0.1 microradian has no resolved surface tilt.
        if np.linalg.norm(n[:2])<1e-7:n=np.array([0.,0.,1. if n[2]>0 else -1.])
        return n

    def upright_volume(self, height):
        length=np.clip(float(height)-self.z0,0,self.dz)
        integral=self.r0**2*length+self.r0*self.slope*length**2+self.slope**2*length**3/3
        return float(np.sum(np.pi*integral*1e6*self.scale))

    def _tilted_volume(self, normal, height, order=24):
        # Split at both plane/circle tangencies so quadrature never crosses a
        # hidden discontinuity. Each remaining interval has smooth area fraction.
        horizontal=float(np.linalg.norm(normal[:2]));nz=float(normal[2])
        cuts=[self.z0,self.z1]
        intercept=self.r0-self.slope*self.z0
        for sign in (-1.,1.):
            denom=nz+sign*horizontal*self.slope
            crossing=np.divide(height-sign*horizontal*intercept,denom,
                               out=self.z0.copy(),where=np.abs(denom)>1e-14)
            cuts.append(np.clip(crossing,self.z0,self.z1))
        knots=np.sort(np.stack(cuts),axis=0)
        lo=knots[:-1].reshape(-1);hi=knots[1:].reshape(-1)
        segment=np.tile(np.arange(len(self.z0)),len(knots)-1)
        x,w=_quadrature(order)
        z=(lo[:,None]+hi[:,None])/2+(hi-lo)[:,None]*x[None,:]/2
        r=self.r0[segment,None]+self.slope[segment,None]*(z-self.z0[segment,None])
        q=np.divide(height-nz*z,horizontal*r,out=np.zeros_like(z),where=r>0)
        q=np.clip(q,-1,1)
        fraction=(np.arcsin(q)+np.pi/2+q*np.sqrt(np.maximum(0,1-q*q)))/np.pi
        areas=np.pi*r*r*fraction*self.scale[segment,None]
        return float(np.sum(np.sum(areas*w,axis=1)*(hi-lo)/2)*1e6)

    def volume_below(self, normal, height, order=24):
        n=self.unit(normal)
        if not np.isfinite(height):raise ValueError('Invalid plane height')
        if np.linalg.norm(n[:2])<1e-10:
            return self.upright_volume(height) if n[2]>0 else self.capacity_ml-self.upright_volume(-height)
        return self._tilted_volume(n,float(height),order)

    def submerged(self, point, normal, volume_ml):
        # Intersect the probe junction with the calibrated vessel cavity and
        # the same gravity-aligned surface used for rendering and mass.
        if volume_ml <= 0. or not self.table[0, 0] < point[2] < self.table[-1, 0]:
            return False
        radius = float(np.interp(point[2], self.table[:, 0], self.table[:, 2]))
        if np.linalg.norm(point[:2]) >= radius:
            return False
        n = self.unit(normal)
        return volume_ml > self.volume_below(n, float(n @ point))

    def lowest_open_rim(self, normal):
        n = self.unit(normal)
        horizontal = np.linalg.norm(n[:2])
        rim_z, _, rim_radius = self.table[-1]
        rim = np.array([0., 0., rim_z])
        if horizontal > 1e-10:
            rim[:2] = -n[:2] * (rim_radius / horizontal)
        return rim

    def open_flask_drain(self, volume_ml, normal):
        n = self.unit(normal)
        height = float(n @ self.lowest_open_rim(n))
        retained = self.volume_below(n, height)
        if volume_ml <= retained:
            return retained, 0.
        head = self.surface_height(min(volume_ml, self.capacity_ml), n) - height
        # Effective orifice approximation. The air/liquid exchange in the neck
        # is not resolved, so use a fraction of ideal gravity discharge.
        area = np.pi * self.table[-1, 2] ** 2
        rate_ml_s = 0.6 * area * np.sqrt(2 * 9.81 * max(0., head)) * 1e6
        return retained, float(rate_ml_s)

    def surface_height(self, volume_ml, normal=(0.,0.,1.)):
        volume=float(volume_ml);n=self.unit(normal)
        if not np.isfinite(volume) or volume<0 or volume>self.capacity_ml+self.capacity_rounding_ml:
            raise ValueError('Volume outside calibrated cavity capacity')
        horizontal=np.linalg.norm(n[:2]);z=self.table[:,0];r=self.table[:,2]
        lo=float(np.min(n[2]*z-horizontal*r));hi=float(np.max(n[2]*z+horizontal*r))
        if volume==0:return lo
        if volume>=self.capacity_ml:return hi
        if horizontal<1e-10:
            # Invert the calibrated linear-radius frustum analytically. The
            # factored volume form also avoids cancellation for near cylinders.
            upright=volume if n[2]>0 else self.capacity_ml-volume
            i=min(len(self.z0)-1,max(0,int(np.searchsorted(self.table[:,1],upright,side='right')-1)))
            geometric=(upright-self.table[i,1])*1e-6/self.scale[i]
            radius=float(np.cbrt(self.r0[i]**3+3*self.slope[i]*geometric/np.pi))
            denominator=np.pi*(self.r0[i]**2+self.r0[i]*radius+radius**2)
            height=self.z0[i]+(3*geometric/denominator if denominator>0 else 0.)
            return float(height if n[2]>0 else -height)
        for _ in range(40):
            mid=(lo+hi)/2
            if self.volume_below(n,mid)<volume:lo=mid
            else:hi=mid
        return (lo+hi)/2

    def upright_level(self, volume_ml):
        height=self.surface_height(volume_ml)
        return height,float(np.interp(height,self.table[:,0],self.table[:,2]))

    def visual_profile(self, radius_scale=.94):
        if not 0<radius_scale<=1:raise ValueError('Visual radius margin must be in (0,1]')
        p=self.table[:,[0,2]].copy();p[:,1]*=radius_scale
        # Retain all genuine radius breakpoints; discard only collinear samples.
        keep=[0]
        for i in range(1,len(p)-1):
            a=p[keep[-1]];b=p[i];c=p[i+1]
            expected=a[1]+(c[1]-a[1])*(b[0]-a[0])/(c[0]-a[0])
            if abs(b[1]-expected)>1e-9:keep.append(i)
        keep.append(len(p)-1)
        return p[keep]

def inset_render_points(profile, normal, height, segments=32, maximum_margin=.06):
    """Inset only render geometry, retaining nonzero tilted liquid near a wall.

    A fixed radial inset can remove the entire small-volume wedge. Bound the
    inset by a quarter of the physical liquid depth and place an angular vertex
    at the gravity-lowest azimuth. The clipping plane is never moved.
    """
    p=np.asarray(profile,float);n=CavityProfile.unit(normal)
    horizontal=float(np.linalg.norm(n[:2]));margin=float(maximum_margin)
    if not 0<=margin<1 or segments<8:raise ValueError('Invalid render discretization')
    if horizontal>1e-12 and np.max(p[:,1])>0:
        bottom=float(np.min(n[2]*p[:,0]-horizontal*p[:,1]))
        margin=min(margin,.25*max(0,float(height)-bottom)/(horizontal*np.max(p[:,1])))
        phase=float(np.arctan2(n[1],n[0]))+np.pi
    else:phase=0.
    angles=phase+np.arange(segments)*2*np.pi/segments
    radii=p[:,1,None]*(1-margin)
    points=np.stack([radii*np.cos(angles),radii*np.sin(angles),np.broadcast_to(p[:,0,None],radii.shape[:-1]+(segments,))],axis=-1)
    points=points.reshape(-1,3)
    # The calibrated inner floor is only ~0.1 micrometre above the glass
    # boundary. Coincident dielectric interfaces produce black RT2 refraction.
    # Keep a render-only clearance, bounded by the available liquid depth so
    # a shallow tilted wedge is not erased. Calibration and the free-surface
    # plane remain unchanged; this is not a change in physical inventory.
    floor=float(np.min(p[:,0]))
    available=max(0.,float(height)-float(np.min(points@n)))
    floor_clearance=min(.0004,.1*available)
    points[:,2]=np.maximum(points[:,2],floor+floor_clearance)
    return points,1-margin


def burette_inventory_reading(cavity, total_inventory_ml, zero_z, fifty_z,
                              ml_per_m, valve_below_inlet_volume_ml, upright=True, task_inventory_limit_ml=None):
    """Separate total model inventory, graduation reading and valve estimate."""
    level,_=cavity.upright_level(total_inventory_ml)
    nominal=(float(zero_z)-float(fifty_z))*float(ml_per_m)
    if nominal<=0 or valve_below_inlet_volume_ml<0:raise ValueError('Invalid burette calibration')
    reading=(float(zero_z)-level)*float(ml_per_m)
    tolerance=2*float(np.spacing(np.float32(nominal)))
    valid=bool(upright and -tolerance<=reading<=nominal+tolerance)
    return {'total_inventory_ml':float(total_inventory_ml),
            'cavity_capacity_ml':cavity.capacity_ml,
            'task_inventory_limit_ml':None if task_inventory_limit_ml is None else float(task_inventory_limit_ml),
            'calibrated_reading_ml':float(np.clip(reading,0,nominal)) if valid else None,
            'calibrated_reading_status':'valid' if valid else ('not_upright' if not upright else 'outside_graduated_range'),
            'graduated_range_ml':nominal,
            'zero_mark_inventory_ml':cavity.upright_volume(zero_z),
            'below_fifty_mark_inventory_ml':cavity.upright_volume(fifty_z),
            'valve_below_inlet_volume_ml':float(valve_below_inlet_volume_ml),
            'valve_volume_basis':'equivalent axial geometric estimate; not manufacturer dead-volume certification'}
