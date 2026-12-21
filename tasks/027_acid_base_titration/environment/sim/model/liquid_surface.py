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
        # Profile geometry is fixed for this lifecycle. Cache only exact full-
        # interval quadrature contributions, separately for each requested order.
        self._full_interval_quadrature={}
        # USD float3 calibration and decimal task capacities can differ by a
        # float32 rounding unit. This is only a rendering boundary tolerance.
        self.capacity_rounding_ml=2*float(np.spacing(np.float32(self.capacity_ml)))

    @staticmethod
    def unit(normal):
        n=np.asarray(normal,dtype=float)
        if n.shape!=(3,) or not np.isfinite(n).all() or np.linalg.norm(n)<1e-12:
            raise ValueError('Invalid free-surface normal')
        return n/np.linalg.norm(n)

    def upright_volume(self, height):
        length=np.clip(float(height)-self.z0,0,self.dz)
        integral=self.r0**2*length+self.r0*self.slope*length**2+self.slope**2*length**3/3
        return float(np.sum(np.pi*integral*1e6*self.scale))

    def _tilted_volume_dense(self, normal, height, order=24):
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

    def _full_interval_volume(self, order):
        cached=self._full_interval_quadrature.get(order)
        if cached is None:
            x,w=_quadrature(order)
            z=(self.z0[:,None]+self.z1[:,None])/2+(self.z1-self.z0)[:,None]*x[None,:]/2
            r=self.r0[:,None]+self.slope[:,None]*(z-self.z0[:,None])
            # Same arithmetic and reduction as the dense integrator at q=1.
            areas=np.pi*r*r*np.ones_like(r)*self.scale[:,None]
            cached=np.sum(areas*w,axis=1)*(self.z1-self.z0)/2
            self._full_interval_quadrature[order]=cached
        return cached

    def _tilted_volume(self, normal, height, order=24):
        # Sparse bookkeeping costs more than it saves for small profiles. This
        # changes work only, not calibration, quadrature, solve count or physics.
        if len(self.z0)<64:
            return self._tilted_volume_dense(normal,height,order)
        # Preserve quadrature-order validation even when every interval is dry.
        x,w=_quadrature(order)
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
        upper=np.maximum(nz*self.z0+horizontal*self.r0,nz*self.z1+horizontal*self.r1)
        lower=np.minimum(nz*self.z0-horizontal*self.r0,nz*self.z1-horizontal*self.r1)
        # Do not optimize uncertain near-tangent intervals. A conservative
        # roundoff margin sends them through the unchanged dense expression.
        margin=64*np.finfo(float).eps*(abs(height)+np.maximum(np.abs(upper),np.abs(lower)))
        full=((hi>lo)&(lo==self.z0[segment])&(hi==self.z1[segment])
              &(height>upper[segment]+margin[segment]))
        empty=height<lower[segment]-margin[segment]
        active=(hi>lo)&~full&~empty
        # Keep the original reduction layout, including its zero slots. Merely
        # summing a compacted list can change floating-point pairwise reduction.
        values=np.zeros_like(lo)
        if np.any(full):values[full]=self._full_interval_volume(order)[segment[full]]
        if np.any(active):
            a,b,seg=lo[active],hi[active],segment[active]
            z=(a[:,None]+b[:,None])/2+(b-a)[:,None]*x[None,:]/2
            r=self.r0[seg,None]+self.slope[seg,None]*(z-self.z0[seg,None])
            q=np.divide(height-nz*z,horizontal*r,out=np.zeros_like(z),where=r>0)
            q=np.clip(q,-1,1)
            fraction=(np.arcsin(q)+np.pi/2+q*np.sqrt(np.maximum(0,1-q*q)))/np.pi
            areas=np.pi*r*r*fraction*self.scale[seg,None]
            values[active]=np.sum(areas*w,axis=1)*(b-a)/2
        return float(np.sum(values)*1e6)

    def volume_below(self, normal, height, order=24):
        n=self.unit(normal)
        if not np.isfinite(height):raise ValueError('Invalid plane height')
        if np.linalg.norm(n[:2])<1e-10:
            return self.upright_volume(height) if n[2]>0 else self.capacity_ml-self.upright_volume(-height)
        return self._tilted_volume(n,float(height),order)

    def surface_height(self, volume_ml, normal=(0.,0.,1.)):
        volume=float(volume_ml);n=self.unit(normal)
        if not np.isfinite(volume) or volume<0 or volume>self.capacity_ml+self.capacity_rounding_ml:
            raise ValueError('Volume outside calibrated cavity capacity')
        horizontal=np.linalg.norm(n[:2]);z=self.table[:,0];r=self.table[:,2]
        lo=float(np.min(n[2]*z-horizontal*r));hi=float(np.max(n[2]*z+horizontal*r))
        if volume==0:return lo
        if volume>=self.capacity_ml:return hi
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


def upright_liquid_mesh(profile, height):
    """Build a closed, smoothed visual surface within the calibrated upright cavity."""
    profile = np.asarray(profile, dtype=float)
    segments = 128
    depth = height - profile[0, 0]
    bottom = profile[0, 0] + min(0.0004, 0.1 * depth)
    rim = min(0.00055, 0.32 * (height - bottom))
    shoulder = height - rim
    heights = np.r_[bottom, profile[(profile[:, 0] > bottom) & (profile[:, 0] < shoulder), 0], shoulder]
    radii = np.interp(heights, profile[:, 0], profile[:, 1])
    radii -= np.minimum(0.00055, 0.05 * radii)
    # The side uses the cavity profile. Match it to a rounded lip with a
    # horizontal tangent at the unmodified free-surface plane.
    slopes = np.gradient(radii, heights)
    angle = np.linspace(0.0, np.pi / 2, 7)
    lip_radius = min(rim, 0.2 * radii[-1])
    lip_heights = shoulder + rim * np.sin(angle)
    lip_radii = radii[-1] - lip_radius * (1.0 - np.cos(angle))
    ring_heights = np.r_[heights[:-1], lip_heights]
    ring_radii = np.r_[radii[:-1], lip_radii]
    radial_normals = np.r_[np.ones(len(heights) - 1), rim * np.cos(angle)]
    vertical_normals = np.r_[-slopes[:-1], lip_radius * np.sin(angle)]

    theta = np.arange(segments) * (2.0 * np.pi / segments)
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    points = np.empty((len(ring_heights), segments, 3))
    points[..., :2] = ring_radii[:, None, None] * directions
    points[..., 2] = ring_heights[:, None]
    normals = np.empty_like(points)
    normals[..., :2] = radial_normals[:, None, None] * directions
    normals[..., 2] = vertical_normals[:, None]
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    normals = normals.reshape(-1, 3)

    current = np.arange((len(ring_heights) - 1) * segments).reshape(-1, segments)
    following = np.roll(current, -1, axis=1)
    quads = np.stack((current, following, following + segments, current + segments), axis=-1).reshape(-1, 4)
    top = np.arange(len(ring_heights) * segments - segments, len(ring_heights) * segments)
    floor = np.arange(segments - 1, -1, -1)
    counts = np.r_[np.full(len(quads), 4), segments, segments]
    indices = np.r_[quads.ravel(), top, floor]
    corner_normals = np.vstack((
        normals[quads.ravel()],
        np.tile((0.0, 0.0, 1.0), (segments, 1)),
        np.tile((0.0, 0.0, -1.0), (segments, 1)),
    ))
    return points.reshape(-1, 3), counts, indices, corner_normals

def indicator_puddle_mesh(volume_ml, cavity_floor):
    """Render a small, settled indicator puddle as an equal-volume spherical cap."""
    angle = np.deg2rad(27.0)
    slope = np.tan(angle / 2.0)
    radius = (6.0 * volume_ml * 1e-6 / (np.pi * slope * (3.0 + slope**2)))**(1.0 / 3.0)
    height = radius * slope
    sphere_radius = (radius**2 + height**2) / (2.0 * height)
    floor = cavity_floor + 0.00008
    segments, rings = 96, 12
    theta = np.arange(segments) * (2.0 * np.pi / segments)
    azimuth = np.column_stack((np.cos(theta), np.sin(theta)))
    polar = np.linspace(angle, 0.0, rings + 1)[:-1]
    normals = np.empty((rings, segments, 3))
    normals[..., :2] = np.sin(polar)[:, None, None] * azimuth
    normals[..., 2] = np.cos(polar)[:, None]
    points = normals * sphere_radius
    points[..., 2] += floor - sphere_radius * np.cos(angle)

    grid = np.arange(rings * segments).reshape(rings, segments)
    following = np.roll(grid, -1, axis=1)
    quads = np.stack((grid[:-1], following[:-1], following[1:], grid[1:]), axis=-1).ravel()
    tip = rings * segments
    triangles = np.column_stack((grid[-1], following[-1], np.full(segments, tip))).ravel()
    top_indices = np.r_[quads, triangles]
    indices = np.r_[top_indices, grid[0, ::-1]]
    counts = np.r_[np.full((rings - 1) * segments, 4), np.full(segments, 3), segments]
    points = np.vstack((points.reshape(-1, 3), [0.0, 0.0, floor + height]))
    normals = np.vstack((normals.reshape(-1, 3), [0.0, 0.0, 1.0]))
    corner_normals = np.vstack((normals[top_indices], np.tile((0.0, 0.0, -1.0), (segments, 1))))
    return points, counts, indices, corner_normals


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


def impact_ripple(cap, normal, flask_world, waves, depth):
    """Displace the free surface only, preserving its rim and enclosed volume."""
    rim = np.asarray(cap)
    center = rim.mean(axis=0)
    radii = np.linspace(0., 1., 9)[1:]
    rings = center + radii[:, None, None] * (rim - center)
    points = np.vstack((center, rings.reshape(-1, 3)))
    faces = []
    count = len(rim)
    for i in range(count):
        faces.append((0, 1 + i, 1 + (i + 1) % count))
    for ring in range(len(radii) - 1):
        for i in range(count):
            inner = 1 + ring * count
            j = (i + 1) % count
            a, b, c, d = inner + i, inner + j, inner + count + i, inner + count + j
            faces.extend(((c, d, b), (c, b, a)))
    triangles = np.asarray(faces)
    weight = np.linalg.norm(np.cross(points[triangles[:, 1]] - points[triangles[:, 0]],
                                      points[triangles[:, 2]] - points[triangles[:, 0]]), axis=1)
    world_xy = (points @ flask_world[:3, :3] + flask_world[3, :3])[:, :2]
    offset = np.zeros(len(points))
    for age, hit, amplitude in waves:
        distance = np.linalg.norm(world_xy - hit[:2], axis=1)
        front = (distance - .17 * age) / .006
        offset += amplitude * np.exp(-7. * age - .5 * front**2) * np.cos(2.6 * front)
    taper = np.r_[1., np.repeat((1. - radii**4)**2, count)]
    offset *= taper
    offset -= taper * (weight @ offset[triangles].mean(axis=1)) / (weight @ taper[triangles].mean(axis=1))
    limit = min(.00032, .15 * depth)
    offset *= min(1., limit / max(np.max(np.abs(offset)), 1e-12))
    displaced = points + offset[:, None] * normal
    return list(displaced[triangles])
