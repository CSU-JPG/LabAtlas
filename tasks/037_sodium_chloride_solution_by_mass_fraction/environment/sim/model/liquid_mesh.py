"""Render the approved rounded beaker water surface at the measured fill volume."""
import math

import numpy as np

SIDES = 128
ANGLE = np.arange(SIDES) * math.tau / SIDES
RING = np.column_stack((np.cos(ANGLE), np.sin(ANGLE)))
POLYGON_FACTOR = SIDES * math.sin(math.tau / SIDES) / math.tau
BOTTOM = np.array([[.03355,.00411],[.03420,.00455],[.03435,.00502]])
TOP = np.array([[.03435,-.00045],[.034335,.00026],[.03429,.00038],
                [.03421,.000415],[.03405,.00027],
                [.03435-.00115*.62,.000085],[.03320,0.]])
LOOP = np.arange(SIDES)
NEXT = (LOOP + 1) % SIDES
RINGS = len(BOTTOM) + len(TOP)
SIDE_CORNERS = np.concatenate([
    np.column_stack((n*SIDES+LOOP,n*SIDES+NEXT,(n+1)*SIDES+NEXT,(n+1)*SIDES+LOOP)).ravel()
    for n in range(RINGS-1)
])
COUNTS = [SIDES] + [4]*((RINGS-1)*SIDES) + [SIDES]
INDICES = np.concatenate((LOOP[::-1],SIDE_CORNERS,LOOP+(RINGS-1)*SIDES))


def _integral(profile):
    radius, z = profile.T
    r0, r1 = radius[:-1], radius[1:]
    return np.sum((r0*r0+r0*r1+r1*r1)*np.diff(z))*math.pi*POLYGON_FACTOR/3


def beaker_water(volume):
    profile=np.vstack((BOTTOM,TOP))
    profile[len(BOTTOM):,1]+=BOTTOM[-1,1]
    center = BOTTOM[-1,1] + (volume*1e-6-_integral(profile))/(math.pi*POLYGON_FACTOR*TOP[0,0]**2)
    if center < BOTTOM[-1,1]+.002:
        return None
    profile[len(BOTTOM):,1]+=center-BOTTOM[-1,1]
    x,y=(RING[None,:,:]*profile[:,0,None,None]).transpose(2,0,1)
    z=np.broadcast_to(profile[:,1,None],x.shape)
    points=np.stack((x,y,z),axis=-1).reshape(-1,3)
    segment=np.column_stack((np.diff(profile[:,1]),-np.diff(profile[:,0])))
    segment/=np.linalg.norm(segment,axis=1,keepdims=True)
    radial_normal=np.vstack((segment[0],segment[:-1]+segment[1:],[0.,1.]))
    radial_normal/=np.linalg.norm(radial_normal,axis=1,keepdims=True)
    nx,ny=(RING[None,:,:]*radial_normal[:,0,None,None]).transpose(2,0,1)
    nz=np.broadcast_to(radial_normal[:,1,None],nx.shape)
    smooth=np.stack((nx,ny,nz),axis=-1).reshape(-1,3)
    normals=np.vstack((np.tile((0,0,-1),(SIDES,1)),
                       smooth[SIDE_CORNERS], np.tile((0,0,1),(SIDES,1))))
    return points,normals
