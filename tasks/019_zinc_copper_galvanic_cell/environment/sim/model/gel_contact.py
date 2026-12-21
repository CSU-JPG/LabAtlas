"""Intersect the exposed end disks of the agar core with the two actual solution volumes."""
import numpy as np

# Equal-area sectors on the 6.7 mm gel disk. The exposed face lies in local XY.
ang = 2*np.pi*(np.arange(32)+.5)/32
rad = .0067*np.sqrt((np.arange(8)+.5)/8)
xy = np.stack(np.broadcast_arrays(rad[:,None]*np.cos(ang),rad[:,None]*np.sin(ang)),axis=-1)
DISK = np.column_stack((xy.reshape(-1,2), np.zeros(8*32)))


def gel_wetting(origin, rotation, cups, bottom, surface, liquid_radius):
    faces, assignments = [], []
    for x in (-.025,.025):
        points=origin+rotation.apply(DISK+[x,0,0])
        in_height=(points[:,2]>bottom)&(points[:,2]<surface)
        fractions={name:float(np.mean(in_height & (np.linalg.norm(points[:,:2]-xy,axis=1)<liquid_radius)))
                   for name,xy in cups.items()}
        faces.append(fractions)
        wet=[name for name,fraction in fractions.items() if fraction>0]
        assignments.append(wet[0] if len(wet)==1 else None)
    return assignments,faces

