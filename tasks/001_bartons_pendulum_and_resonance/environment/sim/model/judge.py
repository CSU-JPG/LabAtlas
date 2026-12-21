"""Validate the apparatus through physical contact and geometry measurements."""
from collections import defaultdict, deque
from math import degrees, radians, sin

import numpy as np
from pxr import PhysicsSchemaTools

from .apparatus import PATH


class ContactReadback:
    def __init__(self,dt,worktop):
        import omni.physx

        self.dt=dt
        self.worktop=worktop
        self.names={}
        self.contacts=defaultdict(float)
        self.callback=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.read)

    def read(self,heads,data):
        for event in heads:
            if not event.num_contact_data:
                continue
            ids=(event.actor0,event.actor1,event.collider0,event.collider1)
            for item in ids:
                if item not in self.names:
                    self.names[item]=str(PhysicsSchemaTools.intToSdfPath(item))
            paths=tuple(self.names[item] for item in ids)
            if not any(p.startswith((PATH+"/",self.worktop)) for p in paths):
                continue
            force=sum(abs(np.dot(data[j].impulse,data[j].normal))
                      for j in range(event.contact_data_offset,event.contact_data_offset+event.num_contact_data))/self.dt
            self.contacts[paths]+=force

    def object_load(self,name,digit=None):
        return sum(force for paths,force in self.contacts.items()
                   if any(p==PATH+"/"+name for p in paths) and
                   any(("/Marvin/" in p and (not digit or digit in p)) for p in paths))

    def marker_support(self,name):
        holder=f"{PATH}/Frame/{name}Dock/"
        marker=f"{PATH}/{name}/"
        rails=(holder+"FrontRailCollider",holder+"RearRailCollider")
        return sum(force for paths,force in self.contacts.items()
                   if ((holder+"SeatPadCollider" in paths and marker+"TongueCollider" in paths) or
                       (marker+"ShoulderCollider" in paths and any(rail in paths for rail in rails))))



