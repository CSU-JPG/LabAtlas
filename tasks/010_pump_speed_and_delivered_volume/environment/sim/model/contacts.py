"""Independent verification from measured robot, instrument, and process state."""
import numpy as np

from .robot import HANDS, ROBOT, PALMS
from .scene import CUPS


class Contacts:
    def __init__(self,dt):
        import omni.physx
        self.dt=dt
        self.events=[]
        self.cylinder_contacts=[]
        self.names={}
        self.subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.read)

    def read(self,headers,points):
        from pxr import PhysicsSchemaTools
        def resolve(key):
            if key not in self.names:
                self.names[key]=str(PhysicsSchemaTools.intToSdfPath(key))
            return self.names[key]

        for header in headers:
            if not header.num_contact_data:
                continue
            actors=[resolve(header.actor0),resolve(header.actor1)]
            arms=[n for n in actors if n.startswith(ROBOT+"/")]
            button_case="/World/Pump/StartButton" in actors and not arms
            vessel_obstacle=any(p in CUPS for p in actors) and (
                any(p.startswith("/World/Plumbing/") for p in actors) or all(p in CUPS for p in actors))
            if (not arms and not button_case and not vessel_obstacle) or (len(arms)==2 and arms[0].split("/")[3]==arms[1].split("/")[3]):
                continue
            rows=points[header.contact_data_offset:header.contact_data_offset+header.num_contact_data]
            impulse=0.
            for row in rows:
                nx,ny,nz=row.normal
                ix,iy,iz=row.impulse
                impulse+=abs(nx*ix+ny*iy+nz*iz)
            force=impulse/self.dt
            if force>=.025:
                self.events.append((actors+[resolve(header.collider0),resolve(header.collider1)],force))
                if arms and any(actor in CUPS for actor in actors):
                    cup=next(actor for actor in actors if actor in CUPS)
                    self.cylinder_contacts.append((cup,arms[0],force,
                                               np.mean([tuple(row.position) for row in rows],axis=0).tolist()))

    def force(self,first,second):
        return sum(f for pair,f in self.events
                   if any(first in n for n in pair) and any(second in n for n in pair))

    def close(self):
        self.subscription=None
