import numpy as np
from .apparatus import MIXER
from .robot import ROBOT
from .scene import DOSES, JARS

class Contacts:
    def __init__(self,dt):
        import omni.physx
        self.dt=dt
        self.events=[]
        self.dose_contacts=[]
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
            dose_collision=any(p in DOSES for p in actors) and any(
                p.startswith(MIXER+"/") or any(p.startswith(jar+"/") or p==jar for jar in JARS)
                for p in actors)
            jar_paddle=any(p in JARS for p in actors) and any(p.startswith(MIXER+"/Station_") for p in actors)
            if (not arms and not dose_collision and not jar_paddle) or (
                    len(arms)==2 and arms[0].split("/")[3]==arms[1].split("/")[3]):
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
                if arms and any(actor in DOSES for actor in actors):
                    cup=next(actor for actor in actors if actor in DOSES)
                    self.dose_contacts.append((cup,arms[0],force,
                                               np.mean([tuple(row.position) for row in rows],axis=0).tolist()))

    def force(self,first,second):
        return sum(f for pair,f in self.events
                   if any(first in n for n in pair) and any(second in n for n in pair))

    def close(self):
        self.subscription=None


