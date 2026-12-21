import math


class WashContactState:
    def __init__(self, bottle_path, arms, squeeze_force_n=3.0):
        self.bottle_path=bottle_path;self.arms=arms
        self.squeeze_force_n=float(squeeze_force_n)
        if not math.isfinite(self.squeeze_force_n) or self.squeeze_force_n<=0:
            raise ValueError('Positive finite squeeze threshold required')
        self.active={};self.impulses={}

    @staticmethod
    def under(path,root):return path==root or path.startswith(root+'/')

    def update(self,colliders,actors,event,normal_impulse_ns=0.):
        key=tuple(sorted(colliders))
        if event==1:
            self.active.pop(key,None);self.impulses.pop(key,None);return
        if event not in (0,2):raise ValueError('Unknown PhysX contact event')
        if not any(self.under(p,self.bottle_path) for p in actors):return
        self.active[key]=tuple(actors)
        impulse=float(normal_impulse_ns)
        if not math.isfinite(impulse) or impulse<0:raise ValueError('Invalid normal impulse')
        self.impulses[key]=self.impulses.get(key,0.)+impulse

    def is_squeeze_contact(self,key):
        prefix=self.bottle_path+'/Colliders/Body_Barrel_'
        return any(path.startswith(prefix) for path in key)

    def consume(self,dt):
        if not dt>0:raise ValueError('Positive physical timestep required')
        readings={}
        for side,arm in self.arms.items():
            forces=[];contacts=[];squeeze_forces=[];squeeze_contacts=[]
            groups = arm.get('contact_groups')
            if groups is None:
                groups = ([arm['left_finger']], [arm['right_finger']])
            for group in groups:
                keys=[key for key,actors in self.active.items()
                      if any(self.under(p,root) for p in actors for root in group)]
                contacts.append(bool(keys))
                forces.append(sum(self.impulses.get(key,0.) for key in keys)/dt)
                barrel_keys=[key for key in keys if self.is_squeeze_contact(key)]
                squeeze_contacts.append(bool(barrel_keys))
                squeeze_forces.append(sum(self.impulses.get(key,0.) for key in barrel_keys)/dt)
            readings[side]=dict(bilateral=all(contacts),normal_force_n=forces,threshold_n=self.squeeze_force_n,
                                squeeze_zone_bilateral=all(squeeze_contacts),
                                squeeze_zone_normal_force_n=squeeze_forces,
                                squeezing=all(squeeze_contacts) and min(squeeze_forces)>=self.squeeze_force_n)
        self.impulses.clear()
        return readings



class WashContactMonitor:
    def __init__(self,stage,metadata):
        import omni.physx
        self.state=WashContactState(metadata['objects']['WashBottle']['body'],metadata['robot']['arms'])
        self.error=None
        self.subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._contact)

    def _contact(self,headers,data):
        from pxr import PhysicsSchemaTools
        try:
            for header in headers:
                actors=[str(PhysicsSchemaTools.intToSdfPath(getattr(header,k))) for k in ('actor0','actor1')]
                if not any(self.state.under(p,self.state.bottle_path) for p in actors):continue
                colliders=[str(PhysicsSchemaTools.intToSdfPath(getattr(header,k))) for k in ('collider0','collider1')]
                impulse=0.
                for j in range(header.contact_data_offset,header.contact_data_offset+header.num_contact_data):
                    sample=data[j]
                    impulse+=abs(sum(float(sample.impulse[i])*float(sample.normal[i]) for i in range(3)))
                self.state.update(colliders,actors,int(header.type),impulse)
        except Exception as exc:self.error=repr(exc)

    def consume(self,dt):
        if self.error:raise RuntimeError('Wash-bottle contact readback failed: '+self.error)
        return self.state.consume(dt)

    def close(self):self.subscription=None

