"""Conservative, reduced iodine transport in a measured cylindrical liquid volume.

Finite-volume paired face fluxes follow the standard conservative convection /
diffusion construction (https://github.com/usnistgov/fipy). Cell inventories are
moles of iodine equivalent, not liquid volume. Binding is an excess-starch
pseudo-first-order approximation: it transfers free to complexed iodine without
creating iodine. Molecular D and binding are estimates, while the explicitly
separate impact / motion eddy terms are uncalibrated reduced convection, not CFD.
"""
import math
import numpy as np

DEFAULTS = {
    "radial_cells":12, "angular_cells":48, "vertical_cells":8,
    "molecular_free_m2_s":1.e-9, "molecular_bound_m2_s":5.e-11,
    "binding_rate_s_inv":8., "source_sigma_m":.0011,
    "impact_speed_m_s":.008, "impact_decay_s":.8, "impact_eddy_m2_s":3.e-7,
    "motion_accel_deadband_m_s2":.01, "motion_velocity_factor":.3,
    "motion_eddy_factor":.08, "maximum_flow_speed_m_s":.04,
    "blue_sensitivity_l_mol":30000., "amber_sensitivity_l_mol":5000.,
    "uniform_blue_rgb":[.08,.16,.36], "plume_blue_rgb":[.04,.18,.65], "uniform_amber_rgb":[.91,.78,.40],
    "plume_iso_fraction":.08, "plume_max_opacity":.40, "uniformity_cv_scale":.15,
}

class CylindricalTransport:
    def __init__(self,radius_m,floor_z_m,parameters=None):
        self.p={**DEFAULTS,**(parameters or {})}
        self.radius=float(radius_m);self.floor=float(floor_z_m)
        self.nr=int(self.p["radial_cells"]);self.nt=int(self.p["angular_cells"])
        self.nzmax=int(self.p["vertical_cells"]);self.nz=1
        self.dr=self.radius/self.nr;self.dtheta=2*math.pi/self.nt
        self.edges=np.linspace(0,self.radius,self.nr+1)
        ri,ro=self.edges[1:-1],self.edges[2:]
        self.radial=np.r_[0.,(2./3)*(ro**3-ri**3)/(ro**2-ri**2)]
        self.theta=(np.arange(self.nt)+.5)*self.dtheta
        self.xy=np.vstack([[0.,0.],np.c_[np.repeat(self.radial[1:],self.nt)*np.tile(np.cos(self.theta),self.nr-1),
                                                      np.repeat(self.radial[1:],self.nt)*np.tile(np.sin(self.theta),self.nr-1)]])
        self.area=np.r_[math.pi*self.dr**2,np.repeat(.5*self.dtheta*(ro**2-ri**2),self.nt)]
        self.nc=len(self.area);self.mass=np.zeros((self.nc,2))
        self.volume_ml=0.;self.depth=0.;self.added_mol=0.;self.impacts=[]
        self.speed=0.;self.eddy=0.;self._cache=None;self._geometry_depth=None

    def set_volume(self,volume_ml):
        self.volume_ml=max(0.,float(volume_ml))
        depth=self.volume_ml*1.e-6/(math.pi*self.radius**2)
        nz=max(1,min(self.nzmax,int(math.ceil(depth/.001))))
        if nz!=self.nz:
            # Overlap remapping of normalized-height control volumes is exactly
            # conservative. Filling expands the same material coordinate vertically.
            old=self.mass.reshape(self.nz,self.nc,2)
            lo=np.maximum(np.arange(nz)[:,None]/nz,np.arange(self.nz)[None,:]/self.nz)
            hi=np.minimum((np.arange(nz)[:,None]+1)/nz,(np.arange(self.nz)[None,:]+1)/self.nz)
            weights=np.maximum(0.,hi-lo)*self.nz
            self.mass=np.einsum("ko,ocs->kcs",weights,old).reshape(nz*self.nc,2)
            self.nz=nz;self._geometry_depth=None
        self.depth=depth;self._cache=None

    def _geometry(self):
        if self._geometry_depth==self.depth:return
        dz=max(self.depth,1.e-8)/self.nz
        self.vol=np.tile(self.area*dz,self.nz)
        a=[];b=[];g=[];kinds=[];ks=[];js=[];ts=[]
        for k in range(self.nz):
            for j in range(1,self.nr):
                t=np.arange(self.nt)
                aa=np.full(self.nt,k*self.nc,dtype=int) if j==1 else k*self.nc+1+(j-2)*self.nt+t
                bb=k*self.nc+1+(j-1)*self.nt+t
                a.extend(aa);b.extend(bb)
                g.extend(np.full(self.nt,self.edges[j]*self.dtheta*dz/(self.radial[j]-self.radial[j-1])))
                kinds.extend([0]*self.nt);ks.extend([k]*self.nt);js.extend([j]*self.nt);ts.extend(t)
            for j in range(1,self.nr):
                t=np.arange(self.nt);aa=k*self.nc+1+(j-1)*self.nt+t
                a.extend(aa);b.extend(k*self.nc+1+(j-1)*self.nt+(t+1)%self.nt)
                g.extend(np.full(self.nt,self.dr*dz/(2*self.radial[j]*math.sin(self.dtheta/2))))
                kinds.extend([1]*self.nt);ks.extend([k]*self.nt);js.extend([j]*self.nt);ts.extend(t)
        for k in range(self.nz-1):
            a.extend(k*self.nc+np.arange(self.nc));b.extend((k+1)*self.nc+np.arange(self.nc))
            g.extend(self.area/dz)
            kinds.extend([2]*self.nc);ks.extend([k+1]*self.nc)
            js.extend(np.r_[0,np.repeat(np.arange(1,self.nr),self.nt)])
            ts.extend(np.r_[0,np.tile(np.arange(self.nt),self.nr-1)])
        self.a=np.asarray(a,int);self.b=np.asarray(b,int);self.g=np.asarray(g)
        self.kind=np.asarray(kinds,int);self.k=np.asarray(ks,int)
        self.j=np.asarray(js,int);self.t=np.asarray(ts,int)
        self._geometry_depth=self.depth

    def seed(self,xyz_local,volume_ml,stock_mol_l,time_s):
        self._geometry()
        xyz=np.asarray(xyz_local,float)
        centers=np.c_[np.tile(self.xy,(self.nz,1)),
                      self.floor+np.repeat((np.arange(self.nz)+.5)*self.depth/self.nz,self.nc)]
        d2=np.sum((centers-xyz)**2,axis=1)
        # Subtract minimum exponent: even a landing infinitesimally outside the
        # discretized meniscus has a finite normalized, local conservative source.
        w=np.exp(-(d2-d2.min())/(2*self.p["source_sigma_m"]**2))*self.vol
        amount=float(volume_ml)*.001*float(stock_mol_l)
        self.mass[:,0]+=amount*w/w.sum();self.added_mol+=amount
        self.impacts.append((float(time_s),float(volume_ml)/.05,math.atan2(xyz[1],xyz[0])))
        self._cache=None

    def _flows(self,time_s,acceleration_local,omega_local):
        p=self.p;acc=np.asarray(acceleration_local,float);omega=np.asarray(omega_local,float)
        drive=max(0.,float(np.linalg.norm(acc[:2]))-p["motion_accel_deadband_m_s2"])
        self.speed=min(p["maximum_flow_speed_m_s"],
                       p["motion_velocity_factor"]*math.sqrt(self.radius*drive)+self.radius*float(np.linalg.norm(omega)))
        self.impacts=[event for event in self.impacts if time_s-event[0]<12*p["impact_decay_s"]]
        bursts=[(weight*math.exp(-max(0.,time_s-t)/p["impact_decay_s"]),theta) for t,weight,theta in self.impacts]
        impact=sum(w for w,_ in bursts)
        self.eddy=p["motion_eddy_factor"]*self.radius*self.speed+p["impact_eddy_m2_s"]*impact
        s=self.edges/self.radius;z=np.arange(self.nz+1)/self.nz
        radial=s**2*(1-s**2)**2;vertical=np.sin(math.pi*z)**2
        angular=np.zeros(self.nt)
        for weight,theta in bursts:
            angular-=.5*p["impact_speed_m_s"]*weight*(1+.6*np.cos(self.theta-theta))
        heading=math.atan2(acc[1],acc[0])
        angular+=.35*self.speed*np.cos(self.theta-heading)
        # Streamfunction face differences cancel exactly in each volume:
        # no incompressibility error, no wall/free-surface fluid flux.
        psi=self.radius**2*vertical[:,None,None]*radial[None,:,None]*angular[None,None,:]
        q=np.zeros(len(self.a));m=self.kind==0;k=self.k[m];j=self.j[m];t=self.t[m]
        q[m]=-self.dtheta*(psi[k+1,j,t]-psi[k,j,t])
        m=self.kind==1;k=self.k[m];j=self.j[m]
        q[m]=-omega[2]*self.radial[j]*(1-(self.radial[j]/self.radius)**2)*np.sin(math.pi*(k+.5)/self.nz)*self.dr*self.depth/self.nz
        m=(self.kind==2)&(self.j>0);k=self.k[m];j=self.j[m];t=self.t[m]
        q[m]=self.dtheta*(psi[k,j+1,t]-psi[k,j,t])
        m=(self.kind==2)&(self.j==0);k=self.k[m]
        q[m]=self.dtheta*psi[k,1,:].sum(axis=1)
        return q

    def advance(self,dt,time_s,volume_ml,starch_fraction,acceleration_local,omega_local):
        self.set_volume(volume_ml)
        if dt<=0 or self.added_mol<=0 or self.depth<=0:return
        self._geometry();q=self._flows(time_s,acceleration_local,omega_local)
        diffusivity=np.array([self.p["molecular_free_m2_s"],self.p["molecular_bound_m2_s"]])+self.eddy
        conduct=self.g*diffusivity.max()
        rate=(np.bincount(self.a,weights=np.maximum(q,0)+conduct,minlength=len(self.vol))+
              np.bincount(self.b,weights=np.maximum(-q,0)+conduct,minlength=len(self.vol)))/self.vol
        steps=max(1,int(math.ceil(dt*rate.max()/.8)));sub=dt/steps
        binding=math.exp(-self.p["binding_rate_s_inv"]*max(0.,min(1.,starch_fraction))*sub)
        for _ in range(steps):
            c=self.mass/self.vol[:,None]
            flux=q[:,None]*np.where(q[:,None]>=0,c[self.a],c[self.b])
            flux+=self.g[:,None]*diffusivity*(c[self.a]-c[self.b])
            for species in range(2):
                delta=sub*flux[:,species]
                self.mass[:,species]+=np.bincount(self.b,weights=delta,minlength=len(self.vol))-np.bincount(self.a,weights=delta,minlength=len(self.vol))
            bound=self.mass[:,0]*(1-binding)
            self.mass[:,0]-=bound;self.mass[:,1]+=bound
        self._cache=None

    def statistics(self):
        if self._cache is not None:return self._cache
        total=self.mass.sum(axis=0);volume=self.volume_ml*1.e-6
        if volume>0 and self.added_mol>0:
            self._geometry();c=self.mass.sum(axis=1)/self.vol
            mean=total.sum()/volume
            cv=float(math.sqrt(np.dot(self.vol,(c-mean)**2)/volume)/max(mean,1.e-30))
        else:cv=0.
        self._cache={"iodine_added_mol":self.added_mol,"free_iodine_mol":float(total[0]),
            "complexed_iodine_equivalent_mol":float(total[1]),"iodine_equivalent_mol":float(total.sum()),
            "iodine_equivalent_error_mol":float(total.sum()-self.added_mol),
            "concentration_cv":cv,"mixing_fraction":1/(1+cv**2) if self.added_mol>0 else 0.,
            "minimum_cell_mol":float(self.mass.min()),"effective_eddy_m2_s":self.eddy,"motion_flow_speed_m_s":self.speed,
            "radial_cells":self.nr,"angular_cells":self.nt,"vertical_cells":self.nz,"cell_count":len(self.mass),
            "radius_m":self.radius,"depth_m":self.depth,"volume_ml":self.volume_ml}
        return self._cache

    def sample(self,xyz_local):
        points=np.asarray(xyz_local,float);shape=points.shape[:-1];v=points.reshape(-1,3)
        if self.added_mol<=0 or self.depth<=0:return np.zeros(shape+(2,))
        self._geometry()
        radius=np.linalg.norm(v[:,:2],axis=1);rf=np.interp(radius,self.radial,np.arange(self.nr))
        j0=np.minimum(np.floor(rf).astype(int),self.nr-1);j1=np.minimum(j0+1,self.nr-1);wr=rf-j0
        tf=(np.arctan2(v[:,1],v[:,0])/self.dtheta-.5)%self.nt;t0=np.floor(tf).astype(int);t1=(t0+1)%self.nt;wt=tf-t0
        zf=np.clip((v[:,2]-self.floor)/self.depth*self.nz-.5,0,self.nz-1)
        k0=np.floor(zf).astype(int);k1=np.minimum(k0+1,self.nz-1);wz=zf-k0
        c=self.mass/self.vol[:,None];out=np.zeros((len(v),2))
        for j,wj in ((j0,1-wr),(j1,wr)):
            for t,wt0 in ((t0,1-wt),(t1,wt)):
                col=np.where(j==0,0,1+(j-1)*self.nt+t)
                out+=wj[:,None]*wt0[:,None]*((1-wz)[:,None]*c[k0*self.nc+col]+wz[:,None]*c[k1*self.nc+col])
        return out.reshape(shape+(2,))
