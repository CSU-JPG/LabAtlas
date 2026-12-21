"""Geometric quasi-static water sections and actual triangle/plane displacement.
Cavity volume comes from final vessel calibration tables; no task phases or scores.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation

def rotation(q):return Rotation.from_quat(np.roll(np.asarray(q,float),-1))
def circular_fraction(x):
    x=np.asarray(x,float);c=np.clip(x,-1,1);f=(np.arcsin(c)+c*np.sqrt(np.maximum(0,1-c*c))+math.pi/2)/math.pi
    return np.where(x<=-1,0,np.where(x>=1,1,f))
def fraction_primitive(x):
    x=np.asarray(x,float);c=np.clip(x,-1,1);g=c*circular_fraction(c)+2/(3*math.pi)*np.maximum(0,1-c*c)**1.5
    return np.where(x<=-1,0,np.where(x>=1,x,g))

class Cavity:
    def __init__(self,info):
        self.info=info;table=np.asarray(info['level_volume_table'],float);self.z0=table[:-1,0];self.z1=table[1:,0];self.area=np.diff(table[:,1])*1e-6/np.diff(table[:,0]);self.r=np.sqrt(self.area/math.pi);self.capacity=float(table[-1,1]);self.table=table;self.floor=float(table[0,0]);self.rim=float(info['rim_z_m']);self.mouth_radius=float(table[-1,2]);self.mid=(self.z0+self.z1)/2
        points=[[self.mouth_radius*math.cos(a),self.mouth_radius*math.sin(a),self.rim] for a in np.linspace(0,2*math.pi,96,endpoint=False)]
        self.outlet_local=np.asarray(info['outlet_local_m'],float);points.append(self.outlet_local.tolist());self.lip=np.array(points)
        self.local_mesh=self._mesh(table)
    def volume_below(self,h,p,R):
        c=float(R[2,2]);s=math.sqrt(max(0.,1-c*c));dz=self.z1-self.z0
        if s<1e-7:
            lo=np.minimum(p[2]+c*self.z0,p[2]+c*self.z1);return float(np.sum(self.area*np.clip((h-lo)/max(abs(c),1e-8),0,dz)))*1e6
        a=self.r*s
        if abs(c)<1e-7:v=dz*circular_fraction((h-p[2])/a)
        else:v=a/c*(fraction_primitive((h-p[2]-c*self.z0)/a)-fraction_primitive((h-p[2]-c*self.z1)/a))
        return float(np.sum(self.area*v))*1e6
    def plane(self,ml,p,R):
        if ml<=0:return float(min((self.lip@R.T+p)[:,2].min(),p[2]+R[2,2]*self.floor)-.001)
        if R[2,2]>1-1e-10:return float(p[2]+np.interp(ml,self.table[:,1],self.table[:,0]))
        if R[2,2]<-1+1e-10:return float(p[2]-np.interp(self.capacity-ml,self.table[:,1],self.table[:,0]))
        zz=(self.lip@R.T+p)[:,2];floor=p[2]+R[2,2]*self.floor;lo=min(floor,zz.min())-self.mouth_radius;hi=max(floor,zz.max())+self.mouth_radius
        for _ in range(25):
            mid=(lo+hi)/2
            if self.volume_below(mid,p,R)<ml:lo=mid
            else:hi=mid
        return (lo+hi)/2
    def lip_world(self,p,R):
        points=self.lip@R.T+p;i=np.argmin(points[:,2]);return points[i]
    def centroid(self,h,p,R):
        # Gaussian disk sections give the horizontal partial-fill centroid.
        gx,gw=np.polynomial.legendre.leggauss(6);z=self.mid[:,None]+(self.z1-self.z0)[:,None]*gx/2;weight=self.area[:,None]*(self.z1-self.z0)[:,None]*gw/2
        k=R[2,:2];s=float(np.linalg.norm(k));dz=h-p[2]-R[2,2]*z
        if s<1e-7:
            high=(h-p[2])/R[2,2];a=np.clip(high-self.z0,0,self.z1-self.z0) if R[2,2]>0 else np.clip(self.z1-high,0,self.z1-self.z0);mean_z=self.z0+a/2 if R[2,2]>0 else self.z1-a/2;mass=self.area*a;return np.array([0,0,float(np.sum(mass*mean_z)/max(mass.sum(),1e-15))])
        x=dz/(self.r[:,None]*s);f=circular_fraction(x);moment=-2*self.r[:,None]/(3*math.pi)*np.maximum(0,1-np.clip(x,-1,1)**2)**1.5;vol=float(np.sum(weight*f));xy=np.sum(weight*moment)/max(vol,1e-15)*k/s;zz=float(np.sum(weight*f*z)/max(vol,1e-15));return np.r_[xy,zz]
    def _mesh(self,table):
        # Continuous inner wall approximation from final level/radius samples.
        n=96;v=[]
        for z,ml,r in table:v.extend([[r*math.cos(2*math.pi*k/n),r*math.sin(2*math.pi*k/n),z] for k in range(n)])
        f=[]
        for j in range(len(table)-1):
            for k in range(n):
                a=j*n+k;b=j*n+(k+1)%n;c=(j+1)*n+(k+1)%n;d=(j+1)*n+k;f.extend([[a,b,c],[a,c,d]])
        bottom=len(v);v.append([0,0,table[0,0]]);top=len(v);v.append([0,0,table[-1,0]])
        for k in range(n):f.extend([[bottom,(k+1)%n,k],[top,(len(table)-1)*n+k,(len(table)-1)*n+(k+1)%n]])
        return np.asarray(v),np.asarray(f)

def clipped_triangles(vertices,faces,h,cap=False):
    """Clip oriented surface triangles at worldZ=h; optional convex cap for water."""
    tri=np.asarray(vertices)[faces];z=tri[:,:,2]-h;mask=z<=0;count=mask.sum(1);out=[tri[count==3]];intersections=[]
    for n in (1,2):
        subset=tri[count==n].copy();inside=mask[count==n]
        if not len(subset):continue
        first=np.argmax(inside if n==1 else ~inside,axis=1)
        if n==2:first=(first+1)%3
        subset=np.take_along_axis(subset,(first[:,None]+np.arange(3))[:,:,None]%3,axis=1);a,b,c=subset[:,0],subset[:,1],subset[:,2]
        if n==1:
            u=a+(b-a)*((h-a[:,2])/(b[:,2]-a[:,2]))[:,None];v=a+(c-a)*((h-a[:,2])/(c[:,2]-a[:,2]))[:,None];out.append(np.stack([a,u,v],axis=1));intersections.extend([u,v])
        else:
            u=b+(c-b)*((h-b[:,2])/(c[:,2]-b[:,2]))[:,None];v=a+(c-a)*((h-a[:,2])/(c[:,2]-a[:,2]))[:,None];out.extend([np.stack([a,b,u],axis=1),np.stack([a,u,v],axis=1)]);intersections.extend([u,v])
    result=np.concatenate(out) if any(len(x) for x in out) else np.zeros((0,3,3))
    if cap and intersections:
        pts=np.concatenate(intersections);pts=np.unique(np.round(pts,9),axis=0);center=pts.mean(0);pts=pts[np.argsort(np.arctan2(pts[:,1]-center[1],pts[:,0]-center[0]))];result=np.concatenate([result,np.stack([np.tile(center,(len(pts),1)),pts,np.roll(pts,-1,axis=0)],axis=1)])
    return result

def immersed_mesh_properties(meshes,p,R,h):
    volume=0.;moment=np.zeros(3);origin=np.array([p[0],p[1],h])
    for vertices,faces in meshes:
        points=vertices@R.T+p
        if points[:,2].min()>=h:continue
        tri=clipped_triangles(points,faces,h)-origin
        tetra=np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2]))/6
        volume+=float(tetra.sum());moment+=np.sum(tetra[:,None]*tri.sum(axis=1)/4,axis=0)
    if volume<=1e-15:return 0.,np.asarray(p,float)
    return volume*1e6,origin+moment/volume

def immersed_mesh_volume(meshes,p,R,h):return immersed_mesh_properties(meshes,p,R,h)[0]
