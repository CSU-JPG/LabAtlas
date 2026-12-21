"""Constant 0.9mm wire tube with changing helical pitch, SI units."""
import math

def helix_geometry(length,turns=16,samples_per_turn=32,sides=12,radius=0.015062241376848817,wire_radius=.00045):
    centers=[(0.,0.,0.),(radius,0.,-.005)]
    for i in range(turns*samples_per_turn+1):
        t=i/(turns*samples_per_turn);a=turns*2*math.pi*t
        centers.append((radius*math.cos(a),radius*math.sin(a),-.005-(length-.010)*t))
    centers.extend([(radius,0.,-length+.005),(0.,0.,-length)])
    centers=[c for i,c in enumerate(centers) if i==0 or sum((c[j]-centers[i-1][j])**2 for j in range(3))>1e-20]
    def unit(v):
        d=math.sqrt(sum(x*x for x in v));return tuple(x/d for x in v)
    def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
    vertices=[];normals=[];faces=[];previous=(0.,1.,0.)
    for i,c in enumerate(centers):
        p=centers[max(0,i-1)];q=centers[min(len(centers)-1,i+1)];tangent=unit(tuple(q[j]-p[j] for j in range(3)))
        dot=sum(previous[j]*tangent[j] for j in range(3));n=unit(tuple(previous[j]-dot*tangent[j] for j in range(3)));b=cross(tangent,n);previous=n
        for k in range(sides):
            a=2*math.pi*k/sides;v=tuple(math.cos(a)*n[j]+math.sin(a)*b[j] for j in range(3));vertices.append(tuple(c[j]+wire_radius*v[j] for j in range(3)));normals.append(v)
        if i:
            for k in range(sides):
                nxt=(k+1)%sides;faces.append(((i-1)*sides+k,(i-1)*sides+nxt,i*sides+nxt,i*sides+k))
    faces.extend([tuple(reversed(range(sides))),tuple((len(centers)-1)*sides+k for k in range(sides))])
    return vertices,faces,normals
