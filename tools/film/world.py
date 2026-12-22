"""Geometry + ground texture + embree scene for the picture (the propagation scene uses the same buildings)."""
import numpy as np, shapely
from shapely.geometry import box, Point, LineString, Polygon
from shapely.ops import unary_union
from PIL import Image, ImageDraw, ImageFilter
from city import B, RD, trees, lamps, ov, T, polys
from propagon.scene import triangulate
rng=np.random.default_rng(4)
G=420; PX=8   # ground texture: half-size m, px per m
HALF={'secondary':6.2,'primary':7,'trunk':7,'tertiary':5,'residential':4,'unclassified':3,'service':0}
roads=[(c,g,HALF[c]) for c,g in RD if HALF.get(c,0)>0]
road_u=unary_union([g.buffer(h,cap_style=2,join_style=1) for c,g,h in roads]).buffer(2,join_style=1).buffer(-2,join_style=1)
def ground():
    W=2*G*PX; im=Image.new('RGB',(W,W),(92,92,94)); d=ImageDraw.Draw(im)
    P=lambda c:[((p[0]+G)*PX,(G-p[1])*PX) for p in c]
    def fill(g,col):
        for q in polys(g):
            if q.is_empty: continue
            d.polygon(P(q.exterior.coords),fill=col)
    order={'park':(44,66,36),'garden':(40,62,34),'grass':(50,76,40),'meadow':(56,72,40),'flowerbed':(60,60,44),'pedestrian':(104,102,98),'pitch':(60,84,50)}
    for k in ('park','meadow','grass','garden','flowerbed','pedestrian'):
        for r in ov['land_use']:
            if r['class']==k: fill(T(r['geometry']),order[k])
    for r in ov['segment']:
        if r['subtype']=='road' and r['class'] in('footway','path','pedestrian','cycleway'):
            g=T(r['geometry'])
            if g.length>0: d.line(P(g.coords),fill=(108,106,100),width=int(3*PX))
    for r in ov['water']:
        g=T(r['geometry'])
        if g.geom_type.endswith('Polygon'): fill(g,(14,30,44))
    # sidewalks along the roads, kerb, asphalt
    fill(road_u.buffer(5),(100,99,97)); fill(road_u.buffer(.35),(150,148,142)); 
    for q in polys(road_u):
        d.polygon(P(q.exterior.coords),fill=(64,65,69))
        for h in q.interiors:
            a=Polygon(h)
            if a.area<25: continue
            inner=a.buffer(-.35); 
            for k in polys(a): d.polygon(P(k.exterior.coords),fill=(150,148,142))
            for k in polys(inner): d.polygon(P(k.exterior.coords),fill=(100,99,97))
    # repaint planted medians, parks and paths inside the road loops
    clip=road_u.buffer(4.5)
    for k in ('park','meadow','grass','garden','flowerbed'):
        for r in ov['land_use']:
            if r['class']==k:
                fill(T(r['geometry']).buffer(0).difference(clip) if k=='park' else T(r['geometry']).buffer(0).difference(road_u.buffer(1)),order[k])
    for r in ov['segment']:
        if r['subtype']=='road' and r['class'] in('footway','path','pedestrian'):
            for g in getattr(T(r['geometry']).difference(road_u),'geoms',[T(r['geometry']).difference(road_u)]):
                if g.geom_type=='LineString' and g.length>0: d.line(P(g.coords),fill=(108,106,100),width=int(2.6*PX))
    # lane marks, stopped short of the junctions
    junc=[]
    for i,(c,g,h) in enumerate(roads):
        for (c2,g2,h2) in roads[i+1:]:
            x=g.intersection(g2)
            if not x.is_empty and x.geom_type=='Point':
                a=np.subtract(*np.array(g.coords)[[-1,0]]); b=np.subtract(*np.array(g2.coords)[[-1,0]])
                if abs(np.dot(a,b))/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9)<.7: junc.append(x)
    J=unary_union([p.buffer(13) for p in junc]) if junc else Point(1e6,0).buffer(1)
    for c,g,h in roads:
        if g.length<25 or h<5: continue
        g=g.difference(J)
        for s in getattr(g,'geoms',[g]):
            if s.length<6: continue
            for off in ((-2.05,2.05) if h>6 else (0,)):
                l=s.parallel_offset(off) if off else s
                if l.geom_type!='LineString': continue
                for a in np.arange(0,l.length-3,9.):
                    q=shapely.ops.substring(l,a,a+3); d.line(P(q.coords),fill=(190,190,186),width=2)
    for r in ov['segment']:
        if r['subtype']=='road' and r['class']=='footway':
            x=T(r['geometry']).intersection(road_u)
            for l in getattr(x,'geoms',[x]):
                if l.geom_type!='LineString' or not 5<l.length<34: continue
                c=np.array(l.coords); u=c[-1]-c[0]; L=np.linalg.norm(u)
                if L<5 or l.length>1.1*L: continue
                u/=L; n=np.array([-u[1],u[0]])
                for a in np.arange(.6,L-.4,1.2):
                    p=c[0]+u*a; d.line(P([p-n*1.4,p+n*1.4]),fill=(196,196,192),width=int(.5*PX))
    a=np.asarray(im).astype(np.int16); 
    noise=np.asarray(Image.fromarray(rng.integers(0,255,(W//16,W//16),dtype=np.uint8)).resize((W,W),Image.BICUBIC)).astype(np.int16)//16-8
    fine=rng.integers(-4,5,(W,W),dtype=np.int16)
    return np.clip(a+(noise+fine)[...,None],0,255).astype(np.uint8)
def prism(q,z0,z1):
    q=shapely.geometry.polygon.orient(q); ring=np.array(q.exterior.coords)[:-1]
    n=len(ring); a=ring; b=np.roll(ring,-1,0); V=lambda p,z:np.c_[p,np.full(len(p),z)]
    w=np.concatenate([np.stack([V(a,z0),V(b,z0),V(b,z1)],1),np.stack([V(a,z0),V(b,z1),V(a,z1)],1)])
    try:
        t=np.array(triangulate(ring)); 
        t=ring[t] if t.ndim==2 else t
    except Exception: t=ring[np.array([[0,i,i+1] for i in range(1,n-1)])]
    r=np.concatenate([t,np.full(t.shape[:2]+(1,),z1)],2)
    return w,r
def world():
    tri=[];kind=[];oid=[]   # kinds 0 ground 1 wall 2 roof 3 rooftop unit 4 tree 5 lamp pole
    def add(t,k,o): tri.append(np.asarray(t,np.float32)); kind.append(np.full(len(t),k,np.int8)); oid.append(np.full(len(t),o,np.int32))
    g=4000.; add([[[-g,-g,0],[g,-g,0],[g,g,0]],[[-g,-g,0],[g,g,0],[-g,g,0]]],0,0)
    for i,b in enumerate(B):
        w,r=prism(b['poly'],b['b'],b['h']); add(w,1,i); add(r,2,i)
        q=b['poly']
        if q.area>180 and b['h']>9:
            ring=q.buffer(-.45); 
            # parapet
            par=q.difference(ring) 
            c=np.array(q.exterior.coords)
            for p0,p1 in zip(c[:-1],c[1:]):
                l=LineString([p0,p1]).buffer(.22,cap_style=2)
                if l.area>.2: 
                    w,r=prism(l,b['h'],b['h']+1.0); add(np.concatenate([w,r]),2,i)
            x0,y0,x1,y1=q.bounds; inner=q.buffer(-3.5)
            for _ in range(int(min(14,q.area/110))):
                s=rng.uniform(1.5,5,2); p=rng.uniform((x0,y0),(x1,y1)); m=box(p[0]-s[0]/2,p[1]-s[1]/2,p[0]+s[0]/2,p[1]+s[1]/2)
                if inner.contains(m):
                    w,r=prism(m,b['h'],b['h']+rng.uniform(1,3.2)); add(np.concatenate([w,r]),3,i)
    import trimesh
    ico=trimesh.creation.icosphere(subdivisions=1); V0,F=ico.vertices,ico.faces
    for j,(x,y) in enumerate(trees):
        if max(abs(x),abs(y))>330: continue
        if road_u.contains(Point(x,y)): continue
        h=rng.uniform(6,9.5); R=h*rng.uniform(.26,.34)
        for k in range(7):
            o=rng.normal(size=3); o/=np.linalg.norm(o); rr=R*rng.uniform(.5,.72)
            c=np.array([x,y,h-R])+o*R*.55*np.array([1,1,.8]); v=V0*rr*(1+rng.uniform(-.2,.2,(len(V0),1)))+c
            add(v[F],4,j)
        w,r=prism(Point(x,y).buffer(.16,quad_segs=1),0,h-R); add(w,5,0)
    BS=(31.5,-13.)
    w,r=prism(Point(BS).buffer(.24,quad_segs=2),0,19.2); add(np.concatenate([w,r]),6,0)
    for a in (90,210,330):
        c=np.array(BS)+.45*np.array([np.cos(np.radians(a)),np.sin(np.radians(a))]); w,r=prism(Point(c).buffer(.22,quad_segs=1),18.6,20.6); add(np.concatenate([w,r]),6,0)
    for x,y in lamps:
        if max(abs(x),abs(y))>330: continue
        w,r=prism(Point(x,y).buffer(.1,quad_segs=1),0,7.5); add(w,5,1)
    return np.concatenate(tri),np.concatenate(kind),np.concatenate(oid)
def lamp_points():
    """street lamps: the mapped ones, plus a regular row on both kerbs of streets that have none mapped"""
    L=[tuple(p) for p in lamps if max(abs(p[0]),abs(p[1]))<380]
    for c,g,h in roads:
        for s in (-1,1):
            for a in np.arange(12,g.length,27.):
                p=np.array(g.interpolate(a).coords[0]); q=np.array(g.interpolate(min(a+1,g.length)).coords[0])-p
                if np.linalg.norm(q)<1e-6: continue
                q/=np.linalg.norm(q); r=p+s*(h+1.)*np.array([-q[1],q[0]])
                if road_u.buffer(.5).contains(Point(r)): continue
                if L and np.min(np.hypot(*(np.array(L)-r).T))<17: continue
                L.append(tuple(r))
    return np.array(L)
if __name__=='__main__':
    g=ground(); Image.fromarray(g).save('ground.png'); t,k,o=world(); L=lamp_points()
    np.savez('world.npz',area=np.array([b['poly'].area for b in B]+[0]),tri=t,kind=k,oid=o,lamps=L); print(t.shape,len(L))
    c=(np.array([[-120,150],[150,-250]])); Image.fromarray(g[int((G-150)*PX):int((G+250)*PX):2,int((G-120)*PX):int((G+150)*PX):2]).save('gcrop.png')
