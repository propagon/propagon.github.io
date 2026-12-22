"""One frame of the film: the still street, the moving vehicles with their lights, and the traced paths."""
import numpy as np, cv2, sys, pickle, time, subprocess
from multiprocessing import Pool
from embreex import rtcore_scene as rs
from embreex.mesh_construction import TriangleMesh
import cam, traffic as tf, render as rd
W,H=1920,1080
def meshes():
    M={}
    def quad(a,b,c,d,m): return [([a,b,c],m),([a,c,d],m)]
    def frus(x0,x1,y,z0,X0,X1,Y,z1,side,front,top,back=None):
        p=[(x0,-y,z0),(x1,-y,z0),(x1,y,z0),(x0,y,z0)]; q=[(X0,-Y,z1),(X1,-Y,z1),(X1,Y,z1),(X0,Y,z1)]
        return quad(p[0],p[1],q[1],q[0],side)+quad(p[1],p[2],q[2],q[1],front)+quad(p[2],p[3],q[3],q[2],side)+quad(p[3],p[0],q[0],q[3],back or front)+quad(*q,top)
    def lights(x1,x0,y,z,w=.42,h=.2):
        o=[]
        for s in(-1,1):
            a,b=s*(y-w),s*y; o+=quad((x1+.03,a,z),(x1+.03,b,z),(x1+.03,b,z+h),(x1+.03,a,z+h),3)+quad((x0-.03,a,z+.05),(x0-.03,b,z+.05),(x0-.03,b,z+h+.05),(x0-.03,a,z+h+.05),4)
        return o
    def wheels(xs,y):
        o=[]
        for x in xs:
            for s in(-1,1): o+=[([(x+.34*np.cos(a),s*(y+.02),.34+.34*np.sin(a)),(x+.34*np.cos(b),s*(y+.02),.34+.34*np.sin(b)),(x,s*(y+.02),.34)],2) for a,b in zip(np.linspace(0,2*np.pi,11)[:-1],np.linspace(0,2*np.pi,11)[1:])]
        return o
    # materials 0 paint 1 glass 2 rubber 3 head 4 tail 5 lit saloon glass
    M['car']=frus(-2.25,2.25,.88,.22,-2.2,2.15,.9,.62,0,0,0)+frus(-2.2,2.15,.9,.62,-2.1,1.95,.84,.88,0,0,0)+frus(-1.85,.95,.8,.88,-1.35,.3,.62,1.42,1,1,0)+lights(2.2,-2.22,.84,.55)+wheels((-1.38,1.38),.89)
    M['van']=frus(-2.75,2.75,.98,.28,-2.75,2.55,1.,1.15,0,0,0)+frus(-2.75,2.5,1.,1.15,-2.75,1.7,.94,2.0,0,1,0,0)+frus(-2.75,1.7,.94,2.0,-2.7,1.5,.9,2.45,0,0,0)+lights(2.7,-2.77,.92,.75)+wheels((-1.8,1.75),.99)
    M['bus']=frus(-6,6,1.27,.3,-6,6,1.27,1.25,0,0,0)+frus(-6,6,1.275,1.25,-5.95,5.9,1.25,2.45,5,5,0)+frus(-5.95,5.9,1.25,2.45,-5.9,5.8,1.2,3.0,0,0,0)+frus(-3,1.,.8,3.0,-2.9,.9,.75,3.25,0,0,0)+lights(6,-6,1.15,.7)+wheels((-3.6,3.9),1.27)
    return {k:(np.array([t for t,_ in v],float),np.array([m for _,m in v])) for k,v in M.items()}
ME=meshes(); _bg=None
def load():
    global _bg
    if _bg is None:
        z=np.load('bg.npz'); L=z['L']; _bg=dict(L=L,t=z['t'],k=z['k'],al=z['al'],lp=z['lp'],img=rd.tone(L).astype(np.float32))
        yy,xx=np.mgrid[0:H,0:W]; o,d=cam.rays(xx.ravel()+.5,yy.ravel()+.5,W,H); g=_bg['k']==0
        _bg['xy']=(cam.E+d.reshape(H,W,3)*np.where(g,z['t'],0)[...,None])[...,:2].astype(np.float32); _bg['g']=g
    return _bg
def bbox(p,pad=6):
    q=cam.project(p,W,H); q=q[q[:,2]>1]
    if not len(q): return None
    x0,y0=np.floor(q[:,:2].min(0)-pad).astype(int); x1,y1=np.ceil(q[:,:2].max(0)+pad).astype(int); x0,y0,x1,y1=max(0,x0),max(0,y0),min(W,x1),min(H,y1)
    return (x0,y0,x1,y1) if x1>x0 and y1>y0 else None
SKY=np.array([.115,.15,.225])
def frame_img(f,fps=30,rays=True):
    b=load(); V=tf.vehicles(f/fps); dirty=np.zeros((H,W),bool); Lc=b['L'].copy(); T=[];MM=[];VI=[];boxes=[]
    for i,v in enumerate(V):
        c,s=np.cos(v['h']),np.sin(v['h']); l,w,h=tf.SIZE[v['kind']]; loc=np.array([[x,y,z] for x in(-l/2-1.2,l/2+1.2) for y in(-w/2-1,w/2+1) for z in(0,h)]); Rm=np.array([[c,s,0],[-s,c,0],[0,0,1]]); off=np.array([*v['xy'],0])
        bb=bbox(loc@Rm+off); 
        hb=bbox(np.array([[l/2,-1.5,0],[l/2,1.5,0],[l/2+26,-7,0],[l/2+26,7,0]])@Rm+off)
        for q,pool in((bb,0),(hb,1)):
            if q is None: continue
            x0,y0,x1,y1=q; S=(slice(y0,y1),slice(x0,x1)); g=b['g'][S]; d=b['xy'][S]-v['xy']; u=d[...,0]*c+d[...,1]*s; n=-d[...,0]*s+d[...,1]*c
            if pool:
                a=np.maximum(u-l/2,.01); I=0
                for y in(-.62,.62):
                    wd=.45+.17*a; I=I+np.exp(-((n-y)/wd)**2)*(1-np.exp(-a/2.5))*np.exp(-a/8.)/(wd)
                Lc[S]+=(np.where(g&(u>l/2),I,0)[...,None]*(b['al'][S]+.012)*np.array([1.,.9,.72])*2.6).astype(np.float32); dirty[S]=True
            else:
                a=np.maximum(np.abs(u)-l/2,0); e=np.maximum(np.abs(n)-w/2,0); oc=np.exp(-np.hypot(a,e)/.55)*.82; Lc[S]*=np.where(g,1-oc,1)[...,None].astype(np.float32); dirty[S]=True
                back=np.maximum(-u-l/2,0.01); Lc[S]+=(np.where(g&(u<-l/2),np.exp(-back/1.6)*np.exp(-(n/1.2)**2),0)[...,None]*b['al'][S]*np.array([1.6,.05,.03])).astype(np.float32)
        if bb is None: continue
        t,m=ME[v['kind']]; T.append(t@Rm+off); MM.append(m); VI.append(np.full(len(m),i)); boxes.append(bb)
    if T:
        T=np.concatenate(T); MM=np.concatenate(MM); VI=np.concatenate(VI); sc=rs.EmbreeScene(); TriangleMesh(sc,T.astype(np.float32)); N=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); N/=np.linalg.norm(N,axis=1,keepdims=True)
        mk=np.zeros((H,W),bool)
        for x0,y0,x1,y1 in boxes: mk[y0:y1,x0:x1]=True
        yy,xx=np.nonzero(mk); n=len(yy); acc=np.zeros((n,3)); cov=np.zeros(n); col=np.array([v['col'] for v in V])**1.4
        SS=[(.17,.4),(.5,.1),(.83,.3),(.3,.75),(.63,.6),(.9,.9),(.08,.92),(.42,.42)]
        for ax,ay in SS:
            o,d=cam.rays(xx+ax,yy+ay,W,H); r=sc.run(o.astype(np.float32),d.astype(np.float32),output=1); p=r['primID']; h=np.where((p>=0)&(r['tfar']<b['t'][yy,xx]+.35))[0]
            if not len(h): continue
            pr=p[h]; nn=N[pr]; dd=d[h]; nn=nn*-np.sign((nn*dd).sum(1))[:,None]; P=o[h]+dd*r['tfar'][h,None]; m=MM[pr]; a=np.where((m==0)[:,None],col[VI[pr]],.03)
            amb=SKY*(.45+.55*np.clip(nn[:,2:],0,1)); lam=rd.lamps_at(P-[0,0,0],nn)
            c=a*(amb+lam*.9); rf=dd-2*(dd*nn).sum(1)[:,None]*nn; fr=.05+.95*(1-np.clip(-(dd*nn).sum(1),0,1))**5; gl=np.where((m==1)|(m==5)|(m==0),fr,0)[:,None]*np.where(m==0,.6,1.)[:,None]
            c+=gl*np.where(rf[:,2:]>0,rd.sky(rf),.05)+(m==5)[:,None]*np.array([.75,.66,.48])*.8+(m==3)[:,None]*np.array([3.,2.8,2.3])+(m==4)[:,None]*np.array([2.2,.06,.04]); acc[h]+=c; cov[h]+=1
        q=cov>0; k=len(SS); Lc[yy[q],xx[q]]=Lc[yy[q],xx[q]]*(1-cov[q]/k)[:,None]+acc[q]/k; dirty[mk]=True
    img=b['img'].copy(); img[dirty]=rd.tone(Lc[dirty]); 
    # bloom of the bright moving lights
    br=np.zeros((H,W,3),np.float32); br[dirty]=np.maximum(Lc[dirty]-1.,0); sm=cv2.resize(br,(W//4,H//4),interpolation=cv2.INTER_AREA); sm=cv2.GaussianBlur(sm,(0,0),2.2)*.9+cv2.GaussianBlur(sm,(0,0),6)*.5; img=1-(1-img)*(1-np.clip(cv2.resize(sm,(W,H)),0,.9))
    if rays: img=draw_rays(img,f,b)
    return (np.clip(img,0,1)*255+.5).astype(np.uint8)
COL={0:np.array([1.,1.,1.]),1:np.array([.28,.62,1.]),2:np.array([1.,.36,.66])}
_tr=None
def tr():
    global _tr
    if _tr is None: _tr=pickle.load(open('links.pkl','rb'))
    return _tr
def draw_rays(img,f,b):
    D=tr(); lay=np.zeros((H,W,3),np.float32); dots=[]
    for (kind,alpha,poly) in D['frames'][f]:
        c=COL[kind]; P=np.array(poly)
        for a,e in zip(P[:-1],P[1:]):
            n=int(max(8,np.linalg.norm(e-a)/1.2)); s=np.linspace(0,1,n+1)[:,None]; q=a+(e-a)*s; z=cam.project(q,W,H)
            mid=(q[:-1]+q[1:])/2; mz=cam.project(mid,W,H); ix=np.round(mz[:,0]).astype(int); iy=np.round(mz[:,1]).astype(int); ins=(ix>=0)&(ix<W)&(iy>=0)&(iy<H)&(mz[:,2]>1); dist=np.linalg.norm(mid-cam.E,axis=1); hid=np.zeros(n,bool); hid[ins]=b['t'][iy[ins],ix[ins]]<dist[ins]-1.2
            for flag in(False,True):
                sel=(hid==flag)&(mz[:,2]>1)
                if not sel.any(): continue
                idx=np.where(sel)[0]; runs=np.split(idx,np.where(np.diff(idx)>1)[0]+1)
                for r in runs:
                    p0,p1=z[r[0],:2],z[r[-1]+1,:2]
                    if max(abs(p0).max(),abs(p1).max())>8000: continue
                    line(lay,p0,p1,c*alpha*(.2 if flag else 1.),3.2 if kind==0 else 2.6)
        for q in P[1:-1]:
            z=cam.project(q,W,H)[0]; ix,iy=int(z[0]),int(z[1])
            if 0<=ix<W and 0<=iy<H and b['t'][iy,ix]>np.linalg.norm(q-cam.E)-1.5: dots.append((z,c*alpha))
    for z,c in dots: disc(lay,z,c,4.2)
    for p,a in D['rx'][f]:
        z=cam.project(p,W,H)[0]; disc(lay,z,np.array([1.,1.,1.])*a,5.5)
    z=cam.project(D['bs'],W,H)[0]; disc(lay,z,np.array([1.,1.,1.]),7)
    sm=cv2.resize(lay,(W//4,H//4),interpolation=cv2.INTER_AREA); gl=cv2.resize(cv2.GaussianBlur(sm,(0,0),1.6)*.75+cv2.GaussianBlur(sm,(0,0),5)*.9,(W,H))
    return 1-(1-img)*(1-np.clip(lay,0,.97))*(1-np.clip(gl,0,.8))
def clipbox(x0,y0,x1,y1): return max(0,int(x0)),max(0,int(y0)),min(W,int(x1)+1),min(H,int(y1)+1)
def line(lay,p0,p1,c,w):   # exact-distance antialiased segment, max-blended (no double brightness where paths meet)
    d=p1-p0; L=np.hypot(*d)
    if L<.01: return
    n=max(1,int(L//160)+1)
    for i in range(n):
        a=p0+d*i/n; e=p0+d*(i+1)/n; x0,y0,x1,y1=clipbox(min(a[0],e[0])-3,min(a[1],e[1])-3,max(a[0],e[0])+3,max(a[1],e[1])+3)
        if x1<=x0 or y1<=y0: continue
        yy,xx=np.mgrid[y0:y1,x0:x1].astype(np.float32); xx+=.5-p0[0]; yy+=.5-p0[1]; t=np.clip((xx*d[0]+yy*d[1])/L**2,i/n,(i+1)/n); r=np.hypot(xx-t*d[0],yy-t*d[1]); m=np.clip(w/2+.5-r,0,1)[...,None]
        lay[y0:y1,x0:x1]=np.maximum(lay[y0:y1,x0:x1],m*c)
def disc(lay,z,c,r):
    x0,y0,x1,y1=clipbox(z[0]-r-1,z[1]-r-1,z[0]+r+1,z[1]+r+1)
    if x1<=x0 or y1<=y0: return
    yy,xx=np.mgrid[y0:y1,x0:x1]; m=np.clip(r+.5-np.hypot(xx+.5-z[0],yy+.5-z[1]),0,1)[...,None]; lay[y0:y1,x0:x1]=np.maximum(lay[y0:y1,x0:x1],m*c)
