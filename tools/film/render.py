"""Blue-hour path-traced still of the street (one bounce, lit windows, street lamps). Saves the picture and the
per-pixel buffers the traffic pass needs."""
import numpy as np, sys, time, os
from multiprocessing import Pool
from PIL import Image
from embreex import rtcore_scene as rs
from embreex.mesh_construction import TriangleMesh
from scipy.spatial import cKDTree
import cam
Image.MAX_IMAGE_PIXELS=None
Z=np.load('world.npz'); TRI,KIND,OID,LAMPS=Z['tri'],Z['kind'],Z['oid'],Z['lamps']
GT=np.asarray(Image.open('ground.png')); G=420; PX=8
N=np.cross(TRI[:,1]-TRI[:,0],TRI[:,2]-TRI[:,0]); N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12; N=N.astype(np.float32)
SC=rs.EmbreeScene(); TriangleMesh(SC,TRI)
LT=cKDTree(LAMPS)
r0=np.random.default_rng(1); nb=max(OID.max()+2,len(Z['area'])); AREA=np.r_[Z['area'],np.zeros(nb)][:nb]
TINT=np.array([[.50,.46,.41],[.40,.33,.28],[.56,.54,.50],[.34,.35,.38],[.46,.38,.31],[.52,.50,.48]])[r0.integers(0,6,nb)]*r0.uniform(.75,1.1,(nb,1))
FLH=r0.uniform(3.4,4.1,nb); BAY=r0.uniform(1.7,3.2,nb); WW=r0.uniform(.5,.75,nb); LIT=r0.uniform(.12,.42,nb)
SUNW=np.array([-.80,-.35,.22]); SUNW/=np.linalg.norm(SUNW)
def h2(a,b,c):
    x=np.sin(a*12.9898+b*78.233+c*37.719)*43758.5453; return x-np.floor(x)
def sky(d):
    z=np.clip(d[:,2],0,1)[:,None]; w=np.clip(-d[:,0]*.9-d[:,1]*.3,0,1)[:,None]
    zen=np.array([.050,.080,.155]); hor=np.array([.17,.215,.32]); warm=np.array([.95,.45,.20])
    return hor*(1-z)**3+zen*(1-(1-z)**3)+warm*w**2*(1-z)**6*.75
def material(p,k,o,n):
    """albedo, emission, is-glass"""
    al=np.full((len(p),3),.3); em=np.zeros((len(p),3)); gl=np.zeros(len(p),bool)
    m=k==0
    if m.any():
        q=p[m]; ix=((q[:,0]+G)*PX).astype(int); iy=((G-q[:,1])*PX).astype(int); ok=(ix>=0)&(iy>=0)&(ix<GT.shape[1])&(iy<GT.shape[0])
        c=np.full((len(q),3),.05); c[ok]=(GT[iy[ok],ix[ok]]/255.)**2.2; al[m]=c
    m=np.where(k==1)[0]
    if len(m):
        q,nn,b=p[m],n[m],o[m]; u=-q[:,0]*nn[:,1]+q[:,1]*nn[:,0]; z=q[:,2]
        al[m]=TINT[b]*.75; big=AREA[b]>150; n0=None
        shop=z<4.6; fh=FLH[b]; bw=BAY[b]
        fl=np.floor((z-4.6)/fh); fz=(z-4.6)/fh-fl; bx=np.floor(u/bw); fx=u/bw-bx; w=WW[b]
        win=big&(~shop)&(np.abs(fx-.5)<w/2)&(fz>.22)&(fz<.82)
        band=(~shop)&(fz<.07); al[m[band]]*=.7
        r=h2(bx,fl,b*1.); rr=h2(np.floor(bx/3),fl,b*1.+5); on=win&((r<LIT[b]*.75)|(rr<LIT[b]*.4))
        hue=h2(bx,fl,b+9.)[:,None]; col=np.array([1.,.58,.25])*(1-hue)+np.array([1.,.80,.55])*hue
        lev=(.10+.38*h2(fl,bx,b+3.))[:,None]*(.65+.35*fz[:,None])
        al[m[win]]=.03; gl[m[win]]=True; em[m[on]]=(col*lev)[on]
        sb=np.floor(u/5.2); sx=u/5.2-sb; sg=big&shop&(np.abs(sx-.5)<.43)&(z>.5)&(z<3.7); s=h2(sb,b*1.,2.)
        al[m[sg]]=.04; gl[m[sg]]=True; so=sg&(s<.8); em[m[so]]=(np.array([1.,.74,.46])*(.18+.5*s[:,None]))[so]
    m=k==2; al[m]=np.array([.20,.20,.21])*(.7+.6*h2(o[m]*1.,1.,2.))[:,None]
    al[k==3]=.33
    m=k==4; t=h2(o[m]*1.,3.,1.)[:,None]; al[m]=np.array([.055,.10,.035])*(1-t)+np.array([.11,.11,.035])*t
    al[k==5]=.06; al[k==6]=.6
    return al,em,gl
WARM=np.array([1.,.70,.40])
def lamps_at(p,n):
    d,i=LT.query(p[:,:2],k=5,distance_upper_bound=60,workers=1); out=np.zeros(len(p))
    for j in range(5):
        ok=i[:,j]<len(LAMPS); v=np.zeros((len(p),3)); v[ok,:2]=LAMPS[i[ok,j]]-p[ok,:2]; v[:,2]=7.4-p[:,2]
        r2=(v**2).sum(1)+1.5; r=np.sqrt(r2); c=np.clip((v*n).sum(1)/r,0,1); down=np.clip(v[:,2]/r,0,1)
        out+=ok*c*down**.7/r2
    return (out*62.)[:,None]*WARM
def hit(o,d):
    r=SC.run(o.astype(np.float32),d.astype(np.float32),output=1); return r['primID'],r['tfar']
def onb(n,u1,u2):
    a=np.where(np.abs(n[:,:1])>.9,np.array([[0,1.,0]]),np.array([[1.,0,0]])); t=np.cross(a,n); t/=np.linalg.norm(t,axis=1,keepdims=True); b=np.cross(n,t)
    r=np.sqrt(u1); f=2*np.pi*u2; return t*(r*np.cos(f))[:,None]+b*(r*np.sin(f))[:,None]+n*np.sqrt(1-u1)[:,None]
def direct(p,n,k,o):
    al,em,gl=material(p,k,o,n); return al,em,gl,lamps_at(p,n)
def shade(o,d,rng,buf=False):
    f,t=hit(o,d); L=np.zeros((len(o),3)); miss=f<0; L[miss]=sky(d[miss]); j=np.where(~miss)[0]
    if not len(j): return (L,None) if buf else L
    p=o[j]+d[j]*t[j,None]; n=N[f[j]].astype(float); n*=-np.sign((n*d[j]).sum(1))[:,None]; k=KIND[f[j]]; ob=OID[f[j]]
    al,em,gl,lp=direct(p,n,k,ob); C=em+al*lp
    # one diffuse bounce (sky, windows, lamp-lit surfaces)
    b=onb(n,rng.random(len(p)),rng.random(len(p))); q=p+n*.02
    f2,t2=hit(q,b); ms=f2<0; I=np.zeros_like(C); I[ms]=sky(b[ms]); h=np.where(~ms)[0]
    if len(h):
        p2=q[h]+b[h]*t2[h,None]; n2=N[f2[h]].astype(float); n2*=-np.sign((n2*b[h]).sum(1))[:,None]
        a2,e2,g2,l2=direct(p2,n2,KIND[f2[h]],OID[f2[h]]); I[h]=np.minimum(e2+a2*(l2+.05),1.5)
    C+=al*I*1.25
    g=np.where(gl)[0]
    if len(g):
        rd=d[j][g]-2*(d[j][g]*n[g]).sum(1)[:,None]*n[g]; c=np.clip(-(d[j][g]*n[g]).sum(1),0,1); fr=(.09+.91*(1-c)**5)[:,None]
        f3,t3=hit(p[g]+n[g]*.02,rd); R=np.zeros((len(g),3)); m3=f3<0; R[m3]=sky(rd[m3]); h=np.where(~m3)[0]
        if len(h):
            p3=p[g][h]+rd[h]*t3[h,None]; n3=N[f3[h]].astype(float); n3*=-np.sign((n3*rd[h]).sum(1))[:,None]
            a3,e3,_,l3=direct(p3,n3,KIND[f3[h]],OID[f3[h]]); R[h]=e3+a3*(l3+.12)
        C[g]+=fr*R*1.3
    fog=(1-np.exp(-np.maximum(t[j]-150,0)/1100))[:,None]; C=C*(1-fog)+np.array([.10,.13,.20])*fog
    L[j]=C; L=np.minimum(L,3.)
    return (L,(f,t,p,j,al,lp)) if buf else L
def strip(a):
    y0,y1,W,H,spp=a; rng=np.random.default_rng(y0+7); n=(y1-y0)*W; yy,xx=np.mgrid[y0:y1,0:W]; xx=xx.ravel();yy=yy.ravel(); acc=np.zeros((n,3))
    for s in range(spp):
        o,d=cam.rays(xx+rng.random(n),yy+rng.random(n),W,H); acc+=shade(o,d,rng)
    o,d=cam.rays(xx+.5,yy+.5,W,H); f,t=hit(o,d); t=np.where(f<0,1e9,t)
    p=o+d*np.minimum(t,1e5)[:,None]; k=np.where(f<0,-1,KIND[f]); al=np.zeros((n,3)); lp=np.zeros((n,3)); nn=np.where(f[:,None]<0,0,N[f]); m=k==0
    if m.any(): al[m]=material(p[m],k[m],OID[f[m]],nn[m])[0]; lp[m]=lamps_at(p[m],np.tile([0,0,1.],(m.sum(),1)))
    return y0,(acc/spp).astype(np.float32),t.astype(np.float32),k.astype(np.int8),al.astype(np.float32),lp.astype(np.float32),nn.astype(np.float32)
def tone(L,e=1.55):
    x=np.maximum(L,0)*e; x=(x*(2.51*x+.03))/(x*(2.43*x+.59)+.14); return np.clip(x,0,1)**(1/2.2)
if __name__=='__main__':
    W,H,spp=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); out=sys.argv[4]; t0=time.time(); S=max(6,H//45)
    with Pool(4) as P: R=sorted(P.map(strip,[(y,min(H,y+S),W,H,spp) for y in range(0,H,S)],chunksize=1),key=lambda r:r[0])
    A=[np.concatenate([r[i] for r in R]) for i in range(1,7)]; L=A[0].reshape(H,W,3)
    if len(sys.argv)>5: np.savez(out+'.npz',L=L,t=A[1].reshape(H,W),k=A[2].reshape(H,W),al=A[3].reshape(H,W,3),lp=A[4].reshape(H,W,3),n=A[5].reshape(H,W,3))
    Image.fromarray((tone(L)*255+.5).astype(np.uint8)).save(out+'.png'); print(round(time.time()-t0,1),'s')
