"""Periodic street traffic: vehicle(τ) follows its lane; the same vehicle follows again every T seconds, so the film loops."""
import numpy as np
from shapely.geometry import LineString
from scipy.interpolate import splprep, splev
T=24.; V=11.
SB=[(-11,300),(-10.2,252),(-8.5,201.8),(-6.4,158.4),(-6,122),(-4.9,90.2),(-4.4,40),(-3.3,-4.5),(-2.7,-27.1),(-2.2,-45),(-.4,-140),(-.3,-160),(0,-184),(.6,-223),(2.2,-286),(2.6,-352),(4.6,-438)]
NB=[(17.4,-437),(16.8,-377),(18.5,-343),(21.2,-295),(24.2,-245),(25.4,-215),(25.1,-184),(24.4,-144),(23.9,-110),(22.7,-45),(22.2,-27),(21.4,-10),(19.4,35),(16.4,66),(13.0,96),(9.6,118),(7.6,170),(6.1,207),(5.7,252),(5,300)]
def smooth(pts,step=.5):
    p=np.array(pts,float); tck,_=splprep(p.T,s=len(p)*.15,k=3); q=np.array(splev(np.linspace(0,1,3000),tck)).T
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))]; g=np.arange(0,s[-1],step); return np.c_[np.interp(g,s,q[:,0]),np.interp(g,s,q[:,1])]
def lane(q,off):          # off > 0: to the right of travel
    d=np.gradient(q,axis=0); d/=np.linalg.norm(d,axis=1,keepdims=True); return q+off*np.c_[d[:,1],-d[:,0]]
class Path:
    def __init__(s,q,speed=None):
        s.q=q; ds=np.r_[0,np.hypot(*np.diff(q,axis=0).T)]; s.s=np.cumsum(ds); v=np.full(len(q),V) if speed is None else speed(s.s,q); s.t=np.cumsum(ds/v); s.end=s.t[-1]
        s.d=np.gradient(q,axis=0); s.h=np.unwrap(np.arctan2(s.d[:,1],s.d[:,0])); s.v=v
    def at(s,t): return np.array([np.interp(t,s.t,s.q[:,0]),np.interp(t,s.t,s.q[:,1])]),np.interp(t,s.t,s.h),np.interp(t,s.t,s.v)
    def time_at(s,p): return s.t[np.argmin(np.hypot(*(s.q-np.array(p)).T))]
sb,nb=smooth(SB),smooth(NB)
def turn_left():
    q=lane(nb,-4.1); i=np.argmin(np.abs(q[:,1]+38)); a=q[:i]; c0=q[i]
    # arc into the northern half of Madison, heading west
    y1=-24.6; w=np.linspace(0,1,40)[:,None]; P0,P1,P2=c0,np.array([c0[0]-.3,y1]),np.array([3.,y1]); arc=(1-w)**2*P0+2*w*(1-w)*P1+w**2*P2
    st=np.c_[np.linspace(3,-330,600),np.linspace(y1,y1-1.5,600)]
    z=np.r_[a,arc[1:],st[1:]]; s=np.r_[0,np.cumsum(np.hypot(*np.diff(z,axis=0).T))]; g=np.arange(0,s[-1],.5); return np.c_[np.interp(g,s,z[:,0]),np.interp(g,s,z[:,1])]
tl=turn_left()
def slow(s,q):
    d=np.hypot(q[:,0]-14,q[:,1]+30); return V-5.*np.exp(-(d/20)**2)
PATHS={'sb1':Path(lane(sb,-4.1)),'sb2':Path(sb),'sb3':Path(lane(sb,4.)),'nb1':Path(lane(nb,-4.1)),'nb2':Path(nb),'nb3':Path(lane(nb,4.)),'tl':Path(tl,slow)}
# (path, second at which it crosses the Madison junction, kind, colour, link id)
W,K,S,R,Y,U=(.72,.73,.75),(.05,.05,.06),(.38,.40,.43),(.45,.05,.04),(.75,.48,.05),(.06,.12,.30)
FLEET=[('sb3',1.0,'bus',(.72,.74,.78),'bus'),('sb2',0.4,'car',K,None),('sb1',2.2,'car',W,None),('sb2',3.6,'car',S,None),('sb1',5.4,'van',W,None),('sb3',5.0,'car',R,None),('sb2',7.4,'car',Y,'sb'),('sb1',9.3,'car',K,None),('sb3',8.6,'van',S,None),('sb2',11.2,'car',U,None),('sb3',12.4,'car',W,None),
 ('nb2',1.6,'car',S,None),('nb1',0.7,'car',W,None),('nb3',3.0,'van',U,None),('nb1',4.2,'car',K,None),('nb2',5.6,'car',R,'nb'),('nb3',7.6,'bus',(.72,.74,.78),None),('nb1',7.9,'car',S,None),('nb2',9.4,'car',W,None),('nb1',11.6,'car',Y,None),('nb3',12.2,'car',K,None),
 ('tl',16.6,'car',(.75,.76,.78),'turn'),('tl',19.6,'car',K,None)]
SIZE={'car':(4.5,1.8,1.5),'van':(5.5,2.,2.5),'bus':(12.,2.55,3.2)}
J=(10,-27)
def vehicles(t):
    out=[]
    for i,(p,tj,kind,col,link) in enumerate(FLEET):
        P=PATHS[p]; t0=P.time_at((-3,-27) if p[0]=='s' else ((22,-27) if p[0]=='n' else (12,-25))); tau=(t-tj+t0)
        n0=int(np.floor(tau/T)); tau-=n0*T
        n=0
        while tau+n*T<P.end:
            xy,h,v=P.at(tau+n*T); out.append(dict(i=i,n=n,uid=(i,n),xy=xy,h=h,v=v,kind=kind,col=col,link=link)); n+=1
    return out
