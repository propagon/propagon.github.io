"""Trace every frame with Propagon: python3 trace.py STEP writes traceSTEP.pkl (STEP 1 = all 720 frames)."""
import sys,time,numpy as np,pickle
from multiprocessing import Pool
from city import B
from propagon import objects as O, Scene, RayTracer
import traffic as tf
BS=np.array(eval(sys.argv[2])) if len(sys.argv)>2 else np.array([31.5,-13.,20.]); FPS=30; NF=int(tf.T*FPS); REACH=150.
def base():
    s=Scene(ground_material='itu-medium-dry-ground')
    for b in B:
        q=b['poly']; c=q.centroid
        if q.area>25 and abs(c.x)<190 and abs(c.y+25)<210:
            s.add_building(np.array(q.exterior.coords)[:-1],height=b['h']-b['b'],base=b['b'],material='itu-glass' if b['h']>40 else 'itu-concrete')
    return s
def frame(f):
    s=base(); t=f/FPS; rx=[];vv=[];lab=[]
    for v in tf.vehicles(t):
        if np.hypot(*(v['xy']-BS[:2]))>200: continue
        d=np.array([np.cos(v['h']),np.sin(v['h'])]); s.add_object(getattr(O,v['kind'])(name='%d_%d'%v['uid'],position=(*v['xy'],0),orientation=(np.degrees(v['h']),0,0),velocity=(*(d*v['v']),0)))
        if v['link'] and np.hypot(*(v['xy']-BS[:2]))<REACH: rx.append((*v['xy'],tf.SIZE[v['kind']][2]+.35)); vv.append((*(d*v['v']),0)); lab.append((v['link'],v['n']))
    if not rx: return f,[]
    rt=RayTracer(s,max_depth=2,n_rays=20000,wall_model='slab'); p=rt.trace(BS,np.array(rx),28e9,rx_velocity=np.array(vv)); g=p.path_gain(); out=[]
    for i,l in enumerate(lab):
        L=[]
        for j in np.where(p.valid[i])[0]:
            m=np.isfinite(p.points[i,j,:,0]); L.append(dict(kind=int(p.kind[i,j]),pts=p.points[i,j][m],faces=tuple(int(x) for x in p.faces[i,j][m]),inter=tuple(int(x) for x in p.interactions[i,j][m]),g=float(g[i,j]),dop=float(p.doppler[i,j]),delay=float(p.delay[i,j])))
        out.append((l,np.array(rx[i]),L))
    return f,out
if __name__=='__main__':
    t0=time.time(); fr=range(0,NF,int(sys.argv[1]))
    with Pool(4) as P: r=dict(P.imap_unordered(frame,fr,chunksize=1))
    pickle.dump(dict(bs=BS,fps=FPS,frames=r),open('trace%s.pkl'%sys.argv[1],'wb')); print(round(time.time()-t0,1),'s',len(r))
    for f in sorted(r)[:: max(1,len(r)//8)]:
        for l,x,L in r[f]:
            m=max([q['g'] for q in L],default=1e-99); print(f,l,np.round(x),[(q['kind'],len(q['pts']),round(10*np.log10(q['g']/m+1e-9))) for q in sorted(L,key=lambda q:-q['g'])[:9]],len(L))
