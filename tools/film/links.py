"""Traced paths -> what is drawn: paths within 22 dB of the strongest of their link. Each keeps its own fade so that a
path that appears or vanishes does so over a few frames; the geometry drawn is always that frame's traced geometry."""
import pickle,sys,numpy as np,collections
D=pickle.load(open(sys.argv[1],'rb')); NF=720; bs=D['bs']; step=int(sys.argv[2]); fr={f:[] for f in range(NF)}; rx={f:[] for f in range(NF)}
REL=22.; EXP=5
# one unwrapped track per physical vehicle: its time along the lane, in frames (continuous across the loop point)
import traffic as tf
def along(name,f):
    p,tj=[(v[0],v[1]) for v in tf.FLEET if v[4]==name][0]; P=tf.PATHS[p]; t0=P.time_at((-3,-27) if p[0]=='s' else ((22,-27) if p[0]=='n' else (12,-25)))
    tau=f/30-tj+t0; k=int(np.floor(tau/tf.T)); return int(round((t0-tj-k*tf.T)*30-1e-6))+f
out={}
tracks=collections.defaultdict(dict)
for f,ls in D['frames'].items():
    for (name,n),x,L in ls: tracks[name][n*NF+along(name,f)]=(x,L); out[name,n*NF+along(name,f)]=f
sm=lambda x:x*x*(3-2*x)
for name,tk in tracks.items():
    # follow each path from frame to frame by its interaction points (same kinds, points moved by less than 3 m)
    w=collections.defaultdict(dict); live={}; nid=0
    for a in sorted(tk):
        x,L=tk[a]; d=np.hypot(*(x[:2]-bs[:2])); near=sm(np.clip((148-d)/28,0,1)); rx[out[name,a]].append((x,near)); m=max([q['g'] for q in L],default=0); prev={i:v for i,v in live.items() if v[0]==a-step}; used=set()
        for q in sorted(L,key=lambda q:-q['g'])[:14]:
            r=10*np.log10(q['g']/m); best=None
            if r<-REL-4: break
            for i,(_,p) in prev.items():
                if i in used or p['inter']!=q['inter'] or p['kind']!=q['kind']: continue
                e=max([np.linalg.norm(u-v) for u,v in zip(p['pts'],q['pts'])],default=0)
                if e<3 and (best is None or e<best[0]): best=(e,i)
            if best is None: nid+=1; i=nid
            else: i=best[1]
            used.add(i); live[i]=(a,q); fade=sm(np.clip((r+REL+4)/6,0,1)); w[i][a]=((.95 if q['kind']==0 else .42+.53*np.clip(1+r/REL,0,1))*near*fade,q)
    for i,s in w.items():
        run=sorted(s); n=len(run)
        if n<4 and step==1: continue
        al=np.array([s[a][0] for a in run])
        if n>9: k=np.hanning(9); k/=k.sum(); al=np.convolve(np.pad(al,4,mode='edge'),k,'valid')
        for j,a in enumerate(run):
            g=min(1,(j+1)/9,(n-j)/9) if step==1 else 1; q=s[a][1]; fr[out[name,a]].append((q['kind'],al[j]*sm(g),[bs,*q['pts'],tk[a][0]]))
for f in fr: fr[f].sort(key=lambda r:r[1])
c=[len(fr[f]) for f in D['frames']]; print('paths drawn per frame: min %d mean %.1f max %d'%(min(c),np.mean(c),max(c))); pickle.dump(dict(frames=fr,rx=rx,bs=bs),open('links.pkl','wb'))
