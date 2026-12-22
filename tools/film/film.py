"""Render frames to fr/: python3 film.py 'range(720)'."""
import sys,os,time,cv2,numpy as np
cv2.setNumThreads(1)
from multiprocessing import Pool
import anim
def go(f): cv2.imwrite('fr/%04d.jpg'%f,anim.frame_img(f)[...,::-1],[1,96]); return f
if __name__=='__main__':
    os.makedirs('fr',exist_ok=True); fr=eval(sys.argv[1]); t=time.time(); anim.load(); anim.tr()
    with Pool(4) as P: P.map(go,fr,chunksize=4)
    print(round(time.time()-t),'s',len(fr))
