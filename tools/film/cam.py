"""The fixed camera of the film."""
import numpy as np, os
E=np.array(eval(os.environ.get('EYE','(205.,-165.,118.)'))); A=np.array(eval(os.environ.get('AT','(-2.,-53.,6.)'))); FOV=float(os.environ.get('FOV','40'))
F=A-E; F/=np.linalg.norm(F); R=np.cross(F,[0,0,1.]); R/=np.linalg.norm(R); U=np.cross(R,F)
def rays(x,y,W,H):
    s=np.tan(np.radians(FOV)/2); u=(2*x/W-1)*s; v=(1-2*y/H)*s*H/W; d=F+u[:,None]*R+v[:,None]*U; d/=np.linalg.norm(d,axis=1,keepdims=True); return np.broadcast_to(E,d.shape).copy(),d
def project(p,W,H):
    q=np.atleast_2d(p)-E; z=q@F; s=np.tan(np.radians(FOV)/2); zz=np.maximum(z,.1); return np.c_[(q@R/zz/s+1)*W/2,(1-q@U/zz/s*W/H)*H/2,z]
