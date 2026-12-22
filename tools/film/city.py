"""Buildings, streets, trees and lamps around Michigan Avenue, from ov.pkl (written by fetch.py), in local metres."""
import pickle, numpy as np, shapely, sys
from shapely.ops import unary_union
from shapely.geometry import box, Point, LineString, Polygon
from propagon.scene import enu_from_latlon, triangulate, Scene
O=(41.8835,-87.6245); ov=pickle.load(open('ov.pkl','rb'))
def T(g): return shapely.transform(g,lambda c:np.c_[enu_from_latlon(c[:,1],c[:,0],O)])
def polys(g): return [q for q in getattr(g,'geoms',[g]) if q.geom_type=='Polygon']
BOX=box(-420,-420,420,420)
def blds():
    parents={r['id'] for r in ov['building'] if r.get('has_parts')}
    have={r['building_id'] for r in ov['building_part']}
    out=[]
    for r in ov['building']+ov['building_part']:
        if r['id'] in parents and r['id'] in have: continue
        for q in polys(T(r['geometry'])):
            if not BOX.contains(q.centroid): continue
            h=r['height'] or (r['num_floors'] or 0)*3.6
            if not h:
                h=10.0 if q.area>150 else 3.5
            b=r.get('min_height') or 0.
            if h<=b: continue
            q=q.simplify(.15)
            out.append(dict(poly=q,h=float(h),b=float(b),known=bool(r['height'] or r['num_floors']),name=(r.get('names') or {}).get('primary') if r.get('names') else None))
    return out
B=blds()
def roads():
    R=[]
    for r in ov['segment']:
        if r['subtype']=='road' and r['class'] in('primary','secondary','tertiary','residential','trunk','unclassified','service'):
            g=T(r['geometry'])
            if g.intersects(BOX): R.append((r['class'],g))
    return R
RD=roads()
trees=np.array([T(r['geometry']).coords[0][:2] for r in ov['land'] if r['class']=='tree'])
lamps=np.array([T(r['geometry']).coords[0][:2] for r in ov['infrastructure'] if r['class']=='street_lamp'])
