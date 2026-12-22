"""Download the Overture Maps layers of the film's area into ov.pkl (needs pyarrow and shapely)."""
import pyarrow.dataset as ds, pyarrow.fs as fs, pyarrow.compute as pc, pickle, time, sys
import shapely
S3=fs.S3FileSystem(anonymous=True, region='us-west-2')
rel=[f.base_name for f in S3.get_file_info(fs.FileSelector('overturemaps-us-west-2/release/'))]
rel=sorted(r for r in rel if r[0]=='2')[-1]; print(rel)
w,s,e,n=-87.632,41.8765,-87.615,41.8905
out={}
for th,ty in [('buildings','building'),('buildings','building_part'),('transportation','segment'),('base','water'),('base','land_use'),('base','land'),('base','infrastructure')]:
    t=time.time()
    d=ds.dataset(f'overturemaps-us-west-2/release/{rel}/theme={th}/type={ty}/',filesystem=S3,format='parquet')
    b=pc.field('bbox','xmin')
    f=(pc.field('bbox','xmin')<e)&(pc.field('bbox','xmax')>w)&(pc.field('bbox','ymin')<n)&(pc.field('bbox','ymax')>s)
    names=[c for c in ('id','geometry','height','num_floors','min_height','names','subtype','class','width_rules','has_parts','building_id','level','roof_shape') if c in d.schema.names]
    r=d.to_table(columns=names,filter=f).to_pylist()
    for x in r: x['geometry']=shapely.from_wkb(x['geometry'])
    out[ty]=r; print(ty,len(r),round(time.time()-t,1),flush=True)
    pickle.dump(out,open('ov.pkl','wb'))
