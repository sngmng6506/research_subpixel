"""Conditional reference-only compression audit, no target labels."""
from information_audit import *
def main():
 p=json.loads((R/'pilot.json').read_text()); f=R.parent/'files'/'DIC_Challenge_Star_Noise_Ref.tif'; assert sha(f)==p['hashes']['ref']; ref=np.asarray(Image.open(f),float); c=spline_filter(ref); y=p['center_y']; records=[]
 dy,dx=np.mgrid[-14:15,-14:15]; dy=dy.ravel();dx=dx.ravel(); X=dx/14;Y=dy/14
 for x in p['xs']:
  a=ref[y+dy,x+dx];g=(map_coordinates(c,[y+dy+.001,x+dx],order=3,prefilter=False)-map_coordinates(c,[y+dy-.001,x+dx],order=3,prefilter=False))/.002
  Bs=[np.column_stack([np.ones(len(g)),a]+[g*t for t in terms]) for terms in [[X,Y],[X,Y,Y**2,Y**4],[X,Y,X**2,X*Y,Y**2]]]
  ss=[residual(g,B) for B in Bs]; Q=np.array([s/np.linalg.norm(s) for s in ss]); _,d,L=np.linalg.svd(Q,full_matrices=False); rank=int(sum(d>1e-10*d[0])); rec=dict(x=x,rank=rank,singular=d.tolist(),dimensions={})
  for k in range(1,rank+1):
   vals=[info(g,B,L[:k]) for B in Bs]; rates=[v[1]/v[0] for v in vals]; proj=[v[2] for v in vals]; assert all(-1e-9<=r<=t+1e-9<=1+2e-9 for r,t in zip(rates,proj));rec['dimensions'][str(k)]=dict(retention=rates,projection=proj)
  assert min(rec['dimensions'][str(rank)]['retention'])>1-1e-9; records.append(rec)
 out=dict(scope='per-center adaptive SVD of normalized efficient scores for three declared known model families, reference-only; no target fit; not shared fixed across textures',reference_sha256=sha(f),pilot_sha256=sha(R/'pilot.json'),source_sha256=sha(Path(__file__)),dependency_sha256=sha(R/'information_audit.py'),records=records)
 print('ranks',np.unique([r['rank'] for r in records],return_counts=True));
 for k in ['1','2','3']:
  a=np.array([r['dimensions'][k]['retention'] for r in records]);b=np.array([r['dimensions'][k]['projection'] for r in records]);print(k,'median per model',np.median(a,axis=0),'worst model median',np.median(a.min(axis=1)),'projection worst median',np.median(b.min(axis=1)), 'all >=.9',sum(a.min(axis=1)>=.9))
 print('singular medians',np.median([r['singular'] for r in records],axis=0));(R/'dimension_audit.json').write_text(json.dumps(out,allow_nan=False))
if __name__=='__main__':main()
