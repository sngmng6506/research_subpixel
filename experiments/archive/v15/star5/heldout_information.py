"""Reference-only held-out nuisance audit; deterministic, no displacement labels."""
from information_audit import *

def main():
 p=json.loads((R/'pilot.json').read_text()); f=R.parent/'files'/'DIC_Challenge_Star_Noise_Ref.tif'; assert sha(f)==p['hashes']['ref']; ref=np.asarray(Image.open(f),float); c=spline_filter(ref); y=p['center_y']; records=[]
 dy,dx=np.mgrid[-14:15,-14:15]; dy=dy.ravel();dx=dx.ravel(); X=dx/14;Y=dy/14
 # Fixed before calculation: known models from v14.8; held-out union, odd cubic, full cubic plus vertical quartic.
 terms={'affine':[X,Y],'even4':[X,Y,Y**2,Y**4],'quadratic':[X,Y,X**2,X*Y,Y**2], 'union':[X,Y,X**2,X*Y,Y**2,Y**4], 'odd3':[X,Y,Y**3], 'extended':[X,Y,X**2,X*Y,Y**2,Y**4,X**3,X**2*Y,X*Y**2,Y**3]}
 checks=0
 for x in p['xs']:
  a=ref[y+dy,x+dx];g=(map_coordinates(c,[y+dy+.001,x+dx],order=3,prefilter=False)-map_coordinates(c,[y+dy-.001,x+dx],order=3,prefilter=False))/.002
  Bs={n:np.column_stack([np.ones(len(g)),a]+[g*t for t in ts]) for n,ts in terms.items()}; ss={n:residual(g,B) for n,B in Bs.items()}; I={n:float(s@s) for n,s in ss.items()}; assert min(I.values())>0
  Q=np.array([ss[n]/np.sqrt(I[n]) for n in ['affine','even4','quadratic']]); _,d,L=np.linalg.svd(Q,full_matrices=False);assert d[-1]>1e-10*d[0]
  # Union-aware and extended oracle scores are unit-response fixed estimators, not fitted on target.
  wu=ss['union']/I['union']; we=ss['extended']/I['extended']; assert abs(wu@g-1)<1e-10 and abs(we@g-1)<1e-10
  assert np.max(np.abs(wu@Bs['union']))<1e-9 and np.max(np.abs(we@Bs['extended']))<1e-9; checks+=4
  rec={'x':x,'relative_union_information':I['union']/I['affine'],'relative_extended_information':I['extended']/I['affine'],'models':{},'odd3_leakage':float(wu@(g*Y**3))}
  for n,B in Bs.items():
   rates={}
   for name,A in [('known3',L),('union1',wu[None,:]),('union4',np.vstack([L,wu])),('extended1',we[None,:])]:
    full,comp,proj=info(g,B,A); rate=comp/full; assert -1e-9<=rate<=1+1e-9 and rate<=proj+1e-9; checks+=1;rates[name]=rate
   assert abs(rates['extended1']-I['extended']/I[n])<1e-9; checks+=1
   rec['models'][n]=rates
  assert abs(rec['models']['union']['union1']-1)<1e-9 and abs(rec['models']['union']['union4']-1)<1e-9;checks+=2
  records.append(rec)
 summary={n:{k:dict(median=float(np.median(v)),min=float(min(v)),max=float(max(v)),zero=int(sum(np.array(v)<1e-10))) for k in records[0]['models'][n] for v in [[r['models'][n][k] for r in records]]} for n in terms}
 extra={k:dict(median=float(np.median(v)),min=float(min(v)),max=float(max(v))) for k in ['relative_union_information','relative_extended_information','odd3_leakage'] for v in [[abs(r[k]) for r in records]]}
 out=dict(scope='same Star5 reference, fixed linearized iid unit noise, held-out nuisance columns not held-out scenes, no target estimates or labels',reference_sha256=sha(f),pilot_sha256=sha(R/'pilot.json'),dependency_sha256=sha(R/'information_audit.py'),source_sha256=sha(Path(__file__)),checks=checks,summary=summary,extra=extra,records=records); (R/'heldout_information.json').write_text(json.dumps(out,allow_nan=False));print(json.dumps(dict(checks=checks,summary=summary,extra=extra),indent=2))
if __name__=='__main__':main()
