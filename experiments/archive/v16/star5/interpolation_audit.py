"""Matched local-support interpolation diagnostic; no independent physical truth.
Run OPENBLAS_NUM_THREADS=1 python interpolation_audit.py --out NEW.json.
Frozen before scores: 65x65 input, central 49x49 objective, same search grid and refinement.
Sample16 stage labels for one endpoint scale only, evaluate previous eight interior frames.
Synthetic periodic Fourier truth is favorable to Fourier; not an independent optical model.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import spline_filter1d,map_coordinates
from scipy.optimize import minimize_scalar
from sample16_frozen import load
ROOT=Path(__file__).parent
ARCHIVE=ROOT.parent/'files'/'2D-Challenge 1.0-20261201T080516Z-1-001.zip'
TOL=.1/8.3
G=np.linspace(-1.25,1.25,51); N=65; R=24
METHODS=('cubic_forward','cubic_midpoint','fourier_forward','fourier_midpoint')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
Y,X=np.mgrid[8:57,8:57]; FREQ=np.fft.rfftfreq(N)
def unit(a):
 b=a-a.mean();n=np.linalg.norm(b)
 if n<=1e-10:raise ValueError('flat')
 return b/n

def shift(a,d): # evaluate f(x+d)
 return np.fft.irfft(np.fft.rfft(a,axis=-1)*np.exp(2j*np.pi*FREQ*d),n=N,axis=-1)

def patch_sampler(a,kind):
 if kind=='fourier':
  f=np.fft.rfft(a[8:57],axis=-1)
  return lambda d:unit(np.fft.irfft(f*np.exp(2j*np.pi*FREQ*d),n=N,axis=-1)[:,8:57])
 c=spline_filter1d(a,order=3,axis=1,mode='mirror')
 # x-only cubic spline evaluation, no unintended vertical spline smoothing
 def get(d):
  x=X+d; i=np.floor(x).astype(int); t=x-i
  return unit(((1-t)**3*c[Y,i-1]+(3*t**3-6*t**2+4)*c[Y,i]+(-3*t**3+3*t**2+3*t+1)*c[Y,i+1]+t**3*c[Y,i+2])/6)
 return get

def fit(a,b,method):
 kind,mode=method.split('_'); f=patch_sampler(a,kind);g=patch_sampler(b,kind); aa=f(0)
 def loss(u):
  d=g(u)-aa if mode=='forward' else g(u/2)-f(-u/2)
  return float(np.sum(d*d))
 vals=np.array([loss(u) for u in G]); i=int(vals.argmin())
 if i in (0,len(G)-1):return None
 opt=minimize_scalar(loss,bounds=(G[i-1],G[i+1]),method='bounded',options={'xatol':1e-10})
 if not opt.success:return None
 return float(opt.x)

def selftest():
 rng=np.random.default_rng(158);a=rng.normal(size=(N,N));n=0
 for d in [-.63,0,.37]:
  b=shift(a,-d)
  for m in METHODS:
   u=fit(a,b,m);assert u is not None
   if m.startswith('fourier') or d==0:assert abs(u-d)<1e-6,(m,d,u)
   n+=1
 # Integer reproduction at samples, identical spatial support
 for k in ['cubic','fourier']:
  assert np.max(abs(patch_sampler(a,k)(0)-unit(a[8:57,8:57])))<1e-12;n+=1
 return n

def metric(e):
 a=np.abs(e);return dict(n=len(a),mae=float(a.mean()),rmse=float(np.sqrt(np.mean(a*a))),max=float(a.max()),success=int(sum(a<=TOL)))

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();assert not args.out.exists();assert sha(ARCHIVE)=='99ae69b06dd7a679d49cda75f3307f6edb8cd4fcb07aba91463c2fd341e53267';assert sha(ROOT/'sample16_frozen.py')=='79b231327a5cff1b2522a124d7c9bc2f91c3ba9531d9141ab4f0217e9733ef3f'
 checks=selftest();im,truth,manifest=load(ARCHIVE);h,w=im.shape[1:];coords=[(y,x) for y in (h//4,h//2,3*h//4) for x in (w//4,w//2,3*w//4)];patches=np.stack([im[:,y-32:y+33,x-32:x+33] for y,x in coords],axis=1).astype(float)
 ds=np.array([-.9,-.7,-.5,-.3,-.1,.1,.3,.5,.7,.9]); results={};print('checks',checks,flush=True)
 # Exact periodic DFT translation of real reference texture; no new noise or quantization
 for m in METHODS:
  z=np.array([[fit(a,shift(a,-d),m) for a in patches[0]] for d in ds],float);assert np.isfinite(z).all();results[m]={'synthetic':metric((z-ds[:,None]).ravel()),'synthetic_estimates':z.tolist()}
  z=np.array([[fit(a,b,m) for a,b in zip(patches[0],targets)] for targets in patches[1:]],float);assert np.isfinite(z).all();avg=z.mean(1);sc=float(truth[-1]/avg[-1]);pred=sc*avg;results[m].update(stage=metric(pred[1:9]-truth[2:10]),scale=sc,raw=avg.tolist(),calibrated=pred.tolist(),patch_estimates=z.tolist(),raw_patch_spread_median=float(np.median(z.std(axis=1))))
  print(m,{k:v for k,v in results[m].items() if k in ('synthetic','stage','scale','raw_patch_spread_median')},flush=True)
 out=dict(checks=checks,truth=truth.tolist(),synthetic_truth=ds.tolist(),coordinates=coords,source_sha256=sha(Path(__file__)),archive_sha256=sha(ARCHIVE),methods=results,tolerance=TOL);args.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
