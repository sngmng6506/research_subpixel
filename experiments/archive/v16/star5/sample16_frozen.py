"""Frozen Sample16 commanded-position screening, no test labels in registration."""
import argparse, hashlib, io, json, re, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fft import rfft, irfft, rfftfreq
from scipy.optimize import minimize_scalar
GRID=np.linspace(-1.25,1.25,101); STEP=.025; P=48
EXPECTED='55b1c75d254367054fdbb3c5159886688358ddf7593416dc7dcc0642b9fe3a54'
def sha(b): return hashlib.sha256(b).hexdigest()
def load(path):
 with zipfile.ZipFile(path) as outer:
  blob=outer.read('2D-Challenge 1.0/Sample16.zip'); assert sha(blob)==EXPECTED
 with zipfile.ZipFile(io.BytesIO(blob)) as z:
  names=sorted(n for n in z.namelist() if n.endswith('.tif'))
  assert [int(re.search(r'test1-(\d+)',n)[1]) for n in names]==list(range(0,51,5))
  images=np.stack([np.array(Image.open(io.BytesIO(z.read(n)))) for n in names]); assert images.shape==(11,325,487) and images.dtype==np.uint8
  book=z.read('Sample16/Stage position information.xlsx'); manifest={n:sha(z.read(n)) for n in z.namelist()}
 with zipfile.ZipFile(io.BytesIO(book)) as w:
  ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
  root=ET.fromstring(w.read('xl/worksheets/sheet1.xml')); cells={c.get('r'):c.find('s:v',ns).text for c in root.findall('.//s:c',ns) if c.find('s:v',ns) is not None}
  ss=[''.join(t.text or '' for t in a.findall('.//s:t',ns)) for a in ET.fromstring(w.read('xl/sharedStrings.xml')).findall('s:si',ns)]
  assert 'commanded stage position' in ss[int(cells['A1'])] and '0.00084' in ss[int(cells['A2'])]
  y=np.array([float(cells[f'A{i}']) for i in range(4,15)]); assert np.all(np.diff(y)>0)
 return images,y-y[0],manifest

def patches(a):
 h,w=a.shape[-2:]; return np.stack([a[..., y-P//2:y+P//2,x-P//2:x+P//2].reshape(*a.shape[:-2],P*P) for y in (h//4,h//2,3*h//4) for x in (w//4,w//2,3*w//4)],axis=-2)
def norm(a):
 d=a-a.mean(-1,keepdims=True); n=np.linalg.norm(d,axis=-1,keepdims=True)
 if np.any(n<=1e-10):raise ValueError('flat patch')
 return d/n

def shift(F,w,u):
 p=np.exp(-2j*np.pi*rfftfreq(w)*u)
 if w%2==0:p[-1]=np.cos(np.pi*u)
 return irfft(F*p,n=w,axis=-1)
def estimate(ref,targets):
 w=ref.shape[-1]; F=rfft(ref.astype(float),axis=-1); p=np.stack([norm(patches(shift(F,w,u))) for u in GRID]); t=norm(patches(targets.astype(float)))
 s=np.einsum('gpd,fpd->fpg',p,t,optimize=True); i=s.argmax(-1); j=np.clip(i,1,len(GRID)-2)
 l,m,r=[np.take_along_axis(s,(j+k)[...,None],-1)[...,0] for k in (-1,0,1)]; den=l-2*m+r; valid=(i==j)&(den<0)
 z=GRID[i]+STEP*np.clip(np.divide(.5*(l-r),den,out=np.zeros_like(den),where=valid),-1,1)
 return z,int(np.sum(i!=j)),int(np.sum((i==j)&(den>=0)))
def selftest():
 for w in (160,161):
  rng=np.random.default_rng(w); a=rng.normal(size=(160,w));F=rfft(a,axis=-1); truth=np.array([-.6,0,.37]); t=np.stack([shift(F,w,u) for u in truth]); z,b,n=estimate(a,t); assert b==n==0 and np.max(abs(z-truth[:,None]))<.0002
 try: estimate(np.ones((160,161)),np.ones((1,160,161)))
 except ValueError: pass
 else:raise AssertionError('flat input accepted')
 return 3

def metrics(x,y):
 e=x-y; a=abs(e); return dict(n=len(e),mae_px=float(a.mean()),bias_px=float(e.mean()),p95_px=float(np.quantile(a,.95)),max_px=float(a.max()),fail_tight=int(sum(a>.1/8.3)),fail_005=int(sum(a>.05)))
def main():
 p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,default=Path('sample16.json'));a=p.parse_args(); checks=selftest(); im,y,manifest=load(a.archive)
 x,b,n=estimate(im[0],im[1:]); v,bv,nv=estimate(im[0].T,im[1:].transpose(0,2,1)); assert b==n==bv==nv==0
 # registration finished before labels enter calibration
 m=x.mean(1); med=np.median(x,axis=1); t=np.arange(1,9); cal1=np.array([9]); cal2=np.array([0,9]); assert not set(t)&set(cal2)
 scale=float(y[10]/m[9]); slope,intercept=np.linalg.lstsq(np.column_stack([m[cal2],np.ones(2)]),y[1:][cal2],rcond=None)[0]
 methods={'B0':m,'median':med,'B1':scale*m,'B2':slope*m+intercept}; scores={k:metrics(z[t],y[1:][t]) for k,z in methods.items()}
 F=rfft(im[0].astype(float),axis=-1); tar=norm(patches(im[2].astype(float)))[0]; z=x[1,0]; opt=minimize_scalar(lambda u:-float(norm(patches(shift(F,im.shape[2],u)))[0]@tar),bounds=(z-STEP,z+STEP),method='bounded',options={'xatol':1e-10}); assert opt.success and abs(opt.x-z)<.0002
 report=dict(archive_sha256=sha(a.archive.read_bytes()),sample_sha256=EXPECTED,manifest=manifest,truth_commanded_relative_px=y.tolist(),test_frames=(t+1).tolist(),calibration_frames={'B1':[10],'B2':[1,10]},patch_x=x.tolist(),patch_y_transpose=v.tolist(),vertical_mean=v.mean(1).tolist(),predictions={k:z.tolist() for k,z in methods.items()},scale=scale,affine=[float(slope),float(intercept)],scores=scores,B0_all10=metrics(m,y[1:]),boundary=[b,bv],nonconcave=[n,nv],continuous_check=float(abs(opt.x-z)),software_checks=checks+2,notes='commanded positions only; retrospective single sequence; not a physical length certificate')
 a.out.write_text(json.dumps(report,indent=2)); print(json.dumps({k:report[k] for k in ('scores','B0_all10','scale','affine','vertical_mean','continuous_check','software_checks')},indent=2));print('per-frame truth and predictions',np.column_stack([y[1:],*methods.values()]))
if __name__=='__main__':main()
