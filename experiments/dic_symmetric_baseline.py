"""Stage B matched-grid symmetric interpolation / fixed Gaussian prefilter.
Not a reproduction of Liu et al. (2023). No new labels used by registration.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from dic_budget import EXPOSURES, AVERAGES, sequence
from dic_fourier_baseline import evaluate

GRID = np.arange(-64, 65)/128
METHODS = ('one_sided', 'midpoint', 'gaussian_one_sided', 'gaussian_midpoint')


def zncc(a, b):
    a = a-a.mean(axis=0); b = b-b.mean(axis=0)
    den = np.linalg.norm(a, axis=0)*np.linalg.norm(b, axis=0)
    return np.divide(np.sum(a*b, axis=0), den, out=np.full(den.shape, -np.inf), where=den>1e-10)


def sample(strip, cols, offsets):
    x = cols[:, None]+offsets[None, :]
    i = np.floor(x).astype(int); t = x-i
    if i.min()<0 or i.max()+1>=strip.shape[1]:
        raise ValueError('insufficient support')
    return ((1-t)*strip[:, i]+t*strip[:, i+1]).reshape(-1, len(offsets))


def refine(a, b, cols, d, midpoint):
    x = sample(a, cols, -GRID/2 if midpoint else np.zeros_like(GRID))
    y = sample(b, cols, d+GRID/2 if midpoint else d+GRID)
    z = zncc(x, y)
    if not np.isfinite(z).any(): raise ValueError('unobservable patch')
    return float(d+GRID[np.argmax(z)])


def estimate(ref, img):
    if ref.shape!=img.shape or ref.ndim!=2 or min(ref.shape)<128 or not np.isfinite(ref).all() or not np.isfinite(img).all():
        raise ValueError('invalid image pair')
    h,w = ref.shape; q = np.arange(-24,24); integer = np.arange(-3,4)
    out=[]
    for a,b in [(ref,img),(gaussian_filter(ref,.8),gaussian_filter(img,.8))]:
        rows=[]
        for cy in (h//4,h//2,3*h//4):
            for cx in (w//4,w//2,3*w//4):
                cols=cx+q; A=a[cy+q,:]; B=b[cy+q,:]
                z=zncc(sample(A,cols,np.zeros(7)),sample(B,cols,integer))
                if not np.isfinite(z).any():raise ValueError('unobservable coarse patch')
                d=int(integer[np.argmax(z)])
                rows.append([refine(A,B,cols,d,False),refine(A,B,cols,d,True)])
        out.extend(np.median(rows,axis=0).tolist())
    return np.asarray(out)


def self_test():
    y,x=np.mgrid[:192,:192]
    f=lambda x:.5+.16*np.sin(2*np.pi*(5*x/48+y/48))+.12*np.cos(2*np.pi*(11*x/48-2*y/48))
    ref=f(x); errs=[]
    for d in [-1.25,-.25,0.,.25,1.25]:
        z=estimate(ref,1.2*f(x-d)+.07)
        assert np.max(abs(z-d))<.15,(d,z)
        errs.append((z-d).tolist())
    assert np.array_equal(estimate(ref,ref),np.zeros(4))
    cols=np.arange(72,120); A=ref[72:120,:]; B=f(x-.25)[72:120,:]
    assert refine(A,B,cols,0,True)==-refine(B,A,cols,0,True)
    try:estimate(np.ones_like(ref),ref)
    except ValueError:pass
    else:raise AssertionError('flat patch accepted')
    u=np.linspace(0,1.1,46); labels=8.2*u; before=evaluate(u,labels); labels[2::2]+=100; after=evaluate(u,labels)
    assert all(before[k]['policies'][m]['coefficients']==after[k]['policies'][m]['coefficients'] for k in before for m in before[k]['policies'])
    return {'checks':['signed shift smoke','identity','midpoint symmetry at fixed integer alignment','flat rejection','held-out label isolation'],'synthetic_only':True,'errors_px':errs}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--root',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.self_test:print(json.dumps(self_test(),indent=2));return
    if not a.root or not a.output or a.output.exists():p.error('root and new output required')
    report={'stage':'B_symmetric_comparator','methods':METHODS,'grid_step_px':1/128,'gaussian_sigma_px':.8,'source_sha256':{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ['dic_symmetric_baseline.py','dic_budget.py','dic_fourier_baseline.py']},'conditions':{}}
    for e in EXPOSURES:
        for n in AVERAGES:
            image,um,px=sequence(a.root/e/n);ref=image(0);arr=np.vstack([np.zeros(4)]+[estimate(ref,image(i)) for i in range(1,46)])
            report['conditions'][e+'/'+n]={'reference_um':um.tolist(),'estimates_px':arr.tolist(),'budget':{m:evaluate(arr[:,i],um) for i,m in enumerate(METHODS)}}
    with a.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')

if __name__=='__main__':main()
