"""Stage B spectrum comparator, periodic patch model; not IC-GN paper reproduction."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dic_budget import EXPOSURES, AVERAGES, sequence
from dic_fourier_baseline import evaluate

PHASE = np.linspace(-.5, .5, 1025)
METHODS = ('parabola', 'linear_exact', 'parabola_spectrum', 'linear_spectrum')


def segment(A, B, C, D, E):
    """Maximize (A+B*t)/sqrt(C+2*D*t+E*t^2), 0<=t<=.5."""
    A, B, C, D, E = np.broadcast_arrays(A, B, C, D, E)
    den = B*D-A*E
    t = np.divide(A*D-B*C, den, out=np.zeros_like(A), where=abs(den)>1e-14)
    ts = np.stack([np.zeros_like(t), np.full_like(t,.5), np.clip(t,0,.5)])
    var = C+2*D*ts+E*ts**2
    score = np.divide(A+B*ts, np.sqrt(np.maximum(var,0)), out=np.full_like(ts,-np.inf), where=var>1e-14)
    i = np.argmax(score,axis=0)[None,...]
    return np.take_along_axis(ts,i,axis=0)[0], np.take_along_axis(score,i,axis=0)[0]


def phase_map(patch):
    a = patch-patch.mean()
    power = np.sum(abs(np.fft.fft(a,axis=1))**2,axis=0)
    if power.sum()<=1e-10: raise ValueError('flat patch')
    # Even-width Nyquist bin has no unique real continuous extension: exclude in model only.
    nyquist = float(power[len(power)//2]/power.sum()) if len(power)%2==0 else 0.
    if len(power)%2==0: power[len(power)//2]=0
    if power.sum()<=1e-10: return None,None,nyquist
    power /= power.sum()
    w = 2*np.pi*np.fft.fftfreq(len(power))
    R = lambda d: np.cos(np.asarray(d)[...,None]*w)@power
    C,L,H = R(PHASE),R(PHASE+1),R(PHASE-1)
    r1 = float(R(1.))
    if 1-r1<1e-10: return None,None,nyquist
    den=2*(2*C-L-H)
    par = np.clip(np.divide(H-L,den,out=np.zeros_like(C),where=(den>1e-14)&(C>=np.maximum(L,H)-1e-12)),-.5,.5)
    tl,sl=segment(C,L-C,1.,r1-1,2*(1-r1))
    tr,sr=segment(C,H-C,1.,r1-1,2*(1-r1))
    lin=np.where(sr>sl,tr,-tl)
    return par,lin,nyquist


def invert(offset, mapping):
    # Do not invent an inverse for a folded or flat response; leave estimate unchanged.
    if mapping is None or not np.isfinite(mapping).all() or np.any(np.diff(mapping)<=1e-10):
        return float(offset),False
    if offset < mapping[0]-1e-10 or offset > mapping[-1]+1e-10:
        return float(offset),False
    return float(np.interp(offset,mapping,PHASE)),True


def local(ref,img):
    """Fixed patch with 3-pixel coarse-search margin plus one neighbor each side."""
    a=(ref-ref.mean()).ravel(); n=np.linalg.norm(a)
    if n<1e-10: raise ValueError('flat reference')
    a/=n
    w=ref.shape[1]
    b=np.stack([img[:,i:i+w].ravel() for i in range(9)],axis=0)
    b-=b.mean(axis=1,keepdims=True)
    norms=np.linalg.norm(b,axis=1)
    z=np.divide(b@a,norms,out=np.full(9,-np.inf),where=norms>1e-10)
    if not np.isfinite(z[1:8]).any(): raise ValueError('flat target')
    k=1+int(np.argmax(z[1:8])); d=k-4
    # Allow exactly same +/- .5 range even at coarse search endpoints.
    c,l,h=z[k],z[k-1],z[k+1]; den=2*(2*c-l-h)
    par=float(np.clip((h-l)/den,-.5,.5)) if np.isfinite([c,l,h]).all() and c>=max(l,h) and den>1e-14 else 0.
    cand=[(0.,c)]
    for j,sign in [(k-1,-1),(k+1,1)]:
        v=b[j]-b[k]; t,s=segment(a@b[k],a@v,b[k]@b[k],b[k]@v,v@v)
        cand.append((float(sign*t),float(s)))
    lin=max(cand,key=lambda q:q[1])[0]
    return d,par,lin


def prepare(ref):
    if ref.ndim!=2 or min(ref.shape)<128 or not np.isfinite(ref).all(): raise ValueError('invalid reference')
    h,w=ref.shape; out=[]
    for cy in (h//4,h//2,3*h//4):
        for cx in (w//4,w//2,3*w//4):
            p=ref[cy-24:cy+24,cx-24:cx+24]; par,lin,ny=phase_map(p)
            out.append((cy,cx,p,par,lin,ny))
    return out


def estimate(ref,img,prepared):
    if ref.shape!=img.shape or not np.isfinite(img).all(): raise ValueError('invalid target')
    rows=[]; used=[0,0]
    for cy,cx,p,parmap,linmap,ny in prepared:
        d,p0,l0=local(p,img[cy-24:cy+24,cx-28:cx+28])
        p1,ok=invert(p0,parmap); used[0]+=ok
        l1,ok=invert(l0,linmap); used[1]+=ok
        rows.append([d+p0,d+l0,d+p1,d+l1])
    return np.median(rows,axis=0),used


def self_test():
    # Independently sampled analytic 48-periodic field; no tested interpolator generates target.
    y,x=np.mgrid[:192,:192]
    f=lambda x:.5+.14*np.sin(2*np.pi*(5*x/48+y/48))+.12*np.cos(2*np.pi*(11*x/48-2*y/48))+.06*np.sin(2*np.pi*17*x/48)
    ref=f(x); prep=prepare(ref); errs=[]
    for d in [-1.37,-.23,.0,.23,.37,1.23]:
        img=1.2*f(x-d)+.07; p,used=estimate(ref,img,prep)
        assert used==[9,9],used
        assert np.max(abs(p[2:]-d))<1e-5,(d,p)
        errs.append((p-d).tolist())
    # Compare modeled response with directly sampled target patches, both signed phases.
    for p in [-.45,-.2,.2,.45]:
        cy,cx,a,pm,lm,_=prep[0]; im=f(x-p); d,par,lin=local(a,im[cy-24:cy+24,cx-28:cx+28])
        assert d==0 and abs(par-np.interp(p,PHASE,pm))<1e-6 and abs(lin-np.interp(p,PHASE,lm))<1e-6
    assert invert(.1,np.zeros_like(PHASE))==(.1,False)
    assert invert(.6,PHASE)==(.6,False)
    try: phase_map(np.ones((48,48)))
    except ValueError: pass
    else: raise AssertionError('flat accepted')
    return {'synthetic_only':True,'errors_px':errs,'methods':METHODS,'checks':['independent periodic shift/gain/offset','direct spectral response agreement','ambiguous inverse fallback','out-of-range fallback','flat rejection']}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path);p.add_argument('--output',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test: print(json.dumps(self_test(),indent=2));return
    if not a.root or not a.output or a.output.exists():p.error('root and new output required')
    report={'stage':'B_spectrum_comparator','methods':METHODS,'source_sha256':{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ['dic_spectrum_baseline.py','dic_budget.py','dic_fourier_baseline.py']},'conditions':{}}
    for e in EXPOSURES:
        for n in AVERAGES:
            image,um,px=sequence(a.root/e/n); ref=image(0); prep=prepare(ref); rows=[np.zeros(4)]; counts=[]
            for i in range(1,46):
                v,k=estimate(ref,image(i),prep); rows.append(v);counts.append(k)
            arr=np.vstack(rows);report['conditions'][e+'/'+n]={'reference_um':um.tolist(),'estimates_px':arr.tolist(),'inverse_used_patch_counts':counts,'nyquist_power_fractions':[p[-1] for p in prep],'budget':{m:evaluate(arr[:,i],um) for i,m in enumerate(METHODS)}}
    with a.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')

if __name__=='__main__':main()
