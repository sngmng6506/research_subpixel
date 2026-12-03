"""Exact coefficient-model disks for a finite alias group; deterministic checks."""
import json, argparse
from pathlib import Path
import numpy as np


def disk(H, f, c, E, d):
    H = np.asarray(H, complex)
    f = np.asarray(f, float)
    if H.ndim != 1 or H.shape != f.shape or not np.all(np.isfinite(H)) or not np.all(np.isfinite(f)) or not np.isfinite(c) or not np.isfinite(E) or E < 0:
        raise ValueError('invalid input')
    S = np.vdot(H,H).real
    if S == 0:
        if c != 0: raise ValueError('infeasible reference')
        return 0j, 0., np.zeros_like(H), np.zeros_like(H)
    B0 = H.conj()*c/S
    remaining = E**2 - abs(c)**2/S
    if remaining < -1e-13*max(E**2, abs(c)**2/S): raise ValueError('infeasible reference')
    a = H*np.exp(-2j*np.pi*f*d)
    q = a.conj()-H.conj()*(H@a.conj())/S
    radius = np.sqrt(max(remaining,0))*np.linalg.norm(q)
    direction = q/np.linalg.norm(q)*np.sqrt(max(remaining,0)) if np.linalg.norm(q)>1e-14*np.sqrt(S) else np.zeros_like(q)
    return a@B0, float(radius), B0, direction


def transfer(f,cutoff):
    u = np.minimum(abs(np.asarray(f))/cutoff,1)
    return 2/np.pi*(np.arccos(u)-u*np.sqrt(1-u*u))*np.sinc(f)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); args=p.parse_args()
    rng=np.random.default_rng(160); checks=0; worst=0.
    # Test extremizers and random feasible interior against analytic disk, including complex OTFs.
    for n in [1,2,3,5]:
        f=.4+np.arange(n)-n//2
        for _ in range(30):
            H=rng.normal(size=n)+1j*rng.normal(size=n); E=.25
            B=rng.normal(size=n)+1j*rng.normal(size=n); B*=E*.7/np.linalg.norm(B)
            c=H@B; d=rng.uniform(-.9,.9)
            center,R,B0,v=disk(H,f,c,E,d); a=H*np.exp(-2j*np.pi*f*d)
            assert abs(a@B-center)<=R+1e-12; checks+=1
            for theta in [0,.7,2.3]:
                x=B0+v*np.exp(1j*theta)
                assert abs(H@x-c)<1e-12; checks+=1
                assert np.linalg.norm(x)<=E+1e-12; checks+=1
                e=abs(a@x-center-R*np.exp(1j*theta)); worst=max(worst,float(e))
                assert e<1e-12; checks+=1
    assert disk([0,0],[.4,-.6],0,.25,.2)[1]==0; checks+=1
    try: disk([0,0],[.4,-.6],.1,.25,.2)
    except ValueError: checks+=1
    else: raise AssertionError('zero transfer accepted')
    try: disk([1,0],[.4,-.6],.3,.25,.2)
    except ValueError: checks+=1
    else: raise AssertionError('infeasible reference accepted')
    assert disk([1,0],[.4,-.6],.1,.25,.2)[1]<1e-12; checks+=1
    assert disk([1,.5],[.4,-.6],.25*np.sqrt(1.25),.25,.2)[1]<1e-8; checks+=1
    # Hypothetical circular pupil; fixed underlying pure .4 tone and fixed energy bound.
    f=np.array([.4,-.6]); E=.25; d0=.2; grid=np.linspace(0,.5,50001); rows=[]
    for fc in [.5,.6,.65,.8,1.0]:
        H=transfer(f,fc); c=.15*H[0]; t=c*np.exp(-2j*np.pi*f[0]*d0)
        S=np.sum(H**2); phases=np.exp(-2j*np.pi*grid[:,None]*f)
        m=phases@(H**2); centers=c*m/S
        # Stable projected norm for the two-component case.
        R=np.sqrt(max(0,E**2-abs(c)**2/S))*abs(H[0]*H[1])/np.sqrt(S)*np.abs(phases[:,0]-phases[:,1])
        for i in [0,10000,20000,35000,50000]:
            C,rad,_,_=disk(H,f,c,E,grid[i]); assert abs(C-centers[i])<1e-12 and abs(rad-R[i])<1e-12; checks+=1
        mask=np.abs(t-centers)<=R+1e-13; assert mask[20000]; checks+=1
        g=grid[mask]; rows.append(dict(cutoff=fc,H=H.tolist(),reference=float(c),grid_min=float(g.min()),grid_max=float(g.max()),radius=float((g.max()-g.min())/2),count=int(mask.sum())))
    # OTF alone: near-cancellation at fixed nonzero optics, bounded nonnegative two-tone radiance.
    H=transfer(f,1.); A1=.03*min(H); cancellations=[]
    for c in [1e-3,1e-4,1e-5,1e-6]:
        B=np.array([(c-A1)/H[0],A1/H[1]]); assert sum(abs(B))<=.5 and np.linalg.norm(B)<=E; checks+=1
        assert abs(H@B-c)<1e-14; checks+=1
        cancellations.append(dict(c=c,alias_ratio=float(A1/c),object_coefficients=B.tolist()))
    out=dict(seed=160,checks=checks,max_boundary_error=worst,energy_bound=E,truth=d0,grid_step=.00001,circular_pupil=rows,cancellation=cancellations,numpy=np.__version__)
    Path(args.out).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); print(json.dumps(out,indent=2))

if __name__=='__main__': main()
