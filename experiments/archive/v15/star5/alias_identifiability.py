"""Two-frequency alias ambiguity: deterministic arithmetic/analytic-sampling checks.
Not a camera experiment. NumPy only. Pixel pitch=1, full-fill aperture.
"""
import argparse,json,math
from pathlib import Path
import numpy as np

def center(nu,d): return np.exp(-2j*np.pi*nu*d)
def direction(nu,d): return center(nu,d)*np.expm1(2j*np.pi*d)
def radius(d,rho): return 2*rho*abs(np.sin(np.pi*d))
def ratio(nu,d,a): return center(nu,d)+a*direction(nu,d)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    checks=0
    def ck(cond):
        nonlocal checks
        assert bool(cond)
        checks+=1
    for nu in [.15,.3,.4,.45]:
        for d in [-.45,-.2,0,.15,.4]:
            for rho in [0,.01,.1,.3]:
                for a in [0,rho,-rho,1j*rho]:
                    z=ratio(nu,d,a)
                    ck(abs(z-center(nu,d))<=radius(d,rho)+1e-12)
                    if d!=0:
                        ck(abs((z-center(nu,d))/direction(nu,d)-a)<1e-12)
    # Fixed pure-low-frequency first world and 0.05 px-separated second world.
    nu=.4; d0=.2;d1=.25;rho=.1;c=.1
    z=ratio(nu,d0,0); a1=(z-center(nu,d1))/direction(nu,d1)
    ck(abs(a1)<=rho);ck(abs(z-ratio(nu,d1,a1))<1e-12)
    # Independent Gauss-Legendre integration of continuous pre-aperture radiance.
    n=np.arange(-32,33); nodes,w=np.polynomial.legendre.leggauss(32);x=n[:,None]+nodes[None,:]/2
    def pixels(d,a):
        b0=c*(1-a)/np.sinc(nu); b1=c*a/np.sinc(nu-1)
        ck(abs(b0)+abs(b1)<.5) # sufficient nonnegative and <=1 at all x
        def sample(shift):
            rad=.5+np.real(b0*np.exp(2j*np.pi*nu*(x-shift))+b1*np.exp(2j*np.pi*(nu-1)*(x-shift)))
            return rad @ (w/2)
        return sample(0),sample(d)
    r0,t0=pixels(d0,0);r1,t1=pixels(d1,a1)
    refdiff=float(np.max(abs(r0-r1)));tardiff=float(np.max(abs(t0-t1)))
    ck(refdiff<1e-12);ck(tardiff<1e-12)
    # All points evaluated on fixed positive-displacement grid. No claim of
    # complete continuous root isolation; endpoints reported at grid resolution.
    grid=np.linspace(0,.5,50001); intervals=[]
    for rr in [0,.01,.025,.05,.1]:
        ok=np.abs(z-center(nu,grid))<=radius(grid,rr)+1e-13
        ids=np.flatnonzero(ok);ck(len(ids)>0);ck(np.any(np.isclose(grid[ids],d0,atol=1e-12)))
        starts=ids[np.r_[True,np.diff(ids)>1]];ends=ids[np.r_[np.diff(ids)>1,True]]
        intervals.append(dict(rho=rr,components=[[float(grid[s]),float(grid[e])] for s,e in zip(starts,ends)]))
    # Exact disk intersection criterion and constructive point on line of centers.
    pairs=0
    for p0 in [.05,.1,.2,.3,.4]:
        for p1 in [.05,.1,.2,.3,.4]:
            for rr in [0,.01,.05,.1,.3]:
                m0,m1=center(nu,p0),center(nu,p1);r0r,r1r=radius(p0,rr),radius(p1,rr)
                dist=abs(m0-m1);overlap=dist<=r0r+r1r+1e-12
                if overlap:
                    zz=m0 if dist==0 else m0+(m1-m0)*min(1,r0r/dist)
                    ck(abs(zz-m0)<=r0r+1e-12 and abs(zz-m1)<=r1r+1e-12)
                else:
                    ck(dist>r0r+r1r)
                pairs+=1
    # Known calibration shift identifies a; additive error amplification.
    cal=[]
    for s in [.01,.05,.1,.25,.5]:
        recovered=(ratio(nu,s,a1)-center(nu,s))/direction(nu,s)
        ck(abs(recovered-a1)<1e-12)
        cal.append(dict(shift=s,error_gain=1/abs(direction(nu,s))))
    out=dict(checks=checks,pair_cases=pairs,nu=nu,alias_frequency=nu-1,displacements=[d0,d1],rho=rho,alias_ratio_abs=float(abs(a1)),alias_ratio=[float(a1.real),float(a1.imag)],max_reference_diff=refdiff,max_target_diff=tardiff,lower_bound=abs(d1-d0)/2,tolerance=.1/8.3,grid_step=.00001,feasible_grid_intervals=intervals,calibration=cal,numpy=np.__version__)
    with open(args.out,'x') as f:json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
