"""Fixed v162 Sample3-7 pairs; joint 2D translation, 65px crop, Hann square
bands .15/.50 or cubic central49 ZNSSD. Common 11x11 grid and bounded
L-BFGS-B. No label tuning; comparison to frozen axiswise outputs."""
import io,json,hashlib,zipfile,argparse
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import spline_filter,map_coordinates,gaussian_filter
from scipy.optimize import minimize
import lowband_transfer as prev
R=Path(__file__).parent; N=65; G=np.linspace(-1.25,1.25,11); TOL=.1/8.3
F=np.fft.fftfreq(N); FY,FX=np.meshgrid(F,F,indexing='ij'); Y,X=np.mgrid[8:57,8:57]
W=np.outer(np.hanning(N),np.hanning(N)); P=np.exp(2j*np.pi*G[:,None]*F)
METHODS=prev.METHODS
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def unit(a):
    a=a-a.mean(); n=np.linalg.norm(a)
    if n<1e-10: raise ValueError('flat')
    return a/n

def fit(a,b,m):
    try: aa=unit(a[8:57,8:57]); unit(b[8:57,8:57])
    except ValueError:return [None,None]
    gy,gx=np.gradient(a[8:57,8:57]); j=np.stack([gx.ravel(),gy.ravel()],1); s=np.linalg.svd(j,compute_uv=False)
    if s[0]<1e-10 or s[1]<1e-8*s[0]:return [None,None]
    if m=='cubic':
        c=spline_filter(b,order=3,mode='mirror')
        def loss(d):
            try: v=unit(map_coordinates(c,[Y+d[1],X+d[0]],order=3,prefilter=False,mode='mirror'));return float(np.sum((v-aa)**2))
            except ValueError:return 4.
        grid=np.array([[loss((x,y)) for x in G] for y in G]); jac=None
    else:
        band=.15 if m=='hann15' else .50
        mask=(abs(FX)<=band)&(abs(FY)<=band)&((FX!=0)|(FY!=0))
        A=np.fft.fft2((a-a.mean())*W)*mask; B=np.fft.fft2((b-b.mean())*W)*mask
        norm=np.linalg.norm(A)*np.linalg.norm(B)
        if norm<1e-10:return [None,None]
        C=A.conj()*B/norm; grid=-np.real(P@C@P.T)
        f=FX[mask];g=FY[mask];c=C[mask]
        def loss(d):
            v=c*np.exp(2j*np.pi*(f*d[0]+g*d[1]));return -float(v.real.sum())
        def jac(d):
            v=c*np.exp(2j*np.pi*(f*d[0]+g*d[1]));return 2*np.pi*np.array([np.sum(f*v.imag),np.sum(g*v.imag)])
    iy,ix=np.unravel_index(grid.argmin(),grid.shape)
    opt=minimize(loss,[G[ix],G[iy]],jac=jac,method='L-BFGS-B',bounds=[(-1.25,1.25)]*2,options={'ftol':1e-13,'gtol':1e-8,'maxiter':100})
    if not opt.success or not np.isfinite(opt.x).all() or max(abs(opt.x))>=1.25-1e-6:return [None,None]
    return opt.x.tolist()

def selftest():
    rng=np.random.default_rng(163); a=gaussian_filter(rng.normal(size=(N,N)),2,mode='wrap'); n=0
    for m in METHODS:
        assert np.max(abs(np.array(fit(a,a,m))))<1e-6;n+=1
        assert fit(np.ones_like(a),np.ones_like(a),m)==[None,None];n+=1
        one=np.tile(np.arange(N,dtype=float),(N,1));assert fit(one,one,m)==[None,None];n+=1
        for dx,dy in [(-.6,.3),(.4,-.7),(.7,.8)]:
            b=np.fft.ifft2(np.fft.fft2(a)*np.exp(-2j*np.pi*(FX*dx+FY*dy))).real
            v=fit(a,b,m);assert None not in v and np.max(abs(np.array(v)-[dx,dy]))<.08,(m,dx,dy,v);n+=1
    return n

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);o=p.parse_args().out;assert not o.exists()
    for name,h in [('lowband_transfer.py','ef64cf2e9496c064a65c8314666384d61fd0883d5e649e6393ee4bbbb6c47de3'),('lowband_transfer.json','2cb8d1ca780c830e3d16caa29be7532e6642d0e84f6aadd4ddb02135319052b5')]:assert sha(R/name)==h
    assert sha(prev.lb.ARCH)=='99ae69b06dd7a679d49cda75f3307f6edb8cd4fcb07aba91463c2fd341e53267'
    checks=selftest();print('selftest',checks,flush=True)
    prior=json.loads((R/'lowband_transfer.json').read_text()); records=[]; groups={}
    with zipfile.ZipFile(prev.lb.ARCH) as z:
        for k in range(3,8):
            name=f'Sample{k}'; old=[r for r in prior['records'] if r['group']==name]; assert len(old)==99
            blob=z.read(f'2D-Challenge 1.0/{name}.zip');assert hashlib.sha256(blob).hexdigest()==prior['manifest'][name]
            with zipfile.ZipFile(io.BytesIO(blob)) as q:
                def read(n):return np.array(Image.open(io.BytesIO(q.read(n))),float)
                a=read(prior['groups'][name]['ref']); rec=[];last=None
                for r in old:
                    if last!=r['frame']: b=read(r['frame']);last=r['frame'];assert a.shape==b.shape
                    y,x=r['coord']; A=a[y-32:y+33,x-32:x+33];B=b[y-32:y+33,x-32:x+33];assert A.shape==B.shape==(65,65)
                    est={m:fit(A,B,m) for m in METHODS};rec.append(dict(group=name,frame=last,coord=r['coord'],truth=r['truth'],est=est,axiswise=r['est']))
                groups[name]={m:prev.score(rec,m) for m in METHODS};records+=rec;print(name,groups[name],flush=True)
    pooled={m:prev.score(records,m) for m in METHODS};print('pooled',pooled,flush=True)
    paired={}
    for m in METHODS:
        q=np.array([r['truth'] for r in records]); a=np.array([r['axiswise'][m] for r in records],float); b=np.array([r['est'][m] for r in records],float); s=(abs(a-q)<=TOL).all(1);t=(abs(b-q)<=TOL).all(1);paired[m]={'gain':int((~s&t).sum()),'loss':int((s&~t).sum()),'both':int((s&t).sum()),'neither':int((~s&~t).sum())}
    print('paired',paired,flush=True);o.write_text(json.dumps(dict(scope=__doc__,checks=checks,seed=163,source_sha256=sha(Path(__file__)),prior_sha256=sha(R/'lowband_transfer.json'),numpy=np.__version__,groups=groups,pooled=pooled,paired=paired,records=records),indent=2,allow_nan=False))
if __name__=='__main__':main()
