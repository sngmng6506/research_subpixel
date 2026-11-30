"""DIC_noise_bias evaluation: physical-length calibration, development protocol."""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import minimize_scalar

EXPOSURES=('1000','200','50')
AVERAGES=('x1','x2','x4','x8')
BUDGETS=(1,2,4,8,16)
METHODS=('parabola','linear','cubic')

def read_labels(path):
    a=np.loadtxt(path,ndmin=2)
    if a.shape!=(45,1) or not np.isfinite(a).all():raise ValueError(f'expected 45 finite single-column labels: {path}')
    return np.r_[0.,a[:,0]]

def sequence(folder):
    files={}
    for p in folder.glob('*.bin'):
        m=re.search(r'(\d+)$',p.stem)
        if not m or int(m[1]) in files:raise ValueError(f'ambiguous frame ID: {p}')
        files[int(m[1])]=p
    if set(files)!=set(range(46)):raise ValueError(f'expected frames 0..45: {folder}')
    labels=[]
    for ext in ('um','px'):
        found=list(folder.glob('*.'+ext))
        if len(found)!=1:raise ValueError(f'expected one {ext} file: {folder}')
        labels.append(read_labels(found[0]))
    def image(i):
        p=files[i]; a=np.fromfile(p,dtype=np.uint8)
        if a.size!=1600*1200:raise ValueError(f'wrong raw size: {p}')
        return a.reshape(1200,1600).astype(float)/255
    return image,*labels

def estimate(ref,img):
    # Nine fixed interior 48x48 patches; no frame labels or image-derived normalization scale.
    h,w=ref.shape; q=np.arange(-24,24); yy,xx=np.meshgrid(q,q,indexing='ij'); estimates=[]
    spl=spline_filter(img,order=3)
    for cy in [h//4,h//2,3*h//4]:
        for cx in [w//4,w//2,3*w//4]:
            Y=yy+cy; X=xx+cx; a=ref[Y,X].ravel(); a=a-a.mean(); an=np.linalg.norm(a)
            if an<1e-10:raise ValueError('flat reference patch')
            def score(z,order):
                b=map_coordinates(img if order==1 else spl,[Y,X+z],order=order,prefilter=False,mode='nearest').ravel();b=b-b.mean(); bn=np.linalg.norm(b)
                return float(a@b/(an*bn)) if bn>1e-10 else -1.
            grid=np.arange(-3,4); vals=np.array([score(d,1) for d in grid]); k=int(vals.argmax()); d=float(grid[k]); par=0.
            if 0<k<len(grid)-1:
                den=2*(2*vals[k]-vals[k-1]-vals[k+1]);par=np.clip((vals[k+1]-vals[k-1])/den,-.5,.5) if den>1e-14 else 0.
            # Same +/-0.5 correction domain; endpoints explicitly included. Bounded scalar search is heuristic, not certified global.
            def refine(order):
                r=minimize_scalar(lambda z:-score(z,order),bounds=(d-.5,d+.5),method='bounded',options={'xatol':1e-7})
                return max([d-.5,d,d+.5,float(r.x)],key=lambda z:score(z,order))
            estimates.append([d+par,refine(1),refine(3)])
    return np.median(estimates,axis=0)

def budget(u,y):
    # Fixed chronological split; label count excludes known self-reference 0, no query labels used in fitting.
    train=np.arange(1,46,2); test=np.arange(2,46,2); out={}
    for k in BUDGETS:
        ids=train[np.round(np.linspace(0,len(train)-1,k)).astype(int)] if k>1 else train[-1:]
        x=u[ids]; target=y[ids]; den=x@x
        if den<1e-12:out[str(k)]={'ids':ids.tolist(),'status':'unobservable_scale'};continue
        s=float(x@target/den); pred=s*u[test]; err=pred-y[test]
        # Fixed penalty in length units; anchored harmonic residual (zero at zero). No extra labels.
        F=lambda z:np.column_stack([np.sin(2*np.pi*z),np.cos(2*np.pi*z)-1])
        A=F(x); beta=np.linalg.solve(A.T@A+np.eye(2)*.1,A.T@(target-s*x)); corr=pred+F(u[test])@beta
        def metrics(v):return {'mae_um':float(np.mean(abs(v))),'max_um':float(np.max(abs(v))),'within_0.1um':float(np.mean(abs(v)<=.1))}
        out[str(k)]={'ids':ids.tolist(),'test_ids':test.tolist(),'scale_um_per_px':s,'scale_only':metrics(err),'harmonic':metrics(corr-y[test]),'harmonic_beta_um':beta.tolist()}
    return out

def self_test():
    y,x=np.mgrid[:192,:192]; f=lambda x: .5+.17*np.sin(.31*x+.19*y)+.13*np.cos(.81*x-.12*y)+.07*np.sin(.52*x+.33*y)
    shifts=[-.37,.38,1.08]; errors=[]
    for d in shifts:
        v=estimate(f(x),f(x-d));errors.append((v-d).tolist());assert np.max(abs(v-d))<.08,(d,v)
    u=np.linspace(0,1.1,46); z=8.23*u; a=budget(u,z);assert max(v['scale_only']['max_um'] for v in a.values())<1e-12
    assert all(len(v['ids'])==int(k) and not set(v['ids'])&set(v['test_ids']) for k,v in a.items())
    z2=z.copy();z2[2::2]+=100; b=budget(u,z2);assert all(v['scale_um_per_px']==b[k]['scale_um_per_px'] and v['harmonic_beta_um']==b[k]['harmonic_beta_um'] for k,v in a.items())
    return {'synthetic_only':True,'shifts':shifts,'errors_px':errors,'checks':'sign, known shift, scale, label budget, held-out label isolation'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--output',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:print(json.dumps(self_test(),indent=2));return
    if not a.root or not a.output or a.output.exists():p.error('root and new output path required')
    report={'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'conditions':{}}
    for e in EXPOSURES:
        for n in AVERAGES:
            folder=a.root/e/n;image,um,px=sequence(folder);ref=image(0);u=np.vstack([np.zeros(3)]+[estimate(ref,image(i)) for i in range(1,46)])
            report['conditions'][e+'/'+n]={'reference_um':um.tolist(),'provided_px_secondary':px.tolist(),'estimates_px':u.tolist(),'budget':{k:budget(u[:,i],um) for i,k in enumerate(METHODS)}}
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
