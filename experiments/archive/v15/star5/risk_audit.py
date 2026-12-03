"""Post-hoc diagnostic of nominal GN uncertainty, not calibrated coverage.
Frozen rules: 1.96 SE intervals; accept if halfwidth <= historical tolerance;
AUROC (larger score predicts failure) for loss, SE, condition and even4/extended
agreement; fixed lowest-risk 50% by SE. No fitting or target-based tuning.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import spline_filter, map_coordinates
from scipy.stats import rankdata
from PIL import Image
from direct_polynomial import MODELS, TOL
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def design(w,m):
    r=w//2;dy,dx=np.mgrid[-r:r+1,-r:r+1];dy=dy.ravel();dx=dx.ravel();X=dx/r;Y=dy/r
    terms={'affine':[X,Y], 'even4':[X,Y,Y**2,Y**4], 'quadratic':[X,Y,X**2,X*Y,Y**2], 'union':[X,Y,X**2,X*Y,Y**2,Y**4], 'extended':[X,Y,X**2,X*Y,Y**2,Y**4,X**3,X**2*Y,X*Y**2,Y**3]}
    return dy,dx,np.column_stack([np.ones_like(X)]+terms[m])

def nominal_se(J,loss):
    _,s,vt=np.linalg.svd(J,full_matrices=False)
    df=J.shape[0]-2-J.shape[1]
    if df<=0 or s[-1]<1e-8 or s[0]/s[-1]>1e6 or loss<0:raise ValueError('invalid diagnostic')
    return float(np.sqrt(loss/df*np.sum((vt[:,0]/s)**2)))

def auc(score,fail):
    n=int(fail.sum());m=len(fail)-n
    return float((rankdata(score)[fail].sum()-n*(n+1)/2)/(n*m)) if n*m else None

def summary(a):
    err=np.array([q['error'] for q in a]);se=np.array([q['se'] for q in a]);fail=err>TOL;accept=1.96*se<=TOL;half=np.argsort(se,kind='stable')[:len(a)//2]
    return dict(n=len(a),fail=int(fail.sum()),cover95=int((err<=1.96*se).sum()),accepted=int(accept.sum()),accepted_fail=int((accept&fail).sum()),median_se=float(np.median(se)),median_abs_error=float(np.median(err)),half_se_fail=int(fail[half].sum()),half_n=len(half),auc={k:auc(np.array([q[k] for q in a]),fail) for k in ['loss','se','cond','disagreement']})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();assert not args.out.exists()
    assert abs(nominal_se(np.column_stack([np.linspace(-1,1,10),np.ones(10)]),.2)**2-(.2/6)*np.linalg.inv(np.column_stack([np.linspace(-1,1,10),np.ones(10)]).T@np.column_stack([np.linspace(-1,1,10),np.ones(10)]))[0,0])<1e-12
    assert auc([0,1,2],np.array([False,False,True]))==1
    assert auc([1,1,1],np.array([False,False,True]))==.5
    try:nominal_se(np.ones((10,2)),.2)
    except ValueError:pass
    else:raise AssertionError('rank guard')
    R=Path(__file__).parent;p=json.loads((R/'direct_polynomial.json').read_text());assert sha(R/'direct_polynomial.py')==p['source_sha256'];assert sha(R/'pilot.json')==p['pilot_sha256'];folder=R.parent/'files';paths={k:folder/('DIC_Challenge_Star_Noise'+suffix+'.tif') for k,suffix in [('ref','_Ref'),('noise',''),('def','_Def')]};assert all(sha(f)==p['hashes'][k] for k,f in paths.items());images={k:np.asarray(Image.open(f),float) for k,f in paths.items()};out=[];checks=0
    for pair in ['noise','def']:
        c=spline_filter(images[pair]);truth=0 if pair=='noise' else .5
        d={q['model']:q for q in p['rows'] if q['pair']==pair and q['width']==29}
        disagreement=[abs(a['u']-b['u']) for a,b in zip(d['even4']['estimates'],d['extended']['estimates'])]
        for w,m in [(9,'affine')]+[(29,m) for m in MODELS]:
            row=next(q for q in p['rows'] if q['pair']==pair and q['width']==w and q['model']==m);dy,dx,B=design(w,m);arr=[]
            for x,t,dis in zip(p['xs'],row['estimates'],disagreement):
                assert t is not None;yy=p['center_y']+dy;xx=x+dx;a=images['ref'][yy,xx];a-=a.mean();a/=np.linalg.norm(a);v=B@np.array(t['params']);b=map_coordinates(c,[yy+v,xx],order=3,prefilter=False);b-=b.mean();norm=np.linalg.norm(b);b/=norm
                loss=float(np.sum((b-a)**2));g=(map_coordinates(c,[yy+v+.001,xx],order=3,prefilter=False)-map_coordinates(c,[yy+v-.001,xx],order=3,prefilter=False))/.002;J=g[:,None]*B;J-=J.mean(axis=0);J=(J-b[:,None]*(b@J))/norm
                cond=float(np.linalg.cond(J));assert abs(loss-t['loss'])<1e-12;assert abs(cond/t['cond']-1)<1e-9;checks+=2
                arr.append(dict(x=x,u=t['u'],error=abs(t['u']-truth),loss=loss,cond=cond,se=nominal_se(J,loss),disagreement=dis))
            met=summary(arr);out.append(dict(pair=pair,width=w,model=m,metrics=met,rows=arr));print(pair,w,m,met,flush=True)
    result=dict(scope=__doc__,source_sha256=sha(Path(__file__)),input_sha256=sha(R/'direct_polynomial.json'),hashes=p['hashes'],self_checks=4,reconstruction_checks=checks,tolerance=TOL,rows=out);args.out.write_text(json.dumps(result,allow_nan=False));print('checks',checks)
if __name__=='__main__':main()
