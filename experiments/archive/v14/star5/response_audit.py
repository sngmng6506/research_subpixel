"""Post-hoc oracle response diagnostic; not a deployable predictor or full-field truth."""
import json, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import spline_filter,map_coordinates
import star5_eval
ROOT=Path(__file__).parent
p=json.loads((ROOT/'pilot.json').read_text())
folder=ROOT.parent/'files'
for k,s in [('ref','_Ref'),('noise',''),('def','_Def')]:
    assert hashlib.sha256((folder/f'DIC_Challenge_Star_Noise{s}.tif').read_bytes()).hexdigest()==p['hashes'][k]
assert star5_eval.checks()==7
ref=np.asarray(Image.open(folder/'DIC_Challenge_Star_Noise_Ref.tif'),float)
c=spline_filter(ref)
ys=p['center_y']; xs=p['xs']; rows=[]
for row in p['rows']:
    if row['pair']!='def':continue
    w=row['width']; r=w//2; dy,dx=np.mgrid[-r:r+1,-r:r+1];dy=dy.ravel();dx=dx.ravel(); pred=[]
    for x in xs:
        yy=ys+dy;xx=x+dx; a=ref[yy,xx]; ac=a-a.mean(); ac/=np.linalg.norm(ac)
        g=(map_coordinates(c,[yy+.001,xx],order=3,prefilter=False)-map_coordinates(c,[yy-.001,xx],order=3,prefilter=False))/.002
        basis=np.stack([np.ones_like(dx),dx/r,dy/r],axis=1) if row['model']=='affine' else np.ones((len(dx),1))
        # Oracle approximate cosine field; wavelength varies across columns.
        lam=10+290*xx/4000
        u=.5*np.cos(2*np.pi*dy/lam)
        def proj(z):
            z=z-z.mean(axis=0);return z-ac[:,None]*(ac@z) if z.ndim==2 else z-ac*(ac@z)
        J=proj(g[:,None]*basis); t=proj(g*u)
        q=np.linalg.lstsq(J,t,rcond=None)[0][0]
        pred.append([.5*np.sinc(w/(10+290*x/4000)),u.mean(),np.sum(g*g*u)/np.sum(g*g),q])
    pred=np.asarray(pred); actual=np.array([v[0] for v in row['estimates']]); err=pred-actual[:,None]
    metrics=dict(width=w,model=row['model'],n=len(xs),rmse=np.sqrt(np.mean(err**2,axis=0)).tolist(),mean_residual=err.mean(axis=0).tolist(),predictions=pred.tolist())
    rows.append(metrics); print(w,row['model'],metrics['rmse'],flush=True)
(ROOT/'response_audit.json').write_text(json.dumps(dict(columns=['continuous_sinc','discrete_uniform','gradient_squared','projected_design'],scope='posthoc oracle approximate field; predicts estimator output, not center truth',pilot_sha256=hashlib.sha256((ROOT/'pilot.json').read_bytes()).hexdigest(),rows=rows),allow_nan=False))
