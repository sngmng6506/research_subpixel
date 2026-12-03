"""Restricted vertical translation/affine DIC, exploratory benchmark. Forward row-positive warp."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import spline_filter,map_coordinates,shift
from PIL import Image

def fit(ref,coef,x,y,w,model):
    r=w//2; dy,dx=np.mgrid[-r:r+1,-r:r+1]; dy=dy.ravel();dx=dx.ravel(); yy=y+dy;xx=x+dx
    a=ref[yy,xx]; ac=a-a.mean(); norm=np.linalg.norm(ac)
    if norm<1e-8:return None
    a=ac/norm
    X=dx/r;Y=dy/r
    terms={'affine':[X,Y], 'even4':[X,Y,Y**2,Y**4], 'quadratic':[X,Y,X**2,X*Y,Y**2], 'union':[X,Y,X**2,X*Y,Y**2,Y**4], 'extended':[X,Y,X**2,X*Y,Y**2,Y**4,X**3,X**2*Y,X*Y**2,Y**3]}
    basis=np.column_stack([np.ones_like(X)]+terms[model])
    p=np.zeros(basis.shape[1]); cond=None
    def sample(p):
        v=basis@p; b=map_coordinates(coef,[yy+v,xx],order=3,prefilter=False)
        bc=b-b.mean(); n=np.linalg.norm(bc)
        if n<1e-8:return None
        return bc/n,n,v
    for it in range(30):
        s=sample(p)
        if s is None:return None
        b,n,v=s; res=b-a
        g=(map_coordinates(coef,[yy+v+.001,xx],order=3,prefilter=False)-map_coordinates(coef,[yy+v-.001,xx],order=3,prefilter=False))/.002
        J=g[:,None]*basis;J-=J.mean(axis=0);J=(J-b[:,None]*(b@J))/n
        sv=np.linalg.svd(J,compute_uv=False)
        if sv[-1]<1e-8 or sv[0]/sv[-1]>1e6:return None
        cond=float(sv[0]/sv[-1]); step=np.linalg.lstsq(J,-res,rcond=None)[0]
        if np.max(abs(step))<1e-5:return dict(u=float(p[0]),cond=cond,loss=float(res@res),params=p.tolist(),iterations=it+1)
        loss=res@res
        for k in range(12):
            q=p+step*2.**(-k)
            if np.max(abs(basis@q))>2:continue
            t=sample(q)
            if t is not None and np.sum((t[0]-a)**2)<loss:p=q;break
        else:return None
    return None

MODELS=['affine','even4','quadratic','union','extended']
TOL=.1/8.3
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def checks():
    rng=np.random.default_rng(153);a=rng.normal(size=(101,101));n=0
    for d in [-.5,0,.5]:
        c=spline_filter(shift(a,(d,0),order=3,mode='mirror'))
        for m in MODELS:
            t=fit(a,c,50,50,29,m);assert t and abs(t['u']-d)<.04,(d,m,t);n+=1
    for m in MODELS:
        assert fit(np.ones_like(a),spline_filter(a),50,50,29,m) is None;n+=1
    yy,xx=np.mgrid[:101,:101];r=14
    rad=lambda y,x: np.sin(.39*y+.13*x)+.7*np.cos(.27*x-.21*y)+.5*np.sin(.17*x+.51*y)
    ref=rad(yy,xx);src=yy.astype(float)
    for _ in range(12):
        q=(src-50)/r;src-=(src+.3+.12*q*q+.08*q**4-yy)/(1+(.24*q+.32*q**3)/r)
    t=fit(ref,spline_filter(rad(src,xx)),50,50,29,'even4');assert t and abs(t['u']-.3)<.004,t;n+=1
    return n

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();assert not args.out.exists()
    n=checks();print('self checks',n,flush=True)
    R=Path(__file__).parent;p=json.loads((R/'pilot.json').read_text());folder=R.parent/'files';paths={k:folder/('DIC_Challenge_Star_Noise'+suffix+'.tif') for k,suffix in [('ref','_Ref'),('noise',''),('def','_Def')]};assert all(sha(f)==p['hashes'][k] for k,f in paths.items());images={k:np.asarray(Image.open(f),float) for k,f in paths.items()};rows=[];matches=0
    for pair in ['noise','def']:
        c=spline_filter(images[pair]);truth=0 if pair=='noise' else .5
        for w,model in [(9,'affine')]+[(29,m) for m in MODELS]:
            vals=[fit(images['ref'],c,x,p['center_y'],w,model) for x in p['xs']]
            if model=='affine':
                prev=next(t for t in p['rows'] if t['pair']==pair and t['width']==w and t['model']==model)['estimates']
                for v,old in zip(vals,prev):
                    assert (v is None)==(old is None)
                    if v is not None:assert abs(v['u']-old[0])<1e-10,(v,old)
                    matches+=1
            e=np.array([abs(t['u']-truth) for t in vals if t is not None]);valid=len(e)
            met=dict(valid=valid,invalid=len(vals)-valid,rmse=float(np.sqrt(np.mean(e**2))) if valid else None,mae=float(e.mean()) if valid else None,p95=float(np.quantile(e,.95)) if valid else None,fail=int(sum(e>TOL))+len(vals)-valid,median_loss=float(np.median([t['loss'] for t in vals if t is not None])) if valid else None)
            rows.append(dict(pair=pair,width=w,model=model,metrics=met,estimates=vals));print(pair,w,model,met,flush=True)
    out=dict(scope='same Star5 exploratory pilot, direct vertical nonlinear warp, two frames; no target tuning or physical guarantee',checks=n,baseline_matches=matches,seed=153,tolerance=TOL,xs=p['xs'],center_y=p['center_y'],hashes=p['hashes'],source_sha256=sha(Path(__file__)),pilot_sha256=sha(R/'pilot.json'),rows=rows);args.out.write_text(json.dumps(out,allow_nan=False))
if __name__=='__main__':main()
