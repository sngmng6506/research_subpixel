"""Restricted vertical translation/affine DIC, exploratory benchmark. Forward row-positive warp."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import spline_filter,map_coordinates,shift
from PIL import Image

def fit(ref,coef,x,y,w,aff):
    r=w//2; dy,dx=np.mgrid[-r:r+1,-r:r+1]; dy=dy.ravel();dx=dx.ravel(); yy=y+dy;xx=x+dx
    a=ref[yy,xx]; ac=a-a.mean(); norm=np.linalg.norm(ac)
    if norm<1e-8:return None
    a=ac/norm
    basis=np.stack([np.ones_like(dx),dx/r,dy/r],axis=1) if aff else np.ones((len(dx),1))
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
        if np.max(abs(step))<1e-5:return float(p[0]),cond
        loss=res@res
        for k in range(12):
            q=p+step*2.**(-k)
            if np.max(abs(basis@q))>2:continue
            t=sample(q)
            if t is not None and np.sum((t[0]-a)**2)<loss:p=q;break
        else:return None
    return None

def checks():
    rng=np.random.default_rng(139); a=rng.normal(size=(101,101)); n=0
    for d in [-.5,0,.5]:
        b=shift(a,(d,0),order=3,mode='mirror');c=spline_filter(b)
        # double cubic interpolation causes bias, allow 0.04 px
        for aff in [False,True]:
            t=fit(a,c,50,50,39,aff); assert t and abs(t[0]-d)<.04,(d,aff,t);n+=1
    assert fit(np.ones((101,101)),spline_filter(a),50,50,39,False) is None;n+=1
    return n

def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--stride',type=int,default=20);a=p.parse_args();n=checks(); print('checks',n,flush=True)
    paths={k:a.folder/('DIC_Challenge_Star_Noise'+suffix+'.tif') for k,suffix in [('ref','_Ref'),('noise',''),('def','_Def')]};images={k:np.asarray(Image.open(v),dtype=float) for k,v in paths.items()};assert all(v.shape==(501,4000) for v in images.values())
    xs=list(range(32,3968,a.stride));rows=[]
    for key in ['noise','def']:
        c=spline_filter(images[key]);
        for w in [9,19,29,39,49,59]:
            for aff in [False,True]:
                vals=[fit(images['ref'],c,x,250,w,aff) for x in xs]; valid=[v for v in vals if v is not None];u=np.array([v[0] for v in valid]);truth=0 if key=='noise' else .5
                e=abs(u-truth);row=dict(pair=key,width=w,model='affine' if aff else 'translation',n=len(xs),valid=len(valid),mean=float(u.mean()),sd=float(u.std()),mae=float(e.mean()),rmse=float(np.sqrt(np.mean(e**2))),p95=float(np.quantile(e,.95)),tol_fail=int(np.sum(e>.1/8.3))+len(xs)-len(valid),estimates=vals);rows.append(row);print({k:v for k,v in row.items() if k!='estimates'},flush=True)
    a.out.write_text(json.dumps(dict(checks=n,seed=139,xs=xs,center_y=250,hashes={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},rows=rows),allow_nan=False))
if __name__=='__main__':main()
