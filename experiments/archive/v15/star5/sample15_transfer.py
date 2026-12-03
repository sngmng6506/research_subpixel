"""Sample15 exploratory transfer: eight cases, x=1000, y=40..960 step20.
Shared 29px integer ZNCC search [-15,15] then frozen direct polynomial
refinement on local crops with the same +/-2px correction limit. Truth only scored.
PCHIP conversion of supplied Eulerian labels as Reu et al. sec 5.3.
Invalid fits are failures; valid-only RMSE. No independent physical validation.
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np, openpyxl
from PIL import Image
from scipy.ndimage import spline_filter, shift, gaussian_filter
from scipy.interpolate import PchipInterpolator
from direct_polynomial import fit,checks,MODELS,TOL
R=Path(__file__).parent
sha=lambda b:hashlib.sha256(b).hexdigest()
W=20

def initial(ref,tar,x,y):
    a=ref[y-14:y+15,x-14:x+15].ravel().copy();a-=a.mean();n=np.linalg.norm(a)
    if n<1e-8:return None
    scores=[]
    for s in range(-15,16):
        b=tar[y+s-14:y+s+15,x-14:x+15].ravel().copy();b-=b.mean();m=np.linalg.norm(b)
        scores.append(float(a@b/(n*m)) if m>1e-8 else -np.inf)
    i=int(np.argmax(scores));return i-15 if np.isfinite(scores[i]) and 0<i<30 else None

def refine(ref,coef,x,y,s,w,m):
    a=ref[y-W:y+W+1,x-W:x+W+1];c=coef[y+s-W:y+s+W+1,x-W:x+W+1]
    assert a.shape==c.shape==(41,41)
    t=fit(a,c,W,W,w,m)
    if t is not None:t['u']+=s;t['coarse']=s
    return t

def selftest():
    n=checks();rng=np.random.default_rng(153);a=gaussian_filter(rng.normal(size=(141,141)),1.5)
    for d in [-10.4,0,9.4]:
        b=shift(a,(d,0),order=3,mode='mirror');s=initial(a,b,70,70);assert s==round(d),(s,d)
        for m in MODELS:
            t=refine(a,spline_filter(b),70,70,s,29,m);assert t and abs(t['u']-d)<.04,(d,m,t);n+=1
    assert initial(np.ones_like(a),a,70,70) is None;n+=1
    return n

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();assert not args.out.exists()
    assert sha((R/'direct_polynomial.py').read_bytes())=='48d2956eb09f300db7bee8266acf0aed97dd330dd28c34de22c401e8a509761d'
    a=R.parent/'files'/'2D-Challenge 1.0-20261201T080516Z-1-001.zip'
    with zipfile.ZipFile(a) as z:blob=z.read('2D-Challenge 1.0/Sample15.zip')
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        assert z.testzip() is None
        book=z.read('CommandedDisplacementLineCut.xlsx');ims={n:np.asarray(Image.open(io.BytesIO(z.read(n))),float) for n in z.namelist() if n.endswith('.tif')};hashes={n:sha(z.read(n)) for n in z.namelist()}
    assert all(v.shape==(1000,2000) for v in ims.values())
    ws=openpyxl.load_workbook(io.BytesIO(book),read_only=True,data_only=True).worksheets[0]; rows=list(ws.values);assert rows[0]==('y','k50','k100','k150','k200','k250','k300','k350','k400')
    tab=np.array(rows[1:],float);assert np.array_equal(tab[:,0],np.arange(1000));assert np.isfinite(tab).all()
    ref=ims['Reference.tif'];ys=np.arange(40,961,20);x=1000;res=[];checks_n=selftest();print('self checks',checks_n,flush=True)
    for i,k in enumerate(range(50,401,50),1):
        tar=ims[f'P200_K{k}_N2.tif'];c=spline_filter(tar);e=tab[:,i]; yl=tab[:,0]-e;assert np.all(np.diff(yl)>0);truth=PchipInterpolator(yl,e,extrapolate=False)(ys);assert np.isfinite(truth).all()
        coarse=[initial(ref,tar,x,int(y)) for y in ys];
        for w,m in [(9,'affine')]+[(29,m) for m in MODELS]:
            rr=[]
            for y,s,v in zip(ys,coarse,truth):
                t=refine(ref,c,x,int(y),s,w,m) if s is not None else None
                rr.append(dict(y=int(y),truth=float(v),estimate=t,error=abs(t['u']-v) if t else None))
            err=np.array([r['error'] for r in rr if r['error'] is not None]);met=dict(n=len(rr),invalid=len(rr)-len(err),rmse=float(np.sqrt(np.mean(err**2))) if len(err) else None,success=int(sum(err<=TOL)))
            res.append(dict(case=k,w=w,model=m,metrics=met,rows=rr));print(k,w,m,met,flush=True)
    args.out.write_text(json.dumps(dict(scope=__doc__,source_sha256=sha(Path(__file__).read_bytes()),sample_sha256=sha(blob),hashes=hashes,tol=TOL,self_checks=checks_n,results=res),allow_nan=False))
if __name__=='__main__':main()
