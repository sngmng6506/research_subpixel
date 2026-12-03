"""Frozen transfer stress test: Samples1-7 excluding 3b, all nonreference frames;
nine quarter-grid patches, per-axis unchanged 1D estimator, orthogonal shift untreated.
Hann .15, Hann .50, cubic forward, no calibration/tuning; invalid=failure."""
import io,re,json,hashlib,zipfile,argparse
from pathlib import Path
import numpy as np
from PIL import Image
import lowband_audit as lb
import interpolation_audit as it
R=Path(__file__).parent
sha=lambda b:hashlib.sha256(b).hexdigest()
METHODS=('hann15','hann50','cubic')
def fit(a,b,m):
    if m=='cubic':return it.fit(a,b,'cubic_forward')
    return lb.fit(a[8:57,:],b[8:57,:],'hann',.15 if m=='hann15' else .50)
def score(records,m):
    a=np.array([r['est'][m] for r in records],float);t=np.array([r['truth'] for r in records]);e=a-t;ok=np.isfinite(e);good=ok&(abs(e)<=lb.TOL)
    return dict(n=len(a),valid_axes=int(ok.sum()),axis_success=int(good.sum()),both_success=int(good.all(1).sum()),rmse=float(np.sqrt(np.mean(e[ok]**2))) if ok.any() else None)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);o=p.parse_args().out;assert not o.exists()
    assert lb.sha(lb.ARCH)=='99ae69b06dd7a679d49cda75f3307f6edb8cd4fcb07aba91463c2fd341e53267'
    assert lb.sha(R/'lowband_audit.py')=='f1c4f3a7302ac566b4a64abead45cc5664111654171c7479efda534c55fed7f0'
    assert lb.sha(R/'interpolation_audit.py')=='56f7065ecc16db3a768cf7deea42d4731551e180b44adad7815cf9af1fae81ec'
    rng=np.random.default_rng(162);a=rng.normal(size=(65,65));checks=0
    for m in METHODS:
        assert abs(fit(a,a,m))<1e-6;checks+=1
    allrec=[];groups={};manifest={}
    with zipfile.ZipFile(lb.ARCH) as z:
        for s in range(1,8):
            key=f'Sample{s}';blob=z.read(f'2D-Challenge 1.0/{key}.zip');manifest[key]=sha(blob)
            with zipfile.ZipFile(io.BytesIO(blob)) as q:
                assert q.testzip() is None
                names=sorted(n for n in q.namelist() if n.lower().endswith('.tif'))
                refname=next(n for n in names if ('Reference' in n if s>=3 else re.search(r'_00\.tif$',n)))
                def read(n):return np.array(Image.open(io.BytesIO(q.read(n))),float)
                ref=read(refname);h,w=ref.shape;coords=[(y,x) for y in (h//4,h//2,3*h//4) for x in (w//4,w//2,3*w//4)];rec=[];sign=[]
                for n in names:
                    if n==refname:continue
                    if s<=2:d=int(re.search(r'_(\d+)\.tif$',n)[1])*.05
                    elif s<=5:d=float(re.search(r' X(\d+\.\d+) Y(\d+\.\d+)',n)[1]);assert d==float(re.search(r' Y(\d+\.\d+)',n)[1])
                    else:d=int(re.search(r'Y(\d+) X(\d+)',n)[1])*.1;assert abs(d-int(re.search(r'X(\d+)',n)[1])*.1)<1e-12
                    tar=read(n);assert tar.shape==ref.shape
                    for y,x in coords:
                        a=ref[y-32:y+33,x-32:x+33];b=tar[y-32:y+33,x-32:x+33];est={m:[fit(a,b,m),fit(a.T,b.T,m)] for m in METHODS}
                        rec.append(dict(group=key,frame=n,coord=[y,x],truth=[d,d],est=est))
                    if d==1:
                        a=ref[2:-2,2:-2];z0=tar[2:-2,2:-2];zp=tar[3:-1,3:-1];zm=tar[1:-3,1:-3]
                        cor=lambda b:float(np.corrcoef(a.ravel(),b.ravel())[0,1]);sign=[cor(zp),cor(z0),cor(zm)]
                groups[key]=dict(scores={m:score(rec,m) for m in METHODS},sign_corr_plus_zero_minus=sign,ref=refname,frames=len(rec)//9);allrec+=rec
                print(key,groups[key],flush=True)
    out=dict(scope=__doc__,checks=checks,seed=162,manifest=manifest,groups=groups,pooled={m:score(allrec,m) for m in METHODS},records=allrec,source_sha256=lb.sha(Path(__file__)),numpy=np.__version__)
    o.write_text(json.dumps(out,allow_nan=False,indent=2));print('pooled',out['pooled'])
if __name__=='__main__':main()
