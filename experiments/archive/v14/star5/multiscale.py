"""Exploratory frozen-pilot reuse: no wavelength, amplitude or target labels in weights.
Compare affine width 9 and 19/29 with reference-only moment cancellation.
"""
import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import spline_filter,map_coordinates
import star5_eval
ROOT=Path(__file__).parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def weights(M):
    b=np.zeros(M.shape[0]);b[0]=1
    if np.linalg.cond(M)>1e6:return None
    return np.linalg.solve(M,b)

def main():
    p=json.loads((ROOT/'pilot.json').read_text());folder=ROOT.parent/'files'
    for k,s in [('ref','_Ref'),('noise',''),('def','_Def')]:
        assert sha(folder/f'DIC_Challenge_Star_Noise{s}.tif')==p['hashes'][k]
    assert star5_eval.checks()==7
    ref=np.asarray(Image.open(folder/'DIC_Challenge_Star_Noise_Ref.tif'),float);coef=spline_filter(ref)
    widths=[9,19,29];xs=p['xs'];y=p['center_y']; data={ (row['pair'],row['width']):row['estimates'] for row in p['rows'] if row['model']=='affine'}
    records=[];checks=0
    for i,x in enumerate(xs):
        moments=[]
        for w in widths:
            r=w//2;dy,dx=np.mgrid[-r:r+1,-r:r+1];dy=dy.ravel();dx=dx.ravel(); yy=y+dy;xx=x+dx
            a=ref[yy,xx];a=a-a.mean();a/=np.linalg.norm(a)
            g=(map_coordinates(coef,[yy+.001,xx],order=3,prefilter=False)-map_coordinates(coef,[yy-.001,xx],order=3,prefilter=False))/.002
            J=g[:,None]*np.stack([np.ones_like(dx),dx/r,dy/r],axis=1);J-=J.mean(axis=0);J-=a[:,None]*(a@J)
            assert np.linalg.matrix_rank(J)==3
            q=np.linalg.pinv(J)[0];k=q*g
            assert abs(k.sum()-1)<1e-10 and abs(k@dx)<1e-10 and abs(k@dy)<1e-10
            moments.append([k.sum(),k@(dy/14)**2,k@(dy/14)**4]);checks+=1
        M=np.array(moments).T
        ww={'affine9':np.array([1.,0,0]),'affine19':np.array([0.,1,0]),'affine29':np.array([0.,0,1]),'cancel2':weights(M[:2,:2]),'cancel4':weights(M)}
        rec={'x':x,'methods':{}}
        for name,wt in ww.items():
            if wt is None:rec['methods'][name]=None;continue
            if name.startswith('cancel'):
                assert np.max(abs(M[:len(wt),:len(wt)]@wt-np.r_[1.,np.zeros(len(wt)-1)]))<1e-10;checks+=1
            wt=np.pad(wt,(0,3-len(wt)))
            out={'weights':wt.tolist(),'l1':float(abs(wt).sum())}
            for pair in ['noise','def']:
                v=[data[pair,w][i] for w in widths];out[pair]=None if any(t is None for t in v) else float(wt@np.array([t[0] for t in v]))
            rec['methods'][name]=out
        records.append(rec)
    summary={}
    for name in ww:
        summary[name]={}
        for pair,truth in [('noise',0),('def',.5)]:
            v=np.array([r['methods'][name][pair] for r in records if r['methods'][name] is not None and r['methods'][name][pair] is not None]);e=abs(v-truth)
            summary[name][pair]=dict(n=len(v),rmse=float(np.sqrt(np.mean(e**2))),mae=float(e.mean()),p95=float(np.quantile(e,.95)),fail=int(np.sum(e>.1/8.3))+len(xs)-len(v))
        summary[name]['max_l1']=max(r['methods'][name]['l1'] for r in records if r['methods'][name] is not None)
    report=dict(scope='posthoc exploratory, same pilot, no truth or wavelength in weights; y-only even moment constraints, not arbitrary 2D field',pilot_sha256=sha(ROOT/'pilot.json'),source_sha256=sha(Path(__file__)),checks=checks,summary=summary,records=records)
    (ROOT/'multiscale.json').write_text(json.dumps(report,allow_nan=False));print(json.dumps(summary,indent=2));print('checks',checks)
if __name__=='__main__':main()
