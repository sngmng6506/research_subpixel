"""Predeclared transfer diagnostic: Sample14 L1/L3/L5, row 294, x=50..1990 step20.
Use exact provided 5px Lagrangian label grid; horizontal warp via transpose.
Same frozen v153 fits and v154 nominal rule, no fitting/tuning to truth.
Invalid fits count as tolerance failures and noncoverage. No official line-cut average.
"""
import io,zipfile,json,hashlib
from pathlib import Path
import numpy as np,openpyxl
from PIL import Image
from scipy.ndimage import spline_filter,map_coordinates
from direct_polynomial import fit,checks,MODELS,TOL
from risk_audit import design,nominal_se
R=Path(__file__).parent;sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((R/'direct_polynomial.py').read_bytes())=='48d2956eb09f300db7bee8266acf0aed97dd330dd28c34de22c401e8a509761d'
assert sha((R/'risk_audit.py').read_bytes())=='29a306e65549cc78219bf572a75ed3f73f518991aba43596aafffed4e97695d7'
archive=R.parent/'files'/'2D-Challenge 1.0-20261201T080516Z-1-001.zip'
with zipfile.ZipFile(archive) as z:
    blob=z.read('2D-Challenge 1.0/Sample14.zip'); book=z.read('2D-Challenge 1.0/2D Challenge 1.0 set descriptions.xlsx')
assert sha(blob)=='7d1928053a5f3061c3988253fa1338403d9614761be9401eeaf80a75d6ef8ce7'
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    assert z.testzip() is None
    ims={n:np.asarray(Image.open(io.BytesIO(z.read(n))),float) for n in z.namelist()}; hashes={n:sha(z.read(n)) for n in z.namelist()}
ref=ims['Sample14 Reference.tif'].T.copy();assert ref.shape==(2048,589)
for k in [1,3,5]:assert ims[f'Sample14 L{k} Amp0.1.tif'].shape==(589,2049)
ws=openpyxl.load_workbook(io.BytesIO(book),read_only=True,data_only=True)['Sample14_EulerCorrected']; rows=list(ws.values);assert rows[0][0]=='Lagrangian' and rows[1][:7]==('X','L1 u','L1 exx','L3 u','L3 exx','L5 u','L5 exx'); truth={int(a[0]):[float(a[i]) for i in (1,3,5)] for a in rows[2:] if a[0] is not None}; assert sorted(truth)==list(range(0,2041,5))
xs=list(range(50,1991,20)); y=294; assert all(x in truth for x in xs); N=len(xs);result=[]; recon=0
assert checks()==21
for i,k in enumerate([1,3,5]):
    c=spline_filter(ims[f'Sample14 L{k} Amp0.1.tif'].T.copy())
    for w,m in [(9,'affine')]+[(29,m) for m in MODELS]:
        dy,dx,B=design(w,m);rs=[]
        for x in xs:
            # Reference coordinates (row,col) in transposed image = (x,y).
            t=fit(ref,c,y,x,w,m)
            if t is None:rs.append(None);continue
            yy=x+dy;xx=y+dx;a=ref[yy,xx];a-=a.mean();a/=np.linalg.norm(a);v=B@np.array(t['params']);b=map_coordinates(c,[yy+v,xx],order=3,prefilter=False);b-=b.mean();norm=np.linalg.norm(b);b/=norm;loss=float(np.sum((b-a)**2));g=(map_coordinates(c,[yy+v+.001,xx],order=3,prefilter=False)-map_coordinates(c,[yy+v-.001,xx],order=3,prefilter=False))/.002;J=g[:,None]*B;J-=J.mean(axis=0);J=(J-b[:,None]*(b@J))/norm
            assert abs(loss-t['loss'])<1e-12 and abs(np.linalg.cond(J)/t['cond']-1)<1e-9;recon+=2
            se=nominal_se(J,loss);e=abs(t['u']-truth[x][i]);rs.append(dict(x=x,u=t['u'],truth=truth[x][i],error=e,se=se,loss=loss,cond=t['cond']))
        a=[q for q in rs if q is not None];e=np.array([q['error'] for q in a]);se=np.array([q['se'] for q in a]);accept=1.96*se<=TOL; met=dict(n=N,invalid=N-len(a),rmse=float(np.sqrt(np.mean(e**2))),p95=float(np.quantile(e,.95)),success=int(sum(e<=TOL)),covered=int(sum(e<=1.96*se)),accepted=int(sum(accept)),accepted_fail=int(sum(accept&(e>TOL))))
        result.append(dict(case=k,w=w,model=m,metrics=met,rows=rs));print(k,w,m,met,flush=True)
out=dict(scope=__doc__,source_sha256=sha(Path(__file__).read_bytes()),archive_sha256=sha(archive.read_bytes()),sample_sha256=sha(blob),workbook_sha256=sha(book),image_hashes=hashes,xs=xs,y=y,tolerance=TOL,self_checks=21,reconstruction_checks=recon,results=result)
(R/'sample14_transfer.json').write_text(json.dumps(out,allow_nan=False));print('reconstruction checks',recon)
