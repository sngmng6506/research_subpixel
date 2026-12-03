"""Fixed v163 cubic ZNSSD, objective widths 25/49/97 and 8px halo; S4 all 99 pairs and S14 16 centers per L1/3/5. No tuning."""
import io,json,hashlib,zipfile,argparse,inspect
from pathlib import Path
import numpy as np,openpyxl
from PIL import Image
from scipy.ndimage import gaussian_filter
import joint_transfer as j
R=Path(__file__).parent; W=(25,49,97)
s=inspect.getsource(j.fit);s=s[:s.index('    else:\n        band=')]+s[s.index('    iy,ix='):];s=s.replace('def fit(a,b,m):','def fit(a,b,w):\n    Y,X=np.mgrid[8:8+w,8:8+w]\n    m="cubic"').replace('8:57','8:8+w');ns=dict(vars(j));exec(s,ns);fit=ns['fit']
def crop(a,y,x,w):
 r=w//2+8;v=a[y-r:y+r+1,x-r:x+r+1];assert v.shape==(w+16,w+16);return v
def score(rows,w):
 a=np.array([r['est'][str(w)] for r in rows],float);t=np.array([r['truth'] for r in rows]);e=a-t;valid=np.isfinite(e).all(1);good=valid&(abs(e)<=j.TOL).all(1)
 return dict(n=len(rows),invalid=int((~valid).sum()),success=int(good.sum()),rmse=float(np.sqrt(np.mean(e[valid]**2))) if valid.any() else None,x_rmse=float(np.sqrt(np.mean(e[valid,0]**2))) if valid.any() else None)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);o=p.parse_args().out;assert not o.exists()
 for f,h in [('joint_transfer.py','39066d7cb1d939adc78d43f370354a80ca9771732387df9fb0818219ec62bf3f'),('joint_transfer.json','e3c0737fd8b2965c8875c9df4cc6844f9616aefabb9477b69f78d54670e04e77'),('lowband_transfer.json','2cb8d1ca780c830e3d16caa29be7532e6642d0e84f6aadd4ddb02135319052b5'),('sample14_transfer.json','a19e0a957bf3cd975256601f9c03c4c76b4a987398db303c2aa1c149d7bd6a33')]:assert j.sha(R/f)==h
 assert j.sha(j.prev.lb.ARCH)=='99ae69b06dd7a679d49cda75f3307f6edb8cd4fcb07aba91463c2fd341e53267'
 rng=np.random.default_rng(165);checks=0;white_controls=[]
 for w in W:
  n=w+16;a=gaussian_filter(rng.normal(size=(n,n)),2,mode='wrap');assert np.max(abs(np.array(fit(a,a,w))))<1e-6;checks+=1
  assert fit(np.ones_like(a),a,w)==[None,None];checks+=1
  fy,fx=np.meshgrid(np.fft.fftfreq(n),np.fft.fftfreq(n),indexing='ij');b=np.fft.ifft2(np.fft.fft2(a)*np.exp(-2j*np.pi*(fx*.4-fy*.6))).real;v=fit(a,b,w);assert None not in v and np.max(abs(np.array(v)-[.4,-.6]))<.08;checks+=1
 old=json.loads((R/'joint_transfer.json').read_text());prev=json.loads((R/'lowband_transfer.json').read_text());p14=json.loads((R/'sample14_transfer.json').read_text());rows=[];replays=0
 with zipfile.ZipFile(j.prev.lb.ARCH) as z:
  blob=z.read('2D-Challenge 1.0/Sample4.zip');assert hashlib.sha256(blob).hexdigest()==prev['manifest']['Sample4']
  with zipfile.ZipFile(io.BytesIO(blob)) as q:
   read=lambda n:np.array(Image.open(io.BytesIO(q.read(n))),float)
   a=read(prev['groups']['Sample4']['ref']);last=None
   for r in old['records']:
    if r['group']!='Sample4':continue
    if r['frame']!=last:b=read(r['frame']);last=r['frame']
    y,x=r['coord'];v={str(w):fit(crop(a,y,x,w),crop(b,y,x,w),w) for w in W};assert v['49']==r['est']['cubic'];replays+=1
    rows.append(dict(group='Sample4',frame=last,coord=[y,x],truth=r['truth'],est=v))
  print('S4',replays,{w:score(rows,w) for w in W},flush=True)
  blob=z.read('2D-Challenge 1.0/Sample14.zip');book=z.read('2D-Challenge 1.0/2D Challenge 1.0 set descriptions.xlsx');assert hashlib.sha256(blob).hexdigest()==p14['sample_sha256'];assert hashlib.sha256(book).hexdigest()==p14['workbook_sha256']
  ws=openpyxl.load_workbook(io.BytesIO(book),read_only=True,data_only=True)['Sample14_EulerCorrected'];rr=list(ws.values);assert rr[0][0]=='Lagrangian';truth={int(a[0]):[float(a[i]) for i in (1,3,5)] for a in rr[2:] if a[0] is not None}
  with zipfile.ZipFile(io.BytesIO(blob)) as q:
   read=lambda n:np.array(Image.open(io.BytesIO(q.read(n))),float);a=read('Sample14 Reference.tif')
   for i,k in enumerate((1,3,5)):
    b=read(f'Sample14 L{k} Amp0.1.tif');group=f'Sample14-L{k}'
    for x in range(90,1891,120):
     y=294;v={str(w):fit(crop(a,y,x,w),crop(b,y,x,w),w) for w in W};rows.append(dict(group=group,coord=[y,x],truth=[truth[x][i],0.],est=v))
    print(group,{w:score([r for r in rows if r['group']==group],w) for w in W},flush=True)
 groups={g:{str(w):score([r for r in rows if r['group']==g],w) for w in W} for g in sorted({r['group'] for r in rows})};groups['Sample14']={str(w):score([r for r in rows if r['group'].startswith('Sample14')],w) for w in W};print(groups,flush=True)
 o.write_text(json.dumps(dict(scope=__doc__,seed=165,checks=checks,replays=replays,numpy=np.__version__,source_sha256=j.sha(Path(__file__)),groups=groups,records=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
