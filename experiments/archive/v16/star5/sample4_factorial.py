import io,json,zipfile,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import joint_transfer as j
R=Path(__file__).parent; out=R/'sample4_factorial.json'; assert not out.exists()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(R/'joint_transfer.py')=='39066d7cb1d939adc78d43f370354a80ca9771732387df9fb0818219ec62bf3f'
assert sha(R/'joint_transfer.json')=='e3c0737fd8b2965c8875c9df4cc6844f9616aefabb9477b69f78d54670e04e77'
prior=json.loads((R/'lowband_transfer.json').read_text()); stats={};refs={}
with zipfile.ZipFile(j.prev.lb.ARCH) as z:
 for k in (3,4,5):
  key=f'Sample{k}';blob=z.read(f'2D-Challenge 1.0/{key}.zip');assert hashlib.sha256(blob).hexdigest()==prior['manifest'][key]
  with zipfile.ZipFile(io.BytesIO(blob)) as q:
   assert q.testzip() is None
   read=lambda n:np.array(Image.open(io.BytesIO(q.read(n))),float)
   a=read(prior['groups'][key]['ref']);b=read(next(n for n in q.namelist() if 'X0.00' in n));assert a.shape==b.shape==(512,512)
   stats[key]=dict(ref_sd=float(a.std()),diff_sd=float((b-a).std()),corr=float(np.corrcoef(a.ravel(),b.ravel())[0,1]));refs[key]=a
gain=stats['Sample4']['ref_sd']/stats['Sample3']['ref_sd'];noise=[stats[k]['diff_sd']/np.sqrt(2) for k in ('Sample3','Sample4')]; rows=[]; checks=j.selftest();gc=0
for y in (128,256,384):
 for x in (128,256,384):
  A=refs['Sample3'][y-32:y+33,x-32:x+33].copy();A-=A.mean();F=np.fft.fft2(A)
  for d in (0.,.2,.5,.8,1.):
   B=np.fft.ifft2(F*np.exp(-2j*np.pi*(j.FX+j.FY)*d)).real
   c=j.fit(A,B,'cubic');l=j.fit(gain*A,gain*B,'cubic');assert None not in c and None not in l and np.max(np.abs(np.array(c)-l))<1e-5;gc+=1
   for seed in (164,165):
    rng=np.random.default_rng(np.random.SeedSequence([seed,y,x,int(d*10)]));na=rng.normal(size=A.shape);nb=rng.normal(size=B.shape)
    for gi,g in enumerate((1.,gain)):
     for ni,s in enumerate(noise):
      v=j.fit(g*A+s*na,g*B+s*nb,'cubic');rows.append(dict(coord=[y,x],truth=[d,d],seed=seed,contrast=gi,noise=ni,est={'cubic':v}))
scores={f'c{gi}n{ni}':j.prev.score([r for r in rows if r['contrast']==gi and r['noise']==ni],'cubic') for gi in (0,1) for ni in (0,1)}
report=dict(stats=stats,gain=gain,noise=noise,checks=checks,gainchecks=gc,scores=scores,records=rows);print({k:v for k,v in report.items() if k!='records'});out.write_text(json.dumps(report,indent=2,allow_nan=False))
