"""Retrospective headroom, no fit or tuning. Two fixed candidates affine29/even4.
Compare fixed models, oracle selection (truth only for evaluation), BIC-style
penalty on normalized loss (heuristic, not likelihood), min loss, and midpoint.
Invalid candidates fall back to other valid candidate for adaptive rules only.
Star5 noise separate; Sample14/15 cases pooled within each reference group.
"""
import json,math,hashlib,argparse
from pathlib import Path
R=Path(__file__).parent
T=.1/8.3
EXPECTED={'direct_polynomial.json':'ef7b712a4e7d3a0f6dc819015c6db7d0b5a4d62bf11e86074d03f4cdcd93ecc0','sample14_transfer.json':'a19e0a957bf3cd975256601f9c03c4c76b4a987398db303c2aa1c149d7bd6a33','sample15_transfer.json':'9899a0145bf6ba09fa951e6484a11046ebb70ad706b39d6a6b93c8f1367ebea2'}
def digest(b):return hashlib.sha256(b).hexdigest()
def load(name):
 b=(R/name).read_bytes();assert digest(b)==EXPECTED[name];return json.loads(b)
def hit(x,t):return x is not None and abs(x-t)<=T
def choose(a,b,penalty):
 if a is None:return b
 if b is None:return a
 # choose even4 only when its loss ratio passes the penalty; tie favors affine.
 return b if b['loss']<a['loss']*math.exp(-penalty/841) else a
def audit(pairs):
 out=dict(n=len(pairs),affine=0,even4=0,both=0,affine_only=0,even4_only=0,neither=0,oracle=0,minloss=0,bic_proxy=0,midpoint=0,bic_even4=0,valid_both=0,valid_neither=0)
 for a,b,t in pairs:
  for q in (a,b):
   if q is not None:assert math.isfinite(q['u']) and math.isfinite(q['loss']) and q['loss']>=0
  ha,hb=hit(a['u'] if a else None,t),hit(b['u'] if b else None,t)
  out['affine']+=ha;out['even4']+=hb;out['both']+=ha and hb;out['affine_only']+=ha and not hb;out['even4_only']+=hb and not ha;out['neither']+=not ha and not hb;out['oracle']+=ha or hb
  for key,pen in [('minloss',0),('bic_proxy',2*math.log(841))]:
   q=choose(a,b,pen);out[key]+=hit(q['u'] if q else None,t)
   if key=='bic_proxy':out['bic_even4']+=q is not None and q is b
  m=(a['u']+b['u'])/2 if a is not None and b is not None else (a or b or {}).get('u');out['midpoint']+=hit(m,t)
  out['valid_both']+=a is not None and b is not None;out['valid_neither']+=a is None and b is None
 assert out['both']+out['affine_only']+out['even4_only']+out['neither']==out['n']
 assert out['oracle']==out['both']+out['affine_only']+out['even4_only']
 assert all(out[k]<=out['oracle'] for k in ['affine','even4','minloss','bic_proxy'])
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();assert not args.out.exists()
 a={'u':0.,'loss':1.};b={'u':.04,'loss':.99};assert choose(a,b,0) is b;assert choose(a,b,2*math.log(841)) is a;assert choose(None,b,0) is b;assert choose(None,None,0) is None;assert audit([(a,b,0),(a,b,.04),(a,b,.02)])['oracle']==2;assert audit([(a,b,.02)])['midpoint']==1
 d=load('direct_polynomial.json');groups={}
 for pair,t in [('noise',0.),('def',.5)]:
  q={r['model']:r['estimates'] for r in d['rows'] if r['pair']==pair and r['width']==29};assert len(q['affine'])==len(q['even4'])==len(d['xs']);groups['Star5_'+pair]=[(a,b,t) for a,b in zip(q['affine'],q['even4'])]
 for name in ['sample14','sample15']:
  d=load(name+'_transfer.json');q={(r['case'],r['model']):r['rows'] for r in d['results'] if r['w']==29};groups[name]=[]
  for c in sorted({c for c,m in q}):
   a,b=q[c,'affine'],q[c,'even4'];assert len(a)==len(b)
   for i,(x,y) in enumerate(zip(a,b)):
    if name=='sample14':
     if x is None and y is None: t=0. # irrelevant, both invalid
     else:t=(x or y)['truth']
     if x and y:assert x['x']==y['x'] and x['truth']==y['truth']
     for z in (x,y):
      if z:assert z['x']==d['xs'][i] and abs(abs(z['u']-t)-z['error'])<1e-12
    else:
     assert x['y']==y['y']==40+20*i and x['truth']==y['truth'];t=x['truth'];x,y=x['estimate'],y['estimate']
    groups[name].append((x,y,t))
 results={k:audit(v) for k,v in groups.items()};results['pooled_deformation']=audit(groups['Star5_def']+groups['sample14']+groups['sample15']);print(json.dumps(results,indent=2));args.out.write_text(json.dumps(dict(scope=__doc__,inputs=EXPECTED,tolerance=T,self_checks=6,source_sha256=digest(Path(__file__).read_bytes()),results=results),indent=2)+'\n')
if __name__=='__main__':main()
