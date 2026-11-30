"""Development scene-level interval calibration; not external validation."""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def quantile(a, k):
    return float(np.partition(a,k-1)[k-1]) if 1<=k<=len(a) else float('inf')

def run(path):
    a=np.load(path); X=a['rows']; scene=a['scene']; names=np.array(sorted(set(scene))); names=np.random.default_rng(260201).permutation(names)
    err=np.abs(X[:,1]+X[:,4]-X[:,0]); inlier=np.abs(X[:,0]-X[:,1])<=.5
    assert len(names)==9
    out={}; records=[]
    for scope,n in [('constant',0),('local',8),('full',10)]:
        widths={m:np.empty(len(X)) for m in ('pooled','scene')}; folds=[]
        for i,s in enumerate(names):
            trnames=np.roll(names,-i)[1:5]; canames=np.roll(names,-i)[5:]; tr=np.isin(scene,trnames); ca=np.isin(scene,canames); te=scene==s
            assert not np.any(tr&ca|tr&te|ca&te)
            if n:
                z=X[:,5:5+n]; sc=StandardScaler().fit(z[tr]); z=np.clip(sc.transform(z),-8,8); model=Ridge(alpha=1).fit(z[tr],np.log(err[tr]+.02)); scale=np.exp(np.clip(model.predict(z),np.log(.02),np.log(100)))
            else:scale=np.ones(len(X))
            score=err/scale
            qpool=quantile(score[ca],math.ceil(.9*(int(ca.sum())+1)))
            qs=[quantile(score[scene==c],math.ceil(.9*int((scene==c).sum()))) for c in canames]; qscene=max(qs)
            for m,q in [('pooled',qpool),('scene',qscene)]:widths[m][te]=q*scale[te]
            folds.append(dict(test=str(s),train=trnames.tolist(),calibration=canames.tolist(),qpool=qpool,qscene=qscene))
        for m,w in widths.items():
            subsets={}
            for label,sel in [('all',np.ones(len(X),bool)),('inliers',inlier)]:
                e=err[sel]; h=w[sel]; ss=scene[sel]; covered=e<=h+1e-12
                by={str(s):float(covered[ss==s].mean()) for s in np.unique(ss)}
                tol={}
                for t in [.1,.25,.5]:
                    accepted=h<=t; bad=e>t; count=int(accepted.sum()); tol[str(t)]={'accepted':float(accepted.mean()),'accepted_count':count,'bad_given_accepted':float(bad[accepted].mean()) if count else None,'joint_accepted_bad':float((accepted&bad).mean())}
                subsets[label]=dict(n=len(e),coverage=float(covered.mean()),macro_coverage=float(np.mean(list(by.values()))),scene_success=sum(v>=.9-1e-12 for v in by.values()),scenes=len(by),scene_coverage=by,median_halfwidth=float(np.median(h)),mean_halfwidth=float(h.mean()),tolerance=tol)
            out[scope+'_'+m]=dict(subsets=subsets,folds=folds)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args();r={'seed':260201,'input_sha256':{},'tracks':{}}
    for track in ['oracle','frozen']:
        f=a.root/(track+'_points.npz');r['input_sha256'][track]=hashlib.sha256(f.read_bytes()).hexdigest();r['tracks'][track]=run(f)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    for track,methods in r['tracks'].items():
        print(track)
        for m,v in methods.items():
            s=v['subsets']['all']; t=s['tolerance']['0.25'];print(m, 'coverage',round(s['coverage'],4),'scene success',s['scene_success'],'median halfwidth',round(s['median_halfwidth'],4),'accepted .25',round(t['accepted'],4),'bad|accepted',t['bad_given_accepted'])
