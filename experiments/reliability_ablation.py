"""Fixed-sample development LOSO; v3.0 point arrays, not external validation."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.metrics import roc_auc_score,brier_score_loss

def design(X,Z):
    s=StandardScaler().fit(X); p=PolynomialFeatures(2,include_bias=True)
    return p.fit_transform(np.clip(s.transform(X),-8,8)),p.transform(np.clip(s.transform(Z),-8,8))
def ridge(X,y):return Ridge(alpha=1.,fit_intercept=False).fit(X,y).coef_
def robust(X,y):
    def fun(b):
        e=X@b-y; v=np.sqrt(e*e+.02**2)
        return v.mean()+.0005*(b@b), X.T@(e/v)/len(y)+.001*b
    r=minimize(fun,ridge(X,y),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-10,'gtol':1e-6})
    return r.x,{'success':bool(r.success),'iterations':int(r.nit),'message':str(r.message)}
def metric(e,base):
    return {'n':len(e),'mae':float(np.mean(abs(e))),'rmse':float(np.sqrt(np.mean(e*e))),'bad05':float(np.mean(abs(e)>.5)),'degraded':float(np.mean(abs(e)>abs(base)+1e-12))}
def run(p):
    a=np.load(p); X=a['rows']; scene=a['scene']; old=a['offsets']; names=list(a['methods']); t=X[:,0]-X[:,1]; y=np.clip(t,-.5,.5); mask=abs(t)<=.5; u=X[:,4]; pred={k:old[:,i].copy() for i,k in enumerate(names)}; fits=[]; probs={};
    for scope,n in [('local',8),('full',10)]:
        for m in ['shrink','direct','robust']+(['mixture'] if p.stem.startswith('frozen') else []):pred[scope+'_'+m]=np.zeros(len(X))
        if p.stem.startswith('frozen'):probs[scope]=np.zeros(len(X))
        for s in np.unique(scene):
            tr=scene!=s; te=~tr; H,G=design(X[tr,5:5+n],X[te,5:5+n]);
            pred[scope+'_shrink'][te]=np.clip(G@ridge(H*u[tr,None],y[tr]),0,1)*u[te]
            F=np.column_stack([X[:,5:5+n],X[:,2:5]]); H,G=design(F[tr],F[te]);
            pred[scope+'_direct'][te]=np.clip(G@ridge(H,y[tr]),-.5,.5)
            b,info=robust(H,y[tr]); pred[scope+'_robust'][te]=np.clip(G@b,-.5,.5); fits.append({'scope':scope,'scene':str(s),**info})
            if scope in probs:
                m=mask[tr]; cl=LogisticRegression(C=1,max_iter=1000,fit_intercept=False).fit(H,m); pp=cl.predict_proba(G)[:,1]; probs[scope][te]=pp
                pred[scope+'_mixture'][te]=np.clip(pp*(G@ridge(H[m],y[tr][m]))+(1-pp)*(G@ridge(H[~m],y[tr][~m])),-.5,.5)
    assert np.max(abs(pred['full_shrink']-pred['quadratic']))<1e-7
    for v in pred.values():assert np.max(abs(v))<=.50000001 and np.allclose(abs(t-v),abs(t-y)+abs(y-v),atol=1e-10)
    out={'optimization':fits,'subsets':{},'classification':{k:{'auc':roc_auc_score(mask,v),'brier':brier_score_loss(mask,v)} for k,v in probs.items()}}
    for subset,sel in [('all',np.ones(len(X),bool)),('inliers',mask)]:
        scenes={str(s):{k:metric((v-t)[sel&(scene==s)],t[sel&(scene==s)]) for k,v in pred.items()} for s in np.unique(scene[sel])}
        pooled={k:metric((v-t)[sel],t[sel]) for k,v in pred.items()}; paired={}
        for k in pred:
            delta=np.array([m[k]['mae']-m['quadratic']['mae'] for m in scenes.values()]); rng=np.random.default_rng(260131); boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
            paired[k]={'macro_delta_vs_quadratic':float(delta.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'wins':int(sum(delta< -1e-12)),'macro_delta_vs_feature':float(np.mean([m[k]['mae']-m['feature']['mae'] for m in scenes.values()]))}
        out['subsets'][subset]={'pooled':pooled,'scenes':scenes,'paired':paired}
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args(); r={'input_sha256':{},'tracks':{}}
    for t in ['oracle','frozen']:
        f=a.root/(t+'_points.npz');r['input_sha256'][t]=hashlib.sha256(f.read_bytes()).hexdigest();r['tracks'][t]=run(f)
    a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({t:{s:{k:round(v['mae'],6) for k,v in a['pooled'].items()} for s,a in m['subsets'].items()} for t,m in r['tracks'].items()},indent=2))
