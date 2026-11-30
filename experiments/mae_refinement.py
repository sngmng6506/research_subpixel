"""Development LOSO smooth absolute loss with objective-gap certificate."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from scipy.linalg import solve
LAM=.001; EPS=.02; TOL=1e-9

def design(X,Z):
    s=StandardScaler().fit(X); p=PolynomialFeatures(2,include_bias=True)
    return p.fit_transform(np.clip(s.transform(X),-8,8)),p.transform(np.clip(s.transform(Z),-8,8))
def ridge(X,y):return Ridge(alpha=1.,fit_intercept=False).fit(X,y).coef_
def fit(X,y):
    b=ridge(X,y); n=len(y)
    def value(b):return float(np.hypot(X@b-y,EPS).mean()+LAM/2*(b@b))
    for it in range(101):
        e=X@b-y; v=np.hypot(e,EPS); g=X.T@(e/v)/n+LAM*b
        gap=float(g@g/(2*LAM))
        if gap<=TOL or it==100:break
        H=(X.T*(EPS**2/v**3))@X/n+LAM*np.eye(X.shape[1]); d=solve(H,g,assume_a='pos'); a=1.; f=value(b)
        while a>2**-40 and value(b-a*d)>f-1e-4*a*(g@d):a*=.5
        if a<=2**-40:break
        b-=a*d
    return b,dict(certified=gap<=TOL,iterations=it,gap=gap,objective=value(b))
def metric(t,u):
    e=abs(t-u); return dict(n=len(e),mae=float(e.mean()),rmse=float(np.sqrt(np.mean(e**2))),bad05=float(np.mean(e>.5)),degraded=float(np.mean(e>abs(t)+1e-12)))
def run(path):
    a=np.load(path); X=a['rows']; scenes=a['scene']; t=X[:,0]-X[:,1]; y=np.clip(t,-.5,.5); u=X[:,4]; pred={str(k):a['offsets'][:,i].copy() for i,k in enumerate(a['methods'])}; cert=[]
    for scope,n in [('local',8),('full',10)]:
        for m in ('shrink','smooth_shrink','smooth_direct'):pred[scope+'_'+m]=np.zeros(len(t))
        for s in np.unique(scenes):
            tr=scenes!=s; te=~tr
            H,G=design(X[tr,5:5+n],X[te,5:5+n]); W=H*u[tr,None]
            pred[scope+'_shrink'][te]=np.clip(G@ridge(W,y[tr]),0,1)*u[te]
            b,info=fit(W,y[tr]); pred[scope+'_smooth_shrink'][te]=np.clip(G@b,0,1)*u[te]; cert.append(dict(scope=scope,method='shrink',scene=str(s),**info))
            F=np.column_stack([X[:,5:5+n],X[:,2:5]]); H,G=design(F[tr],F[te]); b,info=fit(H,y[tr]); pred[scope+'_smooth_direct'][te]=np.clip(G@b,-.5,.5);cert.append(dict(scope=scope,method='direct',scene=str(s),**info))
    assert np.max(abs(pred['full_shrink']-pred['quadratic']))<1e-7
    out={'certificates':cert,'subsets':{}}
    for subset,m in [('all',np.ones(len(t),bool)),('inliers',abs(t)<=.5)]:
        out['subsets'][subset]={'pooled':{k:metric(t[m],v[m]) for k,v in pred.items()},'scenes':{str(s):{k:metric(t[m&(scenes==s)],v[m&(scenes==s)]) for k,v in pred.items()} for s in np.unique(scenes[m])}}
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args();r={'config':dict(eps=EPS,lam=LAM,tol=TOL),'input_sha256':{},'tracks':{}}
    for track in ('oracle','frozen'):
        f=a.root/(track+'_points.npz');r['input_sha256'][track]=hashlib.sha256(f.read_bytes()).hexdigest();r['tracks'][track]=run(f)
    a.output.write_text(json.dumps(r,indent=2)+'\n')
    for k,v in r['tracks'].items():
        print(k,'certified',sum(c['certified'] for c in v['certificates']),len(v['certificates']),'max_gap',max(c['gap'] for c in v['certificates']))
        for subset,s in v['subsets'].items():print(subset,{m:round(x['mae'],6) for m,x in s['pooled'].items()})
