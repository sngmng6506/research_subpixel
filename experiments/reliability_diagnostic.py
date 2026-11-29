"""Development-only LOSO confidence diagnostic; no GT features, no neural model."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge

SCENES='Adirondack Jadeplant Motorcycle Piano Pipes Playroom Playtable Recycle Shelves Vintage'.split()
FEATURES='score localmax curvature contrast_ref contrast_target score_gain abs_offset disagreement margin reverse_error'.split()
METHODS='integer parabola equiangular feature gate constant context quadratic'.split()

def pfm(p):
    with p.open('rb') as f:
        assert f.readline().strip()==b'Pf'
        w,h=map(int,f.readline().split()); s=float(f.readline())
        v=np.frombuffer(f.read(),dtype='<f4' if s<0 else '>f4')
    return v.reshape(h,w)[::-1].astype(float)

def gray(p):
    return np.asarray(Image.open(p).convert('RGB'),dtype=float)@np.array([.299,.587,.114])/255

def segment(a,b,e):
    v=e-b; A=a@b; B=a@v; C=b@b; D=b@v; E=v@v; den=B*D-A*E
    ts=[0.,.5]
    if abs(den)>1e-14:
        t=(A*D-B*C)/den
        if 0<t<.5: ts.append(t)
    def score(t):
        u=b+t*v; norm=np.linalg.norm(a)*np.linalg.norm(u)
        return a@u/norm if norm>1e-14 else -np.inf
    vals=[score(t) for t in ts]; k=np.argmax(vals)
    return ts[k], vals[k]

def extract(root,scene,zero_vertical_calibration=False):
    p=root/scene; left,right=[gray(p/f'im{i}.png') for i in (0,1)]
    gt=pfm(p/'disp0GT.pfm')
    if zero_vertical_calibration:
        calibration=dict(line.split('=',1) for line in (p/'calib.txt').read_text().splitlines() if '=' in line)
        assert float(calibration['dymax']) == 0 and float(calibration['dyavg']) == 0
        vert=np.zeros_like(gt)
    else:
        vert=pfm(p/'disp0GTy.pfm')
    mask=np.asarray(Image.open(p/'mask0nocc.png').convert('L'))
    assert left.shape==right.shape==gt.shape==vert.shape==mask.shape
    h,w=left.shape; ndisp=int(dict(s.split('=',1) for s in (p/'calib.txt').read_text().splitlines() if '=' in s)['ndisp'])
    out={k:[] for k in ('oracle','frozen')}
    for y in range(2,h-2,8):
        xs=np.arange(2,w-2,8); xs=xs[(mask[y,xs]==255)&np.isfinite(gt[y,xs])&np.isfinite(vert[y,xs])&(np.abs(vert[y,xs])<=.05)]
        if not len(xs): continue
        patches=[]
        for im in (left,right):
            a=sliding_window_view(im[y-2:y+3],(5,5)).reshape(w-4,25).copy(); a-=a.mean(1,keepdims=True); patches.append(a)
        L,R=patches; ln=np.linalg.norm(L,axis=1); rn=np.linalg.norm(R,axis=1)
        for x in xs:
            a=L[x-2]; n=ln[x-2]; ds=np.arange(min(ndisp,x-1)); ri=x-ds-2
            z=np.divide(R[ri]@a,n*rn[ri],out=np.full(len(ds),-np.inf),where=n*rn[ri]>1e-14)
            for track in out:
                d=gt[y,x]; d0=int(np.floor(d+.5)) if track=='oracle' else int(np.argmax(z)); ix=x-d0-2
                if ix<0 or ix>=len(R) or n*rn[ix]<=1e-14: continue
                b=R[ix]; C=a@b/(n*rn[ix]); par=eq=feat=gain=curv=0.; valid=False
                if 0<ix<len(R)-1 and n*rn[ix-1]>1e-14 and n*rn[ix+1]>1e-14:
                    l,r=R[ix+1],R[ix-1]; A=a@l/(n*rn[ix+1]); B=a@r/(n*rn[ix-1]); curv=2*C-A-B; valid=C>=A and C>=B
                    if valid and 2*curv>1e-14: par=np.clip((B-A)/(2*curv),-.5,.5)
                    m=2*max(C-A,C-B)
                    if valid and m>1e-14: eq=np.clip((B-A)/m,-.5,.5)
                    t1,s1=segment(a,b,l); t2,s2=segment(a,b,r); feat=t2 if s2>s1 else -t1; gain=max(s1,s2)-C
                other=z[np.abs(ds-d0)>1]; alt=np.max(other,initial=-np.inf); margin=C-alt if np.isfinite(alt) else 0.
                li=np.arange(ix,min(len(L),ix+ndisp)); rev=np.divide(L[li]@b,ln[li]*rn[ix],out=np.full(len(li),-np.inf),where=ln[li]*rn[ix]>1e-14)
                reverse=min(8,abs(int(li[np.argmax(rev)])-(x-2)))
                f=[C,float(valid),curv,n/5,rn[ix]/5,gain,abs(feat),abs(feat-par),margin,reverse]
                out[track].append([float(d),d0,par,eq,feat,*f])
    return {k:np.asarray(v).reshape(-1,5+len(FEATURES)) for k,v in out.items()}

def policies(train,test):
    # Learn alpha on bounded target, using the same observable features for each fold.
    d0=train[:,1]; target=np.clip(train[:,0]-d0,-.5,.5); u=train[:,4]; t=test[:,4]
    alpha=np.clip(u@target/max(u@u,1e-14),0,1)
    pred=[np.zeros(len(test)),test[:,2],test[:,3],t,np.where(test[:,6]>0,t,test[:,2]),alpha*t]
    scaler=StandardScaler().fit(train[:,5:]); X=scaler.transform(train[:,5:]); Z=scaler.transform(test[:,5:]); X=np.clip(X,-8,8); Z=np.clip(Z,-8,8)
    for degree in (1,2):
        poly=PolynomialFeatures(degree,include_bias=True); H=poly.fit_transform(X); G=poly.transform(Z)
        coef=Ridge(alpha=1.,fit_intercept=False).fit(H*u[:,None],target).coef_
        pred.append(np.clip(G@coef,0,1)*t)
    return np.column_stack(pred),float(alpha)

def metrics(a,offsets):
    e=offsets+a[:,1,None]-a[:,0,None]; old=np.abs(e[:,0]); phase=a[:,0]%1
    return {m:{'n':len(a),'mae':float(np.mean(np.abs(e[:,k]))),'rmse':float(np.sqrt(np.mean(e[:,k]**2))), 'bad05':float(np.mean(np.abs(e[:,k])>.5)), 'degraded':float(np.mean(np.abs(e[:,k])>old+1e-12)), 'phase_bias':[float(np.mean(e[(phase>=i/10)&(phase<(i+1)/10),k])) if np.any((phase>=i/10)&(phase<(i+1)/10)) else None for i in range(10)]} for k,m in enumerate(METHODS)}

def main():
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('output',type=Path); p.add_argument('--baseline',type=Path,required=True); a=p.parse_args(); a.output.mkdir(exist_ok=False)
    data={s:extract(a.root,s) for s in SCENES}; report={'features':FEATURES,'config':{'stride':8,'radius':2,'max_y':.05,'alpha_ridge':1.,'train_target':'clipped coarse residual','folds':'leave-one-scene-out'},'tracks':{}}
    for track in ('oracle','frozen'):
        old=json.loads((a.baseline/f'{track}-summary.json').read_text()); valid=[s for s in SCENES if len(data[s][track])]; rows=[]; offsets=[]; scenes={}; alpha={}
        for s in valid:
            test=data[s][track]; train=np.concatenate([data[q][track] for q in valid if q!=s]); pred,alpha[s]=policies(train,test); rows.append(test); offsets.append(pred)
            inlier=np.abs(test[:,0]-test[:,1])<=.5; scenes[s]={'all':metrics(test,pred),'inliers':metrics(test[inlier],pred[inlier]) if inlier.any() else None}
        X=np.concatenate(rows); P=np.concatenate(offsets); mask=np.abs(X[:,0]-X[:,1])<=.5
        allm=metrics(X,P); inm=metrics(X[mask],P[mask]); diffs={}
        for subset,m in [('all',allm),('inliers',inm)]:
            for k in METHODS[:4]:
                prev=old[subset]['pooled'][k]; assert prev['n']==m[k]['n'],(track,subset,k,prev['n'],m[k]['n']); assert abs(prev['mae']-m[k]['mae'])<1e-7,(track,subset,k,prev['mae'],m[k]['mae'])
            rng=np.random.default_rng(260130); mm=np.array([[v[subset][k]['mae'] for k in METHODS] for v in scenes.values() if v[subset] is not None]); delta=mm-mm[:,3,None]; boot=delta[rng.integers(len(mm),size=(10000,len(mm)))].mean(1)
            diffs[subset]={k:{'macro_delta_vs_feature':float(delta[:,i].mean()),'ci95':np.quantile(boot[:,i],[.025,.975]).tolist()} for i,k in enumerate(METHODS)}
        curves={}
        for subset,sel in [('all',np.ones(len(X),bool)),('inliers',mask)]:
            x=X[sel]; pp=P[sel]; curves[subset]={}
            for label,confidence in [('score',x[:,5]),('agreement',-x[:,12]),('margin',x[:,13]),('reverse',-x[:,14])]:
                idx=np.argsort(-confidence,kind='stable'); vals=[]
                for fraction in [.25,.5,.75,1.]:
                    keep=idx[:int(np.ceil(len(idx)*fraction))]; z=np.zeros(len(x)); z[keep]=pp[keep,3]; err=np.abs(z+x[:,1]-x[:,0]); vals.append({'fraction':fraction,'mae_with_fallback':float(err.mean()),'accepted_mae':float(err[keep].mean())})
                curves[subset][label]=vals
        report['tracks'][track]={'all':allm,'inliers':inm,'scenes':scenes,'constant_alpha':alpha,'paired_scene':diffs,'risk_coverage':curves}
        np.savez_compressed(a.output/f'{track}_points.npz',rows=X,offsets=P,scene=np.concatenate([np.repeat(s,len(data[s][track])) for s in valid]),features=FEATURES,methods=METHODS)
    report['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(); (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps({t:{s:{k:round(v['mae'],6) for k,v in m[s].items()} for s in ['all','inliers']} for t,m in report['tracks'].items()},indent=2))
if __name__=='__main__': main()
