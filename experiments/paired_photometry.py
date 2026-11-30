"""Paired Eval3 Q photometric variants; no independent scene or metrology guarantee."""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view

PAIRS=[('Motorcycle','MotorcycleE'),('Piano','PianoL')]
FILES={'MiddEval3-data-Q.zip':['im0.png','im1.png','calib.txt'],'MiddEval3-GT0-Q.zip':['disp0GT.pfm','mask0nocc.png'],'MiddEval3-GTy-Q.zip':['disp0GTy.pfm']}
def pfm(raw):
    f=io.BytesIO(raw); assert f.readline().strip()==b'Pf'; w,h=map(int,f.readline().split()); s=float(f.readline()); return np.frombuffer(f.read(),dtype='<f4' if s<0 else '>f4').reshape(h,w)[::-1].astype(float)
def gray(raw):return np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'),dtype=float)@np.array([.299,.587,.114])/255

def segment(a,b,v):
    A=a@b; B=a@v; C=b@b; D=b@v; E=v@v; den=B*D-A*E; ts=[0.,.5]
    if abs(den)>1e-14:
        t=(A*D-B*C)/den
        if 0<t<.5:ts.append(t)
    def score(t):
        z=b+t*v; d=np.linalg.norm(a)*np.linalg.norm(z); return a@z/d if d>1e-14 else -np.inf
    scores=[score(t) for t in ts]; k=np.argmax(scores); return ts[k],scores[k]

def refine(a,R,rn,ix,n):
    l,b,r=R[ix+1],R[ix],R[ix-1]; L,C,H=[a@R[j]/(n*rn[j]) for j in (ix+1,ix,ix-1)]; den=2*(2*C-L-H)
    par=np.clip((H-L)/den,-.5,.5) if C>=max(L,H) and den>1e-14 else 0.
    t1,s1=segment(a,b,l-b);t2,s2=segment(a,b,r-b);return [par,t2 if s2>s1 else -t1]

def extract(A,B):
    assert all(A[k]==B[k] for k in A if k!='im1.png') and A['im1.png']!=B['im1.png']
    left=gray(A['im0.png']); rights=[gray(a['im1.png']) for a in (A,B)]; gt=pfm(A['disp0GT.pfm']); dy=pfm(A['disp0GTy.pfm']); mask=np.asarray(Image.open(io.BytesIO(A['mask0nocc.png'])).convert('L'))
    h,w=left.shape;assert all(v.shape==(h,w) for v in rights+[gt,dy,mask]); ndisp=int(dict(s.split('=',1) for s in A['calib.txt'].decode().splitlines() if '=' in s)['ndisp']); out={k:[] for k in ('oracle','frozen')}; counts={k:dict(eligible=0,excluded=0) for k in out};
    for y in range(2,h-2,8):
        xs=np.arange(2,w-2,8);xs=xs[(mask[y,xs]==255)&np.isfinite(gt[y,xs])&np.isfinite(dy[y,xs])&(abs(dy[y,xs])<=.25)]
        if not len(xs):continue
        patches=[]
        for im in [left]+rights:
            p=sliding_window_view(im[y-2:y+3],(5,5)).reshape(w-4,25).copy();p-=p.mean(1,keepdims=True);patches.append(p)
        L,R,S=patches; ln,rn,sn=[np.linalg.norm(p,axis=1) for p in patches]
        for x in xs:
            a=L[x-2]; n=ln[x-2]; d=gt[y,x]; ds=np.arange(min(ndisp,x-1));ri=x-ds-2;z=np.divide(R[ri]@a,n*rn[ri],out=np.full(len(ds),-np.inf),where=n*rn[ri]>1e-14)
            for track,d0 in [('oracle',int(np.floor(d+.5))),('frozen',int(np.argmax(z)))]:
                counts[track]['eligible']+=1; ix=x-d0-2
                if (track=='frozen' and not np.isfinite(z).any()) or not 0<ix<len(R)-1 or n*min(rn[ix-1:ix+2].min(),sn[ix-1:ix+2].min())<=1e-14:
                    counts[track]['excluded']+=1;continue
                out[track].append([d,d0,abs(dy[y,x]),*refine(a,R,rn,ix,n),*refine(a,S,sn,ix,n)])
    return {k:np.asarray(v).reshape(-1,7) for k,v in out.items()},counts

def metrics(X,i):
    if not len(X):return {'n':0}
    e=X[:,1,None]+X[:,[i,i+2]]-X[:,0,None];m=e.mean(1);diff=abs(e[:,0]-e[:,1]);bad=np.max(abs(e),axis=1)>.25; a={}
    for th in [.05,.1,.25]:
        ok=diff<=th; a[str(th)]={'accepted':int(ok.sum()),'bad':int((ok&bad).sum()),'conditional_bad':float(bad[ok].mean()) if ok.any() else None,'joint':float((ok&bad).mean())}
    return dict(n=len(X),mae_original=float(abs(e[:,0]).mean()),mae_variant=float(abs(e[:,1]).mean()),mae_average=float(abs(m).mean()),rmse_average=float(np.sqrt(np.mean(m*m))),mean_disagreement=float(diff.mean()),both_correct=float((~bad).mean()),mse_common=float(np.mean(m*m)),mse_differential=float(np.mean(diff*diff)/4),acceptance=a)

def main():
    p=argparse.ArgumentParser();p.add_argument('archive_dir',type=Path);p.add_argument('output',type=Path);args=p.parse_args(); report={'config':{'stride':8,'radius':2,'max_offset':.5,'tau':.25,'shared_coarse':True},'archive_sha256':{},'pairs':{}}
    data={s:{} for pair in PAIRS for s in pair}
    for name,files in FILES.items():
        f=args.archive_dir/name;report['archive_sha256'][name]=hashlib.sha256(f.read_bytes()).hexdigest()
        with zipfile.ZipFile(f) as z:
            for s in data:
                for k in files:data[s][k]=z.read(f'MiddEval3/trainingQ/{s}/{k}')
    for a,b in PAIRS:
        arr,counts=extract(data[a],data[b]);result={'byte_equality':{k:data[a][k]==data[b][k] for k in data[a]},'counts_at_025':counts,'tracks':{}}
        for track,X in arr.items():
            result['tracks'][track]={}
            for y in [.05,.25]:
                m=X[:,2]<=y; r={}
                for subset,sel in [('all',m),('inliers',m&(abs(X[:,0]-X[:,1])<=.5))]:r[subset]={k:metrics(X[sel],i) for k,i in [('parabola',3),('feature',4)]}
                result['tracks'][track][str(y)]=r
        report['pairs'][a+'-'+b]=result
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for k,r in report['pairs'].items():
        print(k,r['counts_at_025']);
        for t,v in r['tracks'].items():
            for y,s in v.items():print(t,y,s['inliers']['feature'], 'all n=',s['all']['feature']['n'])
if __name__=='__main__':main()
