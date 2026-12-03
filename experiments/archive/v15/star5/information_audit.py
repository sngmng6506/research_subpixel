"""Reference-only conditional linear information audit. No target labels or fitting."""
import numpy as np,json,hashlib
from pathlib import Path
from PIL import Image
from scipy.ndimage import spline_filter,map_coordinates
R=Path(__file__).parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def residual(j,B,scale=None):
    U,d,_=np.linalg.svd(B,full_matrices=False)
    U=U[:,d>1e-10*(d[0] if scale is None else scale)] if len(d) and d[0]>0 else U[:,:0]
    return j-U@(U.T@j)
def info(j,B,L):
    U,d,Q=np.linalg.svd(L,full_matrices=False); Q=Q[d>1e-10*d[0]]
    s=residual(j,B); t=residual(Q@j,Q@B,np.linalg.norm(B,2))
    return float(s@s),float(t@t),float(np.sum((Q@s)**2)/(s@s))
def main():
    p=json.loads((R/'pilot.json').read_text()); f=R.parent/'files'/'DIC_Challenge_Star_Noise_Ref.tif';assert sha(f)==p['hashes']['ref']
    ref=np.asarray(Image.open(f),float); c=spline_filter(ref); y=p['center_y']; records=[]
    dy,dx=np.mgrid[-14:15,-14:15]; dy=dy.ravel();dx=dx.ravel(); X=dx/14;Y=dy/14
    for x in p['xs']:
        a=ref[y+dy,x+dx]; g=(map_coordinates(c,[y+dy+.001,x+dx],order=3,prefilter=False)-map_coordinates(c,[y+dy-.001,x+dx],order=3,prefilter=False))/.002
        L=[]
        for w in [9,19,29]:
            m=(abs(dx)<=w//2)&(abs(dy)<=w//2); b=np.stack([np.ones(m.sum()),a[m]],1); J=g[m,None]*np.stack([np.ones(m.sum()),X[m],Y[m]],1);J=J-b@np.linalg.lstsq(b,J,rcond=None)[0]; assert np.linalg.matrix_rank(J)==3
            q=np.zeros(len(g));q[m]=np.linalg.pinv(J)[0];L.append(q)
        L=np.array(L); assert np.max(abs(L@g-1))<1e-9
        rec={'x':x}
        for name,terms in [('affine',[X,Y]),('even4',[X,Y,Y**2,Y**4]),('quadratic',[X,Y,X**2,X*Y,Y**2])]:
            B=np.column_stack([np.ones(len(g)),a]+[g*t for t in terms]); full,comp,proj=info(g,B,L); assert full>0 and -1e-9<=comp/full<=1+1e-9 and comp/full<=proj+1e-9
            s=residual(g,B); f2,c2,_=info(g,B,s[None,:]);assert abs(c2/f2-1)<1e-9
            rec[name]={'full':full,'compressed':comp,'retention':comp/full,'projection':proj}
        records.append(rec)
    summary={}
    for name in ['affine','even4','quadratic']:
        v=np.array([r[name]['retention'] for r in records]);summary[name]=dict(min=float(v.min()),median=float(np.median(v)),max=float(v.max()),mean=float(v.mean()),below_90=int(sum(v<.9)),below_1e_10=int(sum(v<1e-10)))
    out=dict(scope='fixed reference Jacobian, iid equal intensity noise variance 1, global common brightness/contrast nuisance; no target fits; conditional information not actual accuracy',source_sha256=sha(Path(__file__)),reference_sha256=sha(f),pilot_sha256=sha(R/'pilot.json'),summary=summary,records=records);(R/'information_audit.json').write_text(json.dumps(out,allow_nan=False));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
