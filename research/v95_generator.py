"""Periodic 2D physical translation benchmark. See BENCHMARK_V95_MANIFEST.md."""
import json, hashlib
from pathlib import Path
import numpy as np
from scipy.special import j1
N=24; OS=4; H=N*OS; SIGMA=.03
F=np.fft.fftfreq(H,d=1/OS); FX,FY=np.meshgrid(F,F); KX=2*np.pi*FX; KY=2*np.pi*FY; K2=KX*KX+KY*KY
MASK=(abs(FX*N)<=18.00001)&(abs(FY*N)<=18.00001); AP=np.sinc(FX)*np.sinc(FY)
XX,YY=np.meshgrid(np.arange(H)/OS,np.arange(H)/OS)
SPLIT=[('train','gaussian','isotropic',95101,512),('train','gaussian','anisotropic',95102,512),('val','gaussian','isotropic',95201,128),('val','gaussian','anisotropic',95202,128),('id','gaussian','isotropic',95301,256),('id','gaussian','anisotropic',95302,256),('optical','gaussian','line',95401,256),('optical','gaussian','disk',95402,256),('texture','blobs','isotropic',95501,256),('texture','blobs','anisotropic',95502,256),('joint','blobs','line',95601,256),('joint','blobs','disk',95602,256)]
def fft(x):return np.fft.fft2(x,norm='forward')
def ifft(x):return np.fft.ifft2(x,norm='forward')
def texture(rng,kind):
    if kind=='gaussian':
        a=fft(rng.normal(size=(H,H)))*(1+(N*N)*(FX*FX+FY*FY))**(-.7)
    elif kind=='blobs':
        field=np.zeros((H,H))
        for _ in range(24):
            x,y=rng.uniform(0,N,2); sx,sy=rng.uniform(.3,1.8,2)
            dx=(XX-x+N/2)%N-N/2; dy=(YY-y+N/2)%N-N/2
            field+=rng.normal()*np.exp(-.5*((dx/sx)**2+(dy/sy)**2))
        a=fft(field)
    else:raise ValueError(kind)
    a*=MASK;a[0,0]=0;return a/ifft(a).real.std()
def optics(rng,kind):
    base=np.exp(-.5*.55**2*K2); theta=rng.uniform(0,np.pi); p=KX*np.cos(theta)+KY*np.sin(theta); q=-KX*np.sin(theta)+KY*np.cos(theta)
    if kind=='isotropic': s=rng.uniform(.15,.9); h=np.exp(-.5*s*s*K2)
    elif kind=='anisotropic': s,t=rng.uniform(.15,.9,2); h=np.exp(-.5*(s*s*p*p+t*t*q*q))
    elif kind=='line': h=np.sinc(rng.uniform(1,3)*p/(2*np.pi))
    elif kind=='disk': z=rng.uniform(.6,1.6)*np.sqrt(K2);h=np.ones_like(z);np.divide(2*j1(z),z,out=h,where=z!=0)
    else:raise ValueError(kind)
    return base*h
def sample(a):return ifft(a).real[::OS,::OS]
def render(a,h,u=0.,gain=1.,offset=0.,dv=0.,ap=AP):
    c=a*h*ap*np.exp(-1j*KX*u-.5*K2*dv); return gain*sample(c)+offset

def derivatives(a,h,u,gain,offset,dv):
    c=a*h*AP*np.exp(-1j*KX*u-.5*K2*dv)
    return np.stack([gain*sample(-1j*KX*c),sample(c),np.ones((N,N)),gain*sample(-.5*K2*c)],axis=-1).reshape(-1,4)
def generate(rng,scene,family):
    a=texture(rng,scene); h=optics(rng,family); u=rng.uniform(-.45,.45); gain=rng.uniform(.9,1.1); offset=rng.uniform(-.1,.1);dv=rng.uniform(-.08,.08)
    r=render(a,h)+rng.normal(0,SIGMA,(N,N));t=render(a,h,u,gain,offset,dv)+rng.normal(0,SIGMA,(N,N))
    return dict(reference=r,target=t,u=u,oracle_derivatives=derivatives(a,h,u,gain,offset,dv))
def residual(g,H):
    U,s,_=np.linalg.svd(H,full_matrices=False); U=U[:,s>1e-12*max(1.,float(s.max(initial=0.)))];return g-U@(U.T@g)
def quad_ap(n):
    p=(np.arange(n)+.5)/n-.5
    return np.cos(KX[...,None]*p).mean(-1)*np.cos(KY[...,None]*p).mean(-1)
def run():
    rng=np.random.default_rng(95000); rows=[]; checks=0; worst=[0.,0.,0.,0.]; worst_quad=np.zeros(3); minfi=float('inf')
    assert len({s[3] for s in SPLIT})==len(SPLIT); checks+=1
    a=np.zeros((H,H),complex);a[0,1]=a[0,-1]=.5
    assert np.max(abs(render(a,np.ones_like(FX),.3,ap=np.ones_like(FX))-np.cos(2*np.pi*(XX[::OS,::OS]-.3)/N)))<1e-12;checks+=1
    qa=[quad_ap(n) for n in (8,16,32)]
    for scene in ('gaussian','blobs'):
      for family in ('isotropic','anisotropic','line','disk'):
        for j in range(8):
            a=texture(rng,scene);h=optics(rng,family); p=np.array([rng.uniform(-.45,.45),rng.uniform(.9,1.1),rng.uniform(-.1,.1),rng.uniform(-.08,.08)])
            c=a*h*AP*np.exp(-1j*KX*p[0]-.5*K2*p[3]); assert abs(ifft(c).imag).max()<1e-12;checks+=1
            assert np.array_equal(render(a,h),render(a,h,0,1,0,0));checks+=1
            exact=render(a,h,*p); scale=np.sqrt(np.mean((render(a,h,*p,ap=np.ones_like(AP))-p[2])**2)); errs=[float(np.sqrt(np.mean((render(a,h,*p,ap=q)-exact)**2))/scale) for q in qa]
            assert errs[2]<=errs[1]+1e-12 and errs[1]<=errs[0]+1e-12 and errs[2]<.002;checks+=1;worst_quad=np.maximum(worst_quad,errs)
            jac=derivatives(a,h,*p); fd=[]
            for i in range(4):
                d=np.zeros(4);d[i]=1e-5; num=(render(a,h,*(p+d))-render(a,h,*(p-d))).ravel()/2e-5
                err=np.linalg.norm(num-jac[:,i])/np.linalg.norm(jac[:,i]);assert err<1e-6;checks+=1;fd.append(float(err))
            worst=np.maximum(worst,fd);g=jac[:,0]; nuisance=jac[:,1:];v=residual(g,nuisance);fi=v@v/SIGMA**2;assert fi>0;checks+=1;minfi=min(minfi,fi)
            B=np.linalg.qr(rng.normal(size=(N*N,4)))[0]; vc=residual(B.T@g,B.T@nuisance); eta=(vc@vc)/(v@v); assert eta<=1+1e-12;checks+=1
            rows.append(dict(scene=scene,optics=family,case=j,quadrature=errs,derivative=fd,fi=float(fi),random_k4_retention=float(eta)))
    x=generate(np.random.default_rng(95001),'gaussian','isotropic');y=generate(np.random.default_rng(95001),'gaussian','isotropic');assert all(np.array_equal(x[k],y[k]) for k in x);checks+=1
    report=dict(checks=checks,unit_scenes=len(rows),max_derivative_error=list(worst),max_quadrature_error=worst_quad.tolist(),min_conditional_fi=minfi,split=[dict(partition=p,scene=s,optics=o,seed=k,n=n) for p,s,o,k,n in SPLIT],planned_count=sum(s[-1] for s in SPLIT),rows=rows,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
if __name__=='__main__':run()
