"""A2 exploratory synthetic screen; python a2_phase_pilot.py."""
import torch, math, json, time
from torch import nn
from pathlib import Path
torch.set_num_threads(1)
N=64
K=31
omega=2*math.pi*torch.arange(1,K+1)/N
def generate(n,seed,mode):
    g=torch.Generator().manual_seed(seed)
    rand=lambda *s:torch.rand(*s,generator=g)
    normal=lambda *s:torch.randn(*s,generator=g)
    d=rand(n)*1-.5
    # independent periodic textures, same optics within pair, high-res continuous Fourier series
    m=torch.arange(1,97).float()
    w=2*math.pi*m.double()/N
    decay=(.3+1.4*rand(n,1)) if mode!='ood_texture' else (0.05+.2*rand(n,1))
    blur=(.25+.65*rand(n,1)) if mode!='ood_alias' else (.03+.12*rand(n,1))
    amp=normal(n,96)*m.pow(-decay)*torch.exp(-.5*(blur*w)**2)*torch.sinc(w/(2*math.pi))
    if mode!='ood_alias': amp[:,32:]=0
    amp[:,31]=0
    phase=rand(n,96)*2*math.pi
    x=torch.arange(N).float()
    def render(shift):
        return torch.cat([(amp[j:j+256,:,None].double()*torch.cos(w.double()[None,:,None]*(x.double()[None,None,:]-shift[j:j+256,None,None].double())+phase[j:j+256,:,None].double())).sum(1).float() for j in range(0,n,256)])
    a,b=render(torch.zeros(n)),render(d)
    scale=a.std(1,keepdim=True).clamp_min(1e-6)
    a,b=a/scale,b/scale
    if mode!='ideal':
        noise=.015+.065*rand(n,1) if mode!='ood_noise' else .10+.10*rand(n,1)
        a=a+noise*normal(n,N); b=b+noise*normal(n,N)
    b=b*(.7+.6*rand(n,1))
    return a,b,d
def features(a,b):
    A=torch.fft.rfft(a)[:,1:32]/N; B=torch.fft.rfft(b)[:,1:32]/N
    C=B*A.conj()
    ph=-torch.angle(C)/omega
    valid=(A.abs()>1e-4)&(B.abs()>1e-4)&~((C.real<0)&(C.imag.abs()<1e-12))
    # symmetric context, common to both learned heads
    lo=torch.minimum(A.abs(),B.abs()); hi=torch.maximum(A.abs(),B.abs())
    f=torch.stack([omega.expand_as(ph)/math.pi,torch.log(lo+1e-6),torch.log(hi+1e-6),
                   C.real/(C.abs()+1e-8),C.imag.abs()/(C.abs()+1e-8),ph.abs()],-1)
    f=torch.where(valid[:,:,None],f,0.)
    return f,torch.where(valid,ph,0.),valid
def combine(logits,ph,mask):
    assert mask.any(1).all()
    return (logits.masked_fill(~mask,-1e9).softmax(1)*ph).sum(1).clamp(-.5,.5)
class Head(nn.Module):
    def __init__(self,physics):
        super().__init__(); self.physics=physics
        self.net=nn.Sequential(nn.Linear(7,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,f,ph,mask):
        # same parameters, input information, swap symmetry; physics head constrained convex fusion
        plus=self.net(torch.cat([f,ph[:,:,None]],-1)).squeeze(-1)
        minus=self.net(torch.cat([f,-ph[:,:,None]],-1)).squeeze(-1)
        if self.physics: return combine((plus+minus)/2,ph,mask)
        return (((plus-minus)/2*mask).sum(1)/mask.sum(1)).clamp(-.5,.5)
def classical(a,b,f,ph,mask):
    A=torch.fft.rfft(a)[:,1:32]/N; B=torch.fft.rfft(b)[:,1:32]/N
    # high-SNR phase precision proxy with both noisy images
    weight=omega.square()/(A.abs().square().clamp_min(1e-12).reciprocal()+B.abs().square().clamp_min(1e-12).reciprocal())
    uniform=combine(torch.zeros_like(ph),ph,mask)
    snr=combine(weight.clamp_min(1e-20).log(),ph,mask)
    grid=torch.linspace(-.5,.5,129)
    C=B*A.conj()
    wd=2*math.pi*torch.arange(1,K+1,dtype=torch.float64)/N
    score=C.real.double()@torch.cos(wd[:,None]*grid.double())-C.imag.double()@torch.sin(wd[:,None]*grid.double())
    zncc=grid[score.argmax(1)]
    return {'uniform':uniform,'snr':snr,'fourier_grid':zncc}
def metrics(pred,d):
    err=pred-d
    bins=torch.bucketize(d,torch.linspace(-.5,.5,11)[1:-1])
    return {'rmse':float(err.square().mean().sqrt()),'bias':float(err.mean()),
            'phase_max_bias':max(abs(float(err[bins==i].mean())) for i in range(10))}
def main():
    start=time.time()
    modes=['ideal','id','ood_texture','ood_alias','ood_noise']
    tests={}
    for j,mode in enumerate(modes):
        a,b,d=generate(1500,900+j,mode)
        f,ph,mask=features(a,b)
        tests[mode]=(f,ph,mask,d)
        if mode=='ideal':
            assert (combine(torch.zeros_like(ph),ph,mask)-d).abs().max()<2e-4
            assert (classical(a,b,f,ph,mask)['fourier_grid']-d).abs().max()<.004
    baseline={}
    for j,mode in enumerate(modes):
        a,b,d=generate(1500,900+j,mode)
        f,ph,mask=features(a,b)
        baseline[mode]={name:metrics(pred,d) for name,pred in classical(a,b,f,ph,mask).items()}
    runs=[]
    for seed in [11,22,33]:
        a,b,d=generate(10000,seed,'id')
        f,ph,mask=features(a,b)
        for n in [100,1000,10000]:
            for phys in [False,True]:
                torch.manual_seed(seed)
                model=Head(phys)
                opt=torch.optim.Adam(model.parameters(),lr=.002)
                gen=torch.Generator().manual_seed(seed+100)
                for step in range(300):
                    idx=torch.randint(n,(64,),generator=gen)
                    pred=model(f[idx],ph[idx],mask[idx])
                    loss=(pred-d[idx]).square().mean()
                    opt.zero_grad();loss.backward();opt.step()
                with torch.no_grad():
                    scores={mode:metrics(model(ff,pp,mm),dd) for mode,(ff,pp,mm,dd) in tests.items()}
                    ff,pp,mm,dd=tests['id']
                    swap=float((model(ff,pp,mm)+model(ff,-pp,mm)).abs().max())
                    assert swap<1e-6
                runs.append({'seed':seed,'n':n,'model':'physics' if phys else 'direct','scores':scores,'swap_max':swap,'parameters':sum(p.numel() for p in model.parameters())})
    result={'torch':torch.__version__,'baseline':baseline,'runs':runs,'seconds':time.time()-start,'config':{'N':N,'steps':300,'batch':64,'lr':.002,'test_per_mode':1500,'seeds':[11,22,33]}}
    Path(__file__).with_name('a2_phase_pilot_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'baseline':{m:{k:round(v['rmse'],6) for k,v in b.items()} for m,b in baseline.items()},'means':{str(n):{method:{m:round(sum(r['scores'][m]['rmse'] for r in runs if r['n']==n and r['model']==method)/3,6) for m in modes} for method in ['direct','physics']} for n in [100,1000,10000]},'seconds':result['seconds']},indent=2))
if __name__=='__main__': main()
