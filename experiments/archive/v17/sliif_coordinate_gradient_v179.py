"""Independent CPU scalar mixture probe; not LIIF-S execution or image benchmark."""
import json
from pathlib import Path
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

def terms(x):
    g = torch.stack((.5 + .2*x, .5 - .2*x))
    e = torch.stack((x + .2*x*x, 2*x - .1*x*x))
    return g,e

def predict(x, detached=False):
    g,e=terms(x)
    return (g*(e.detach() if detached else e)).sum()

checks=0
rows=[]
for i in range(101):
    x=torch.tensor(-.5+i/100,requires_grad=True)
    a=predict(x); b=predict(x,True)
    da=torch.autograd.grad(a,x)[0].item(); db=torch.autograd.grad(b,x)[0].item()
    h=1e-5
    fd=((predict(x.detach()+h,True)-predict(x.detach()-h,True))/(2*h)).item()
    g,e=terms(x.detach()); missing=(g*torch.stack((1+.4*x.detach(),2-.2*x.detach()))).sum().item()
    assert a.item()==b.item(); checks+=1
    assert abs(da-fd)<1e-9; checks+=1
    assert abs(da-db-missing)<1e-12; checks+=1
    assert abs(db-fd)>.9; checks+=1
    rows.append(dict(x=x.item(),value=a.item(),true_gradient=da,detached_gradient=db,finite_difference=fd,missing_term=missing))
# Exact brightness model on a scalar translation, wrong autodiff Jacobian.
x=torch.tensor(.25,requires_grad=True)
y=x.detach()*(1+0*x)
assert y.item()==x.item(); checks+=1
assert torch.autograd.grad(y,x)[0].item()==0; checks+=1
# Reconstruction error small, derivative need not be small, analytic witness at 0.
for k in (1,10,100,1000):
    q=torch.tensor(0.,requires_grad=True)
    f=q+torch.sin(2*torch.pi*k*q)/k
    assert abs(torch.autograd.grad(f,q)[0].item()-(1+2*torch.pi))<1e-12; checks+=1
report=dict(scope='independent analytic and CPU gradient probe; no upstream model or DIC data',torch_version=torch.__version__,checks=checks,points=len(rows),max_connected_finite_difference_error=max(abs(r['true_gradient']-r['finite_difference']) for r in rows),max_missing_term_error=max(abs(r['true_gradient']-r['detached_gradient']-r['missing_term']) for r in rows),example=rows[50],rows=rows)
p=Path(__file__).with_suffix('.json'); p.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
