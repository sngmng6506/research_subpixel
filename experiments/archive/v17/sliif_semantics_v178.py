"""Independent CPU probe of PyTorch list registration and detached-output semantics.
Not LIIF-S, not a trained image model, no upstream code imported.
"""
import json, pathlib, torch
from torch import nn

torch.manual_seed(178)
torch.set_num_threads(1)
class Probe(nn.Module):
    def __init__(self, registered, detached):
        super().__init__()
        self.detached = detached
        self.coord = nn.Linear(2, 4)
        self.gate = nn.Linear(4, 3)
        experts = [nn.Linear(4, 1) for _ in range(3)]
        self.experts = nn.ModuleList(experts) if registered else experts
    def forward(self, x):
        z = self.coord(x)
        predictions = [e(z) for e in self.experts]
        if self.detached:
            predictions = torch.tensor([p.detach().numpy().tolist() for p in predictions], dtype=z.dtype)
        else:
            predictions = torch.stack(predictions)
        return (self.gate(torch.cat([x,x], dim=-1)).T.unsqueeze(-1) * predictions).sum(0)

rows=[]
for registered in (False, True):
    for detached in (False, True):
        m=Probe(registered,detached)
        optimizer=torch.optim.SGD(m.parameters(),lr=.01)
        x=torch.tensor([[.4,.7],[-.2,.8]])
        params=list(m.experts[0].parameters())
        before=[p.detach().clone() for p in params]
        y=m(x)
        y.square().sum().backward()
        expert_grad=all(p.grad is not None for p in params)
        coord_grad=all(p.grad is not None for p in m.coord.parameters())
        gate_grad=all(p.grad is not None for p in m.gate.parameters())
        in_state=any(k.startswith('experts.') for k in m.state_dict())
        in_optimizer=all(any(p is q for g in optimizer.param_groups for q in g['params']) for p in params)
        optimizer.step()
        expert_changed=any(not torch.equal(p,b) for p,b in zip(params,before))
        checks=[in_state==registered,in_optimizer==registered,expert_grad== (not detached),coord_grad==(not detached),gate_grad,expert_changed==(registered and not detached)]
        assert all(checks)
        rows.append(dict(registered=registered,detached=detached,expert_in_checkpoint=in_state,expert_in_optimizer=in_optimizer,expert_gradient=expert_grad,coordinate_gradient=coord_grad,gate_gradient=gate_grad,expert_updated=expert_changed,checks=len(checks)))
report=dict(torch_version=torch.__version__,cuda_available=torch.cuda.is_available(),seed=178,checks=sum(r['checks'] for r in rows),cases=rows,scope='Independent CPU semantics probe, not upstream execution or localization performance')
pathlib.Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
