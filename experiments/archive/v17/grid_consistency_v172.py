"""Check scalar consistency-radius formula against independent LP; no image performance experiment."""
import json, numpy as np
from scipy.optimize import linprog
from scipy.sparse.csgraph import shortest_path
from pathlib import Path
rng=np.random.default_rng(172)
checks=0; max_error=0.0
for _ in range(200):
    n=int(rng.integers(2,10)); edges=[]
    D=np.full((n,n),np.inf); np.fill_diagonal(D,0)
    for i in range(n):
        for j in range(i+1,n):
            if rng.random()<.35:
                w=float(rng.choice([0.,.02,.1,.3,.8])); edges.append((i,j,w)); D[i,j]=D[j,i]=w
    # Floyd-Warshall preserves zero-weight edges, unlike sparse zero convention.
    for k in range(n): D=np.minimum(D,D[:,k,None]+D[None,k,:])
    scored=np.flatnonzero(rng.random(n)<.65)
    if not len(scored): scored=np.array([0])
    l=rng.uniform(-1,1,len(scored)); h=l+rng.uniform(0,1,len(scored))
    r=max(0.,float(np.max(h[:,None]-l[None,:]-D[np.ix_(scored,scored)])/2))
    A=[]; b=[]
    for i,j,w in edges:
        row=np.zeros(n+1);row[i]=1;row[j]=-1; A.extend([row,-row]);b.extend([w,w])
    for i,lo,hi in zip(scored,l,h):
        row=np.zeros(n+1);row[i]=1;row[-1]=-1;A.append(row);b.append(lo)
        row=np.zeros(n+1);row[i]=-1;row[-1]=-1;A.append(row);b.append(-hi)
    c=np.zeros(n+1);c[-1]=1
    sol=linprog(c,A_ub=A,b_ub=b,bounds=[(None,None)]*n+[(0,None)],method='highs')
    assert sol.success and abs(sol.fun-r)<1e-8
    max_error=max(max_error,abs(sol.fun-r)); checks+=1
    # Construct lower-envelope solution on each connected component with scored nodes.
    g=np.max(h[:,None]-r-D[scored,:],axis=0);g[~np.isfinite(g)]=0
    assert all(abs(g[i]-g[j])<=w+1e-8 for i,j,w in edges)
    assert np.all(g[scored]>=h-r-1e-8) and np.all(g[scored]<=l+r+1e-8);checks+=1
# exact area-integrating pixel example with rational arithmetic
from fractions import Fraction as F
positions=[F(1,4),F(3,4)]; half=F(1,20)
def measure(x,bounds):
    return [max(F(0),min(b,x+half)-max(a,x-half))/(b-a) for a,b in zip(bounds,bounds[1:])]
coarse=[measure(x,[F(0),F(1)]) for x in positions]
fine=[measure(x,[F(0),F(1,2),F(1)]) for x in positions]
assert coarse[0]==coarse[1] and fine[0]!=fine[1];checks+=1
report={'seed':172,'graph_cases':200,'checks':checks,'max_lp_difference':max_error,'coarse':[[str(v) for v in row] for row in coarse],'fine':[[str(v) for v in row] for row in fine],'fine_only_radius':[{ 'edge_tolerance':d,'radius':max(0,.25-d)} for d in [0,.05,.1,.2,.25,.3]],'scope':'finite scalar graph LP and ideal rectangle pixel integration; not performance or physical validation'}
p=Path(__file__).with_suffix('.json'); p.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report))
