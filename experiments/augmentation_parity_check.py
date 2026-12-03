import itertools, math, json
import numpy as np
u=np.array([1.,2.,3.,4.])/np.sqrt(7.5); n=len(u); z=np.ones(n); s2=1.; checks=0; err=0.
def ck(a,b):
 global checks,err
 err=max(err,float(np.max(np.abs(np.asarray(a)-np.asarray(b)))))
 np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10); checks+=1
out=[]
for m in range(1,9):
 vals=[(2*j-m)/m for j in range(m+1)]; probs=[math.comb(m,j)/2**m for j in range(m+1)]; risk=0; total=0
 for ix in itertools.product(range(m+1),repeat=n):
  h=np.array([vals[j] for j in ix]); prob=math.prod(probs[j] for j in ix); r=h*u; c=r.sum(); den=n-c*c/n
  H=np.array([[n,c],[c,n]]); L=np.linalg.solve(H,np.stack([z,r])); C=L@L.T
  v=np.sum((r-c/n)**2)/den**2; extra=(1+(c/n)**2)*v
  ck(np.trace(C),1/n+extra)
  ck(L@z,[1,0]); risk+=prob*np.trace(C); total+=prob
 ck(total,1); out.append(dict(m=m,risk=risk,ratio=risk/(1/n)))
# direct stacked design vs normal-equation form, including repeated labels
rng=np.random.default_rng(241203)
for i in range(100):
 m=1+i%7; signs=rng.choice([-1.,1.],size=(n,m)); h=signs.mean(1); r=h*u; c=r.sum(); y=2*z+rng.normal(size=n)
 X=np.column_stack([np.repeat(z,m),(signs*u[:,None]).ravel()]); target=np.repeat(y,m)
 ck(np.linalg.lstsq(X,target,rcond=None)[0],np.linalg.solve([[n,c],[c,n]], [y.sum(),r@y]))
 Xfull=np.column_stack([np.repeat(z,2),(np.tile([1.,-1.],(n,1))*u[:,None]).ravel()]); ck(np.linalg.lstsq(Xfull,np.repeat(y,2),rcond=None)[0],[y.mean(),0])
print(json.dumps(dict(checks=checks,max_error=err,risks=out),indent=2))
