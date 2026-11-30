// Deterministic algebra sanity checks, not a camera benchmark.
function verify(){
  const near=(x,y,tol=1e-12)=>{if(Math.abs(x-y)>tol)throw Error(`${x} != ${y}`)};
  const risk=(s,l,d,sigma)=> (s*s*sigma*sigma+l*l*d*d)/(s*s+l)**2;
  const s=2,l=.5,d=.3,sigma=.1;
  const err=[-sigma,sigma].map(n=>(s*n-l*d)/(s*s+l));
  near((err[0]**2+err[1]**2)/2,risk(s,l,d,sigma));
  near(risk(0,l,d,sigma),d*d);
  const tau=.2, opt=sigma*sigma/(tau*tau);
  if(!(risk(s,opt,tau,sigma)<=risk(s,opt/2,tau,sigma)&&risk(s,opt,tau,sigma)<=risk(s,opt*2,tau,sigma)))throw Error("shrinkage");
  const gain=risk(.1,l,.3,sigma)-risk(.1,l,.05,sigma);
  if(!(gain>0&&risk(.1,l,.6,sigma)>risk(.1,l,.3,sigma)))throw Error("prior mismatch");
  const B=.01,r=.006,R=Math.sqrt(B*B-r*r),q=2;
  near(R,.008);near(Math.hypot(r,R),B);
  const lo=-q*R,hi=q*R,p=.006;
  near(Math.max(Math.abs(p-lo),Math.abs(p-hi)),(hi-lo)/2+Math.abs(p-(hi+lo)/2));
  const clamped=Math.min(hi,Math.max(lo,.03));
  for(const truth of [lo,0,hi])if(Math.abs(clamped-truth)>Math.abs(.03-truth)+1e-12)throw Error("projection");
  return {groups:5,weak_mode_risk_gain:gain,relative_query_radius:q*R,off_center_worst_case:Math.max(Math.abs(p-lo),Math.abs(p-hi))};
}
console.log(JSON.stringify(verify(), null, 2));
