// Deterministic ordinal acquisition sanity checks; no learned model.
function run(){
 const W=1,eps=.001,shapes=[.25,.5,1],ks=[-.2,0,.2],grid=Array.from({length:2048},(_,i)=>-.5+(i+.5)/2048);
 const logistic=(t,s)=>1/(1+Math.exp(-t/s));
 const F=(t,s,k)=>{const v=logistic(t,s);return v+k*(v*v-v)};
 const m=Math.min(...shapes.map(s=>{const v=logistic(1,s);return .8*v*(1-v)/s}));
 const margin=2*eps/m;
 function test(x,s,k,K,adaptive,noisy,pattern){
  let l=-.5,h=.5;
  const ref=F(0,s,k)+(noisy?pattern*eps:0);
  for(let j=0;j<K;j++){
   const t=adaptive?(l+h)/2:-.5+(j+1)/(K+1);
   // Command delta=-t; compare same central pixel in target and reference.
   const error=noisy?(j%2===0?-pattern:pattern)*eps:0;
   const d=F(t-x,s,k)+error-ref, r=noisy?margin:0;
   if(d>=0)h=Math.min(h,t+r);else l=Math.max(l,t-r);
   if(x<l-1e-12||x>h+1e-12)throw Error("coverage");
  }
  return h-l;
 }
 const rows=[];
 for(let K=0;K<=6;K++){
  let adaptive=0,fixed=0,noisy=0;
  for(const x of grid)for(const s of shapes)for(const k of ks){
   adaptive=Math.max(adaptive,test(x,s,k,K,true,false,1));
   fixed=Math.max(fixed,test(x,s,k,K,false,false,1));
   for(const pattern of [-1,1])noisy=Math.max(noisy,test(x,s,k,K,true,true,pattern));
  }
  const noiseBound=W/2**K+2*margin*(1-1/2**K);
  if(Math.abs(adaptive-W/2**K)>1e-12||Math.abs(fixed-W/(K+1))>1e-12||noisy>noiseBound+1e-12)throw Error("width bound");
  rows.push({K,adaptive,fixed,noisy,noiseBound});
 }
 // Same full-frame numeric transcript can be explained by any interior
 // candidate in the final rank cell, using a different increasing response.
 const x=.213,s=.5,k=.1,shifts=[],samples=[];
 for(let i=-3;i<=3;i++)samples.push({anchor:true,i,d:0,y:F(i,s,k)});
 let l=-.5,h=.5;
 for(let j=0;j<4;j++){
  const t=(l+h)/2,d=-t;shifts.push(d);
  for(let i=-3;i<=3;i++)samples.push({anchor:false,i,d,y:F(i-x-d,s,k)});
  if(x<=t)h=t;else l=t;
 }
 for(const alt of [l+(h-l)*.1,l+(h-l)*.9]){
  const sorted=samples.map(a=>({t:a.i-(a.anchor?0:alt+a.d),y:a.y})).sort((a,b)=>a.t-b.t);
  for(let i=1;i<sorted.length;i++)if(sorted[i].y<=sorted[i-1].y||sorted[i].t<=sorted[i-1].t)throw Error("order transcript");
 }
 return {m,margin,rows,grid:2048,shapes,ks,eps,transcript:{l,h,shifts,alternative_positions:[l+(h-l)*.1,l+(h-l)*.9]},note:"effective logistic ESF, not image-domain/hardware benchmark; deterministic bounded noise patterns, not exhaustive noise"};
}
console.log(JSON.stringify(run(),null,2));
