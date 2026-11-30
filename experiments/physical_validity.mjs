// Synthetic model-conditional disparity sets; floating-point polygon clipping, not formal interval arithmetic.
function run(){
 const gmin=.8,gmax=1.2,noise=.001,tau=.25,n=9,D=12,step=.02,tol=1e-12;
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),mean=a=>a.reduce((s,v)=>s+v,0)/a.length,center=a=>{const m=mean(a);return a.map(v=>v-m)};
 function clip(poly,A,B,C){
  const out=[];for(let i=0;i<poly.length;i++){const p=poly[i],q=poly[(i+1)%poly.length],f=A*p[0]+B*p[1]-C-tol,h=A*q[0]+B*q[1]-C-tol;
   if(f<=0)out.push(p);if((f<=0)!==(h<=0)){const u=f/(f-h);out.push([p[0]+u*(q[0]-p[0]),p[1]+u*(q[1]-p[1])])}}
  return out;
 }
 function constraints(a,b,v,eps){const z=[];for(let i=0;i<n;i++)for(let j=0;j<n;j++)if(i!==j)z.push([-(v[i]-v[j]),a[i]-a[j]-2*eps,b[i]-b[j]]);return z}
 function merge(xs){const out=[];for(const x of xs){const y=out.at(-1);if(y&&x[0]<=y[1]+1e-10)y[1]=Math.max(y[1],x[1]);else out.push(x.slice())}return out}
 function has(S,d){return S.some(([l,h])=>d>=l-1e-10&&d<=h+1e-10)}
 function solve(a,target,eps){
  const exact=[],grid=[],scores=[],seen=[];let mismatches=0;const ac=center(a);
  for(let k=0;k<D;k++){
   const b=target.slice(k,k+n),v=b.map((x,i)=>target[k+i+1]-x),cs=constraints(a,b,v,eps);
   let P=[[0,1/gmax],[1,1/gmax],[1,1/gmin],[0,1/gmin]];
   for(const [A,B,C] of cs){P=clip(P,A,B,C);if(!P.length)break}
   const I=P.length?[k+Math.min(...P.map(p=>p[0])),k+Math.max(...P.map(p=>p[0]))]:null;if(I)exact.push(I);
   for(let j=0;j<=50;j++){
    if(k>0&&j===0)continue;const t=j/50,d=k+t;
    // Independent fixed-disparity feasibility: intersect scalar inverse-gain bounds.
    let lo=1/gmax,hi=1/gmin,ok=true;
    for(const [A,B,C] of cs){const rhs=C+tol-A*t;if(Math.abs(B)<1e-14){if(rhs<0)ok=false}else if(B>0)hi=Math.min(hi,rhs/B);else lo=Math.max(lo,rhs/B)}
    ok=ok&&lo<=hi+1e-12;if(ok)grid.push(d);
    seen.push([d,ok]);
    const bc=center(b.map((x,i)=>x+t*v[i])),den=Math.sqrt(dot(ac,ac)*dot(bc,bc));scores.push([d,den>1e-14?dot(ac,bc)/den:-Infinity]);
   }
  }
  const S=merge(exact);for(const [d,ok] of seen)if(has(S,d)!==ok)mismatches++;
  const best=Math.max(...scores.map(x=>x[1])),G=merge(scores.filter(x=>x[1]>=best-.01).map(([d])=>[Math.max(0,d-step/2),Math.min(D,d+step/2)]));
  return {S,G,mismatches,grid_count:grid.length};
 }
 function stats(rows,key){let covered=0,accepted=0,bad=0,empty=0,multi=0,widths=[],lengths=[];for(const r of rows){const S=r[key];if(has(S,r.truth))covered++;if(!S.length){empty++;continue}if(S.length>1)multi++;const l=S[0][0],h=S.at(-1)[1],w=h-l;widths.push(w);lengths.push(S.reduce((s,[a,b])=>s+b-a,0));if(w<=2*tau+1e-12){accepted++;if(Math.abs((l+h)/2-r.truth)>tau+1e-12)bad++}}return {n:rows.length,covered,accepted,bad,empty,multi,mean_hull_width:widths.length?mean(widths):null,mean_set_length:lengths.length?mean(lengths):null}}
 const rows=[];
 for(const seed of [260202,260203,260204]){
  let s=seed;const rnd=()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296},un=(a,b)=>a+(b-a)*rnd();
  for(const family of ["aperiodic","periodic"])for(let k=0;k<20;k++){
   const fs=family==="periodic"?[Math.PI/2]:[.37,.81,1.13],amps=family==="periodic"?[.19]:[.13,.10,.06],ph=fs.map(()=>un(0,2*Math.PI)),f=x=>.5+fs.reduce((sum,w,i)=>sum+amps[i]*Math.sin(w*x+ph[i]),0),M=fs.reduce((s,w,i)=>s+amps[i]*w*w,0);
   const truth=un(.4,10.1),gain=un(gmin,gmax),offset=un(-.08,.08),target=Array.from({length:n+D},(_,i)=>f(i)+un(-noise,noise)),a=Array.from({length:n},(_,i)=>gain*f(i+truth)+offset+un(-noise,noise)),eps=noise+gmax*(noise+M/8),r=solve(a,target,eps);
   if(!has(r.S,truth)||r.mismatches)throw Error("valid-model or grid check failure");
   rows.push({seed,family,truth,gain,eps,...r});
  }
 }
 // Counterexample: same sampled patch but true physical correspondence differs due to unmodelled shift.
 const target=Array.from({length:n+D},(_,i)=>.5+.2*Math.sin(.61*i)+.13*Math.cos(1.31*i)+.08*Math.sin(.17*i*i));
 const fake=5.2,truth=3.7,k=Math.floor(fake),t=fake-k,a=Array.from({length:n},(_,i)=>(1-t)*target[i+k]+t*target[i+k+1]),L=Math.max(...target.slice(1).map((x,i)=>Math.abs(x-target[i])));
 const invalid=solve(a,target,.001),expanded=solve(a,target,.001+gmax*L*Math.abs(fake-truth));
 if(!has(invalid.S,fake)||has(invalid.S,truth)||!has(expanded.S,truth))throw Error("counterexample");
 const report={config:{n,D,step,noise,tau,gmin,gmax},groups:Object.fromEntries(["aperiodic","periodic"].map(f=>{const r=rows.filter(v=>v.family===f);return [f,{physical:stats(r,"S"),relative_zncc:stats(r,"G"),eps:r[0].eps}]})),grid_mismatches:rows.reduce((s,r)=>s+r.mismatches,0),mismatch:{truth,fake,nominal_eps:.001,expanded_eps:.001+gmax*L*Math.abs(fake-truth),nominal:invalid.S,expanded:expanded.S,nominal_stats:stats([{truth,S:invalid.S}],"S"),expanded_stats:stats([{truth,S:expanded.S}],"S")},rows};
 return report;
}
console.log(JSON.stringify(run(),null,2));
