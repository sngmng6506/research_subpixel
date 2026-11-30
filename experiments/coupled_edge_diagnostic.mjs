// Narrow-bar synthetic diagnostic; no neural model or real camera data.
function run(){
 const seeds=[260124,260125,260126],N=11,noise=.001,cols=Array.from({length:N},(_,i)=>i-5),methods=["joint_gaussian","linear","quadratic","rbf","known_contrast"],sum=x=>x.reduce((a,b)=>a+b,0),dot=(a,b)=>sum(a.map((x,i)=>x*b[i])),clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
 function cdf(z){if(z===0)return .5;const a=Math.abs(z),t=1/(1+.2316419*a);const q=Math.exp(-a*a/2)/Math.sqrt(2*Math.PI)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return z>0?1-q:q}
 function primitive(t,s){return t*cdf(t/s)+s*Math.exp(-.5*(t/s)**2)/Math.sqrt(2*Math.PI)}
 function shape(x,w,s){return cols.map(i=>{const G=t=>primitive(t-x+w/2,s)-primitive(t-x-w/2,s);return G(i+.5)-G(i-.5)})}
 function pairedFrame(x,w,v,s,M){const y=cols.map(()=>0),Q=12;for(let a=0;a<Q;a++)for(let b=0;b<Q;b++){const t=x+w*((a+.5)/Q-.5)+v*((b+.5)/Q-.5);for(let i=0;i<N;i++)y[i]+=M*(cdf((cols[i]+.5-t)/s)-cdf((cols[i]-.5-t)/s))/(Q*Q)}return y}
 function center(y){return clamp(dot(y,cols)/Math.max(.001,sum(y)),-.6,.6)}
 function solve(A,b){const n=b.length,M=A.map((r,i)=>[...r,b[i]]);for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[k][i]))k=j;[M[i],M[k]]=[M[k],M[i]];const v=M[i][i];if(Math.abs(v)<1e-15)throw Error("singular");for(let j=i;j<=n;j++)M[i][j]/=v;for(let k=0;k<n;k++)if(k!==i){const v=M[k][i];for(let j=i;j<=n;j++)M[k][j]-=v*M[i][j]}}return M.map(r=>r[n])}
 function joint(y){
  function cost(t){const f=shape(...t),A=clamp(dot(f,y)/Math.max(1e-15,dot(f,f)),.15,1);return sum(f.map((v,i)=>(A*v-y[i])**2))}
  let best=null;const x0=center(y);
  for(const w of [.5,.8,1.1,1.4,1.8])for(const s of [.35,.5,.7,.9,1.1]){const t=[x0,w,s],c=cost(t);if(!best||c<best.c)best={t,c}}
  let steps=[.04,.16,.12];for(let k=0;k<28;k++){let changed=false;for(let j=0;j<3;j++)for(const dir of [-1,1]){const t=best.t.slice(),bounds=[[-.6,.6],[.35,2.1],[.25,1.4]];t[j]=clamp(t[j]+dir*steps[j],...bounds[j]);const c=cost(t);if(c<best.c){best={t,c};changed=true}}if(!changed)steps=steps.map(v=>v*.6)}
  return {x:best.t[0],w:best.t[1]};
 }
 function trainModel(data,kind){
  const mu=cols.map((_,i)=>sum(data.map(d=>d.y[i]))/data.length),sd=mu.map((v,i)=>Math.max(.005,Math.sqrt(sum(data.map(d=>(d.y[i]-v)**2))/data.length)));
  const standard=y=>y.map((v,i)=>(v-mu[i])/sd[i]);
  function feat(y){const z=standard(y),a=[1,...z];if(kind==="quadratic")for(let i=0;i<N;i++)for(let j=i;j<N;j++)a.push(z[i]*z[j]);return a}
  if(kind==="rbf"){const X=data.map(d=>standard(d.y)),K=(a,b)=>Math.exp(-sum(a.map((v,i)=>(v-b[i])**2))/(2*N)),m=sum(data.map(d=>d.w))/data.length,A=X.map((a,i)=>X.map((b,j)=>K(a,b)+(i===j?.01:0))),coef=solve(A,data.map(d=>d.w-m));return y=>clamp(m+dot(X.map(a=>K(a,standard(y))),coef),.35,2.1)}
  const X=data.map(d=>feat(d.y)),p=X[0].length,A=Array.from({length:p},()=>Array(p).fill(0)),b=Array(p).fill(0);for(let k=0;k<X.length;k++)for(let i=0;i<p;i++){b[i]+=X[k][i]*data[k].w;for(let j=0;j<p;j++)A[i][j]+=X[k][i]*X[k][j]}for(let i=1;i<p;i++)A[i][i]+=.1;const coef=solve(A,b);return y=>clamp(dot(feat(y),coef),.35,2.1);
 }
 let records=[],pairs=[],maxSwap=0;
 for(const seed of seeds){let state=seed;const rand=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296},un=(a,b)=>a+(b-a)*rand(),normal=()=>Math.sqrt(-2*Math.log(Math.max(rand(),1e-12)))*Math.cos(2*Math.PI*rand()),observe=y=>y.map(v=>v+noise*normal());
 function gaussian(){const x=un(-.4,.4),w=un(.5,1.8),A=un(.2,.9),s=un(.35,.95);return {x,w,A,y:observe(shape(x,w,s).map(v=>A*v))}}
 const train=Array.from({length:180},gaussian),fitters=["linear","quadratic","rbf"].map(k=>trainModel(train,k));
 function predict(y){return [joint(y),...fitters.map(f=>({x:center(y),w:f(y)}))]}
 function record(d,pred,group,pair=null){const p=[...pred,{x:center(d.y),w:clamp(sum(d.y)/d.A,.35,2.1)}];const errors=Object.fromEntries(methods.map((m,i)=>{const dx=p[i].x-d.x,dw=p[i].w-d.w;return [m,{center:dx,width:dw,edge_mse:dx*dx+dw*dw/4}]}));records.push({seed,group,pair,errors})}
 for(let k=0;k<60;k++){const d=gaussian();record(d,predict(d.y),"gaussian")}
 for(let k=0;k<40;k++){const x=un(-.4,.4),w=un(.6,1),v=un(1.1,1.6),s=un(.4,.65),M=.6*w,first=pairedFrame(x,w,v,s,M),second=pairedFrame(x,v,w,s,M);maxSwap=Math.max(maxSwap,...first.map((z,i)=>Math.abs(z-second[i])));const y=observe(first),pred=predict(y);record({x,w,A:M/w,y},pred,"ambiguous",k);record({x,w:v,A:M/v,y},pred,"ambiguous",k);pairs.push({seed,k,w,v,lower_width_mse:(v-w)**2/4,lower_endpoint_mse:(v-w)**2/16})}
 }
 const report={};for(const group of ["gaussian","ambiguous"]){const rs=records.filter(r=>r.group===group);report[group]={count:rs.length,metrics:Object.fromEntries(methods.map(m=>[m,{center_rmse:Math.sqrt(sum(rs.map(r=>r.errors[m].center**2))/rs.length),width_rmse:Math.sqrt(sum(rs.map(r=>r.errors[m].width**2))/rs.length),endpoint_rmse:Math.sqrt(sum(rs.map(r=>r.errors[m].edge_mse))/rs.length)}]))}}
 const bound={width_rmse:Math.sqrt(sum(pairs.map(p=>p.lower_width_mse))/pairs.length),endpoint_rmse:Math.sqrt(sum(pairs.map(p=>p.lower_endpoint_mse))/pairs.length)};
 if(maxSwap>1e-12||methods.slice(0,-1).some(m=>report.ambiguous.metrics[m].endpoint_rmse<bound.endpoint_rmse-1e-12))throw Error("ambiguity check");
 return {seeds,noise,pixels:N,maxSwap,bound,report,pairs,records};
}
console.log(JSON.stringify(run(),null,2));
