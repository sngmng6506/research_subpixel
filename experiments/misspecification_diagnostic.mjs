// Predeclared T5g diagnostic; deterministic synthetic data; no external dependencies.
function run(){
 const seeds=[260113,260114,260115], families=["in_family","laplace","rational","both"], names=["anchor_affine","target_ridge","context_ridge","nominal_fit","flexible_fit","empirical_bayes","residual_ridge","true_physics"];
 const N=7, centers=[-3,-2,-1,0,1,2,3], exposures=[.4,.9], anchors=[-.5,.5], phases=Array.from({length:9},(_,i)=>-.45+i*.9/8), noise=.001;
 const sum=a=>a.reduce((s,v)=>s+v,0), dot=(a,b)=>sum(a.map((v,i)=>v*b[i])), clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
 const nominalBounds=[[.25,1.35],[-1.5,1.5],[-.15,.15],[-.45,.45],[-.25,.25]], flexBounds=[...nominalBounds,[-.7,.7],[.12,.48],[-.2,.2]];
 function cdf(z){if(z===0)return .5;const a=Math.abs(z),t=1/(1+.2316419*a);const q=Math.exp(-a*a/2)/Math.sqrt(2*Math.PI)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return z>0?1-q:q;}
 function primitive(t,s,lap){if(lap){const b=s/Math.SQRT2;return t>=0?t+.5*b*Math.exp(-t/b):.5*b*Math.exp(t/b)}return t*cdf(t/s)+s*Math.exp(-.5*(t/s)**2)/Math.sqrt(2*Math.PI)}
 function frame(x,t,family="in_family"){
  const [s,d,g,q,b,ratio=0,w=.3,c=0]=t,lap=family==="laplace"||family==="both",rat=family==="rational"||family==="both";
  const pixels=centers.map(i=>{const v=(m,sd)=>primitive(i+.5-x-m,sd,lap)-primitive(i-.5-x-m,sd,lap);return (1+g*i/3)*((1-w)*v(-w*d,s)+w*v((1-w)*d,s*Math.exp(ratio)))});
  return exposures.flatMap(e=>pixels.map(v=>{const z=e*v;return rat?z/(1+q*z):z+q*z*z+b*z**3+c*z**4}));
 }
 function solve(A,b){const n=b.length,M=A.map((r,i)=>[...r,b[i]]);for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[k][i]))k=j;[M[i],M[k]]=[M[k],M[i]];const v=M[i][i];if(Math.abs(v)<1e-18)throw Error("singular");for(let j=i;j<=n;j++)M[i][j]/=v;for(let k=0;k<n;k++)if(k!==i){const v=M[k][i];for(let j=i;j<=n;j++)M[k][j]-=v*M[i][j]}}return M.map(r=>r[n])}
 function normal(J,r,reg,priorRhs=null){const n=J[0].length,A=Array.from({length:n},()=>Array(n).fill(0)),b=Array(n).fill(0);for(let k=0;k<J.length;k++)for(let i=0;i<n;i++){b[i]+=J[k][i]*r[k];for(let j=0;j<n;j++)A[i][j]+=J[k][i]*J[k][j]}for(let i=0;i<n;i++){A[i][i]+=typeof reg==="number"?reg:reg[i];if(priorRhs)b[i]+=priorRhs[i]}return solve(A,b)}
 function calibrate(ep,flex=false,prior=null){
  const y=ep.support.flat(),bounds=flex?flexBounds:nominalBounds,F=t=>anchors.flatMap(x=>frame(x,t)), weights=prior?prior.sd.map(s=>noise**2/s**2):bounds.map(()=>0);
  const obj=(r,t)=>dot(r,r)+sum(weights.map((w,i)=>w*(t[i]-(prior?.mu[i]??0))**2));
  let best=null;
  for(const d of [-.5,0,.5]){
   let t=[.65,d,0,0,0,...(flex?[0,.3,0]:[])],damp=1e-3;
   for(let k=0;k<22;k++){
    const z=F(t),r=y.map((v,i)=>v-z[i]),cols=t.map((_,j)=>{const tt=t.slice();tt[j]+=1e-4;return F(tt).map((v,i)=>(v-z[i])/1e-4)}),J=z.map((_,i)=>cols.map(c=>c[i]));
    const step=normal(J,r,weights.map(w=>w+damp),weights.map((w,i)=>w*((prior?.mu[i]??0)-t[i]))),tt=t.map((v,i)=>clamp(v+step[i],...bounds[i])),zz=F(tt),rr=y.map((v,i)=>v-zz[i]);
    if(obj(rr,tt)<obj(r,t)){t=tt;damp=Math.max(1e-8,damp/2)}else damp*=4;
   }
   const z=F(t),value=obj(y.map((v,i)=>v-z[i]),t);
   if(!best||value<best.value)best={t,value};
  }return best.t;
 }
 function predict(y,t,family="in_family"){const loss=x=>sum(frame(x,t,family).map((v,i)=>(v-y[i])**2));let a=-.6,b=.6;for(let i=0;i<36;i++){const l=(2*a+b)/3,r=(a+2*b)/3;if(loss(l)<loss(r))b=r;else a=l}return (a+b)/2}
 function two(y){return 3.5-sum(centers.map((_,i)=>(.9*y[i]/.4-.4*y[i+N]/.9)/.5))}
 function affine(y,ep){const a=two(ep.support[0]),b=two(ep.support[1]);return Math.abs(b-a)>1e-8?-.5+(two(y)-a)/(b-a):two(y)}
 function feature(y,ep,kind,base){return [base,...y,...(kind==="target"?[]:ep.support.flat()),...(kind==="residual"?ep.nominal:[])]}
 function trainRidge(episodes,kind){
  const X=[],Y=[];for(const ep of episodes)for(const {x,y} of ep.queries){const base=kind==="residual"?predict(y,ep.nominal):two(y);X.push(feature(y,ep,kind,base));Y.push(x-base)}
  const mu=X[0].map((_,i)=>sum(X.map(a=>a[i]))/X.length),sd=mu.map((v,i)=>Math.max(.001,Math.sqrt(sum(X.map(a=>(a[i]-v)**2))/X.length))),transform=a=>[1,...a.map((v,i)=>(v-mu[i])/sd[i])],coef=normal(X.map(transform),Y,.1);
  return (y,ep,base)=>base+dot(transform(feature(y,ep,kind,base)),coef)
 }
 let all=[],seedResults=[];
 for(const seed of seeds){
  let state=seed;const rand=()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296},uniform=(a,b)=>a+(b-a)*rand(),gauss=()=>Math.sqrt(-2*Math.log(Math.max(rand(),1e-12)))*Math.cos(2*Math.PI*rand());
  function ep(family){const t=[uniform(.35,1),uniform(-1,1),uniform(-.1,.1),uniform(-.12,.12),uniform(-.1,.1)],obs=x=>frame(x,t,family).map(v=>v+noise*gauss());return {t,support:anchors.map(obs),queries:phases.map(x=>({x,y:obs(x)}))}}
  const train=Array.from({length:60},()=>ep("in_family"));for(const e of train)e.nominal=calibrate(e);
  const mu=train[0].nominal.map((_,i)=>sum(train.map(e=>e.nominal[i]))/train.length),sd=mu.map((m,i)=>Math.max([.05,.1,.02,.03,.03][i],Math.sqrt(sum(train.map(e=>(e.nominal[i]-m)**2))/train.length))),prior={mu,sd};
  const target=trainRidge(train,"target"),context=trainRidge(train,"context"),residual=trainRidge(train,"residual");
  for(const family of families)for(let k=0;k<20;k++){const e=ep(family);e.nominal=calibrate(e);const flex=calibrate(e,true),eb=calibrate(e,false,prior);const errors=names.map(()=>[]);for(const {x,y} of e.queries){const u=predict(y,e.nominal),z=two(y);const pred=[affine(y,e),target(y,e,z),context(y,e,z),u,predict(y,flex),predict(y,eb),residual(y,e,u),predict(y,e.t,family)];pred.forEach((v,i)=>errors[i].push(v-x))}
    all.push({seed,family,mse:errors.map(a=>dot(a,a)/a.length),bias:errors.map(a=>sum(a)/a.length)});
  }
  const held=all.filter(e=>e.seed===seed&&e.family!=="in_family");seedResults.push({seed,rmse:Object.fromEntries(names.map((n,i)=>[n,Math.sqrt(sum(held.map(e=>e.mse[i]))/held.length)]))});
 }
 const aggregate=rows=>Object.fromEntries(names.map((n,i)=>[n,{rmse:Math.sqrt(sum(rows.map(e=>e.mse[i]))/rows.length),bias:sum(rows.map(e=>e.bias[i]))/rows.length}]));
 const held=all.filter(e=>e.family!=="in_family"), results=Object.fromEntries(families.map(f=>[f,aggregate(all.filter(e=>e.family===f))]));
 let bs=98765;const rnd=()=>{bs=(Math.imul(1664525,bs)+1013904223)>>>0;return bs/4294967296};
 // Resample episodes within each fixed seed/family stratum, conditional on the trained models.
 const strata=seeds.flatMap(s=>families.slice(1).map(f=>held.filter(e=>e.seed===s&&e.family===f)));
 const comparisons={};for(const [a,b] of [["context_ridge","nominal_fit"],["residual_ridge","nominal_fit"],["residual_ridge","flexible_fit"],["residual_ridge","empirical_bayes"]]){
  const i=names.indexOf(a),j=names.indexOf(b),delta=e=>e.mse[i]-e.mse[j],d=[];for(let k=0;k<1500;k++){let s=0;for(const stratum of strata)for(let z=0;z<stratum.length;z++)s+=delta(stratum[Math.floor(rnd()*stratum.length)]);d.push(s/held.length)}d.sort((x,y)=>x-y);comparisons[a+" minus "+b]={mean_mse_difference:sum(held.map(delta))/held.length,conditional_bootstrap_95:[d[37],d[1462]]};
 }
 return {seeds,noise,train_per_seed:60,test_per_family_per_seed:20,query_per_episode:9,results,held_out:aggregate(held),seed_results:seedResults,comparisons,episodes:all.map(e=>({seed:e.seed,family:e.family,mse:Object.fromEntries(names.map((n,i)=>[n,e.mse[i]])),bias:Object.fromEntries(names.map((n,i)=>[n,e.bias[i]]))}))};
}
console.log(JSON.stringify(run(),null,2));
