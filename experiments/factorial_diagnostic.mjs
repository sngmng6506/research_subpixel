// Deterministic 1D image-domain factorial diagnostic; no camera benchmark or neural network.
function run(){
 const seed=260113;let state=seed;const rand=()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296};const uniform=(a,b)=>a+(b-a)*rand();const gauss=()=>Math.sqrt(-2*Math.log(Math.max(rand(),1e-12)))*Math.cos(2*Math.PI*rand());
 const centers=[-3,-2,-1,0,1,2,3], exposure=[.4,.9], anchors=[-.5,.5], query=Array.from({length:9},(_,i)=>-.45+i*.9/8), noise=.001, bounds=[[.3,1.15],[-1.3,1.3],[-.14,.14],[-.18,.18],[-.14,.14]];
 const clamp=(x,a,b)=>Math.min(b,Math.max(a,x)), sum=a=>a.reduce((x,y)=>x+y,0), dot=(a,b)=>sum(a.map((v,i)=>v*b[i]));
 function cdf(z){if(z===0)return .5;const a=Math.abs(z),t=1/(1+.2316419*a);const q=Math.exp(-a*a/2)/Math.sqrt(2*Math.PI)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return z>0?1-q:q;}
 function integral(t,s){return t*cdf(t/s)+s*Math.exp(-.5*(t/s)**2)/Math.sqrt(2*Math.PI)}
 function pix(i,x,s,d){const g=m=>integral(i+.5-x-m,s)-integral(i-.5-x-m,s);return .7*g(-.3*d)+.3*g(.7*d)}
 function frame(x,theta){const [s,d,g,q,b]=theta;return exposure.flatMap(e=>centers.map(i=>{const t=e*(1+g*i/3)*pix(i,x,s,d);return t+q*t*t+b*t*t*t}))}
 function observed(x,theta,sd){return frame(x,theta).map(y=>y+(sd?sd*gauss():0))}
 const area=v=>3.5-sum(v);
 const single=y=>area(y.slice(7).map(v=>v/exposure[1]));
 const linear=y=>centers.map((_,i)=>(exposure[1]*y[i]/exposure[0]-exposure[0]*y[i+7]/exposure[1])/(exposure[1]-exposure[0]));
 const two=y=>area(linear(y));
 function episode(kind,sd){let [D,G,C]=kind.split("").map(Number);const t=[uniform(.35,1),D*uniform(-1,1),G*uniform(-.1,.1),uniform(-.12,.12),C*uniform(-.1,.1)];return {t,support:anchors.map(x=>observed(x,t,sd)),queries:query.map(x=>({x,y:observed(x,t,sd)}))}}
 function solve(A,b){const n=b.length,Aa=A.map((r,i)=>[...r,b[i]]);for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(Aa[j][i])>Math.abs(Aa[k][i]))k=j;[Aa[i],Aa[k]]=[Aa[k],Aa[i]];if(Math.abs(Aa[i][i])<1e-15)throw Error("singular");const v=Aa[i][i];for(let j=i;j<=n;j++)Aa[i][j]/=v;for(let k=0;k<n;k++)if(k!==i){const v=Aa[k][i];for(let j=i;j<=n;j++)Aa[k][j]-=v*Aa[i][j]}}return Aa.map(r=>r[n])}
 function normal(J,r,reg){const p=J[0].length,A=Array.from({length:p},()=>Array(p).fill(0)),b=Array(p).fill(0);for(let k=0;k<J.length;k++)for(let i=0;i<p;i++){b[i]+=J[k][i]*r[k];for(let j=0;j<p;j++)A[i][j]+=J[k][i]*J[k][j]}for(let i=0;i<p;i++)A[i][i]+=reg;return solve(A,b)}
 function residualFit(ep){const target=ep.support.flat(), f=t=>anchors.flatMap(x=>frame(x,t));let t=[.65,0,0,0,0],damp=1e-3;for(let it=0;it<24;it++){const y=f(t),r=target.map((v,i)=>v-y[i]),cols=t.map((v,j)=>{const d=1e-4,tt=t.slice();tt[j]+=d;const yy=f(tt);return yy.map((w,i)=>(w-y[i])/d)}),J=y.map((_,i)=>cols.map(c=>c[i])),step=normal(J,r,damp),tt=t.map((v,j)=>clamp(v+step[j],...bounds[j])),yy=f(tt),rr=target.map((v,i)=>v-yy[i]);
 if(dot(rr,rr)<dot(r,r)){t=tt;damp=Math.max(1e-7,damp/2)}else damp*=4;}return t}
 function predict(y,t){const loss=x=>sum(frame(x,t).map((v,i)=>(v-y[i])**2));let a=-.6,b=.6;for(let k=0;k<36;k++){let l=(2*a+b)/3,r=(a+2*b)/3;if(loss(l)<loss(r))b=r;else a=l}return (a+b)/2}
 function scalar(y,ep){const u0=two(ep.support[0]),u1=two(ep.support[1]);return Math.abs(u1-u0)>1e-8?anchors[0]+(two(y)-u0)/(u1-u0):two(y)}
 // Fixed, low-dimensional input representation: all two-exposure target pixels and both support images, no true nuisance parameters.
 function feature(y,ep,context){return [two(y),...y,...(context?ep.support.flat():[])]}
 function fit(train,context){const X=[],Y=[];for(const ep of train)for(const {x,y} of ep.queries){X.push(feature(y,ep,context));Y.push(x-two(y))}const p=X[0].length,mu=Array.from({length:p},(_,i)=>sum(X.map(a=>a[i]))/X.length),sd=mu.map((v,i)=>Math.max(.001,Math.sqrt(sum(X.map(a=>(a[i]-v)**2))/X.length))),tr=v=>[1,...v.map((w,i)=>(w-mu[i])/sd[i])],a=normal(X.map(tr),Y,.1);return (y,ep)=>two(y)+dot(tr(feature(y,ep,context)),a)}
 const kinds=["000","100","010","001"],train=kinds.flatMap(k=>Array.from({length:40},()=>episode(k,noise))),models=[fit(train,false),fit(train,true)],names=["single_area","two_exposure_area","anchor_affine","ridge_target","ridge_context","parametric_fit","known_physics_oracle"];
 let result={};for(const kind of ["000","100","010","001","110","101","011","111"]){const acc=names.map(()=>[]),eps=Array.from({length:16},()=>episode(kind,noise));for(const ep of eps){const t=residualFit(ep);for(const {x,y} of ep.queries){const p=[single(y),two(y),scalar(y,ep),models[0](y,ep),models[1](y,ep),predict(y,t),predict(y,ep.t)];p.forEach((v,i)=>acc[i].push(v-x))}}result[kind]=Object.fromEntries(names.map((n,i)=>[n,{rmse:Math.sqrt(sum(acc[i].map(v=>v*v))/acc[i].length),bias:sum(acc[i])/acc[i].length,max_abs:Math.max(...acc[i].map(Math.abs))}]))}
 // Explicit stationary test: when gain map stays fixed in sensor coordinates, integer shift moves ROI by 1, so gain changes.
 // Generate shifted pixel coordinates with fixed gain origin, compare matched ROI samples.
 function shiftedROI(x,t,k){const [s,d,g,q,b]=t;return exposure.flatMap(e=>centers.map(i=>{const j=i+k,z=e*(1+g*j/3)*pix(j,x+k,s,d);return z+q*z*z+b*z*z*z}))}
 const stationarity={gain0:Math.max(...shiftedROI(.17,[.6,.4,0,.08,.05],1).map((v,i)=>Math.abs(v-frame(.17,[.6,.4,0,.08,.05])[i]))),gain01:Math.max(...shiftedROI(.17,[.6,.4,.1,.08,.05],1).map((v,i)=>Math.abs(v-frame(.17,[.6,.4,.1,.08,.05])[i])))};
 return {seed,noise,train_episodes:train.length,test_episodes_per_group:16,query_per_episode:query.length,stationarity,results:result};
}
console.log(JSON.stringify(run(),null,2));
