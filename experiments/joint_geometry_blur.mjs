// Small synthetic 2D joint geometry/blur diagnostic. Discrete quadrature, no neural training.
function run(){
 const seeds=[260121,260122,260123],cols=Array.from({length:11},(_,i)=>i-5),rows=Array.from({length:7},(_,i)=>i-3),noise=.002;
 const sum=x=>x.reduce((a,b)=>a+b,0),dot=(a,b)=>sum(a.map((v,i)=>v*b[i])),clamp=(x,l,h)=>Math.min(h,Math.max(l,x));
 function cdf(z){if(z===0)return .5;const a=Math.abs(z),t=1/(1+.2316419*a);const q=Math.exp(-a*a/2)/Math.sqrt(2*Math.PI)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return z>0?1-q:q}
 function primitive(t,s,lap){if(lap){const b=s/Math.SQRT2;return t>=0?t+.5*b*Math.exp(-t/b):.5*b*Math.exp(t/b)}return t*cdf(t/s)+s*Math.exp(-.5*(t/s)**2)/Math.sqrt(2*Math.PI)}
 const nodes=Array.from({length:9},(_,i)=>i-4),ww=nodes.map(z=>Math.exp(-z*z/2)),norm=sum(ww),sd=Math.sqrt(sum(nodes.map((z,i)=>z*z*ww[i]/norm)));
 const vn=nodes.flatMap((z,i)=>[-1/Math.sqrt(12),1/Math.sqrt(12)].map(u=>({z:z/sd,u,w:ww[i]/norm/2})));
 function frame(t,family="gaussian"){const [a,b,c,sx,sy,d=0]=t,lap=family==="laplace";let out=[];for(const j of rows){const shifts=vn.map(({z,u,w})=>{const y=j-sy*z-u;return {x:a+b*y+c*y*y/2+d*y**3/6,w}});for(const i of cols){let v=0;for(const {x,w} of shifts)v+=w*(primitive(i+.5-x,sx,lap)-primitive(i-.5-x,sx,lap));out.push(v)}}return out}
 function solve(A,b){const M=A.map((r,i)=>[...r,b[i]]),n=b.length;for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[k][i]))k=j;[M[i],M[k]]=[M[k],M[i]];const v=M[i][i];if(Math.abs(v)<1e-18)throw Error("singular");for(let j=i;j<=n;j++)M[i][j]/=v;for(let k=0;k<n;k++)if(k!==i){const v=M[k][i];for(let j=i;j<=n;j++)M[k][j]-=v*M[i][j]}}return M.map(r=>r[n])}
 function normal(J,r,damp){const n=J[0].length,A=Array.from({length:n},()=>Array(n).fill(0)),b=Array(n).fill(0);for(let k=0;k<J.length;k++)for(let i=0;i<n;i++){b[i]+=J[k][i]*r[k];for(let j=0;j<n;j++)A[i][j]+=J[k][i]*J[k][j]}for(let i=0;i<n;i++)A[i][i]+=damp;return solve(A,b)}
 function area(y){const v=rows.map((_,i)=>5.5-sum(y.slice(i*cols.length,(i+1)*cols.length)));return normal(rows.map(j=>[1,j,j*j]),v,0)}
 const bound=[[-.65,.65],[-.4,.4],[-.14,.14],[.25,1.3],[.25,1.3],[-.02,.02]];
 function fit(y,mode){const p=area(y),free=mode!=="iso",cubic=mode==="cubic";const toFull=t=>free?t:[...t,t[3]],f=t=>frame(toFull(t));
 let t=[p[0],p[1],2*p[2],.65,...(free?[.65]:[]),...(cubic?[0]:[])].map((v,i)=>clamp(v,...bound[i])),damp=1e-3;
 for(let k=0;k<14;k++){const z=f(t),r=y.map((v,i)=>v-z[i]),cc=t.map((_,j)=>{const tt=t.slice();tt[j]+=1e-4;return f(tt).map((v,i)=>(v-z[i])/1e-4)}),J=z.map((_,i)=>cc.map(col=>col[i]));const step=normal(J,r,damp),tt=t.map((v,i)=>clamp(v+step[i],...bound[i])),zz=f(tt),rr=y.map((v,i)=>v-zz[i]);if(dot(rr,rr)<dot(r,r)){t=tt;damp=Math.max(1e-8,damp/2)}else damp*=4}
 const zz=f(t),r=y.map((v,i)=>v-zz[i]);return {t:toFull(t),value:dot(r,r)}}
 const groups=["isotropic","anisotropic","weak_curvature","laplace","cubic"],names=["center_area","quadratic_area","joint_iso","joint_aniso","joint_cubic"],records=[];
 for(const seed of seeds){let state=seed;const rand=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296},un=(a,b)=>a+(b-a)*rand(),gauss=()=>Math.sqrt(-2*Math.log(Math.max(rand(),1e-12)))*Math.cos(2*Math.PI*rand());
 for(const group of groups)for(let k=0;k<3;k++){
 const a=un(-.4,.4),b=un(-.23,.23),c=(rand()<.5?-1:1)*un(group==="weak_curvature"?.002:.035,group==="weak_curvature"?.01:.085),sx=un(.4,.95),sy=group==="isotropic"?sx:un(.35,1.05),d=group==="cubic"?un(-.012,.012):0,t=[a,b,c,sx,sy,d];
 const clean=frame(t,group==="laplace"?"laplace":"gaussian"),y=clean.map(v=>v+noise*gauss()),fits=["iso","aniso","cubic"].map(mode=>fit(y,mode)),p=[5.5-sum(y.slice(3*cols.length,4*cols.length)),area(y)[0],...fits.map(f=>f.t[0])];
 records.push({seed,group,errors:Object.fromEntries(names.map((n,i)=>[n,p[i]-a])),sy_error:fits[1].t[4]-sy,sy_at_bound:fits[1].t[4]<=.25001||fits[1].t[4]>=1.29999,fit_residual_rms:Math.sqrt(fits[1].value/y.length)});
 }}
 const report={};for(const group of groups){const rr=records.filter(r=>r.group===group);report[group]={count:rr.length,rmse:Object.fromEntries(names.map(n=>[n,Math.sqrt(sum(rr.map(r=>r.errors[n]**2))/rr.length)])),sy_rmse:Math.sqrt(sum(rr.map(r=>r.sy_error**2))/rr.length),sy_bound_count:rr.filter(r=>r.sy_at_bound).length,mean_residual_rms:sum(rr.map(r=>r.fit_residual_rms))/rr.length}}
 const z=[{x:-1,y:-2,w:.2},{x:1,y:0,w:.4},{x:-.5,y:1,w:.4}],mx=sum(z.map(k=>k.w*k.x)),my=sum(z.map(k=>k.w*k.y)),V=sum(z.map(k=>k.w*(k.y-my)**2)),c=.08,b=.12,a=.17;
 const variance=j=>{const v=z.map(k=>({t:a+b*(j-k.y+my)+c/2*(j-k.y+my)**2+k.x-mx,w:k.w})),mu=sum(v.map(k=>k.w*k.t));return sum(v.map(k=>k.w*(k.t-mu)**2))};
 const est=(variance(4)+variance(-4)-2*variance(0))/(2*16*c*c);if(Math.abs(est-V)>1e-10)throw Error("moment identity");
 return {seeds,noise,cols,rows,episodes_per_seed_group:3,report,variance_identity:{V,est},records};
}
console.log(JSON.stringify(run(),null,2));
