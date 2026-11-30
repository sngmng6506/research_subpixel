// Task-directed local risk and constructed image-pair diagnostic; no training.
function run(){
 const cols=Array.from({length:11},(_,i)=>i-5),rows=Array.from({length:7},(_,i)=>i-3),noise=.002;
 const sum=x=>x.reduce((a,b)=>a+b,0),dot=(a,b)=>sum(a.map((v,i)=>v*b[i])),clamp=(x,l,h)=>Math.min(h,Math.max(l,x));
 function cdf(z){if(z===0)return .5;const a=Math.abs(z),t=1/(1+.2316419*a);const q=Math.exp(-a*a/2)/Math.sqrt(2*Math.PI)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return z>0?1-q:q}
 function primitive(t,s,lap){if(lap){const b=s/Math.SQRT2;return t>=0?t+.5*b*Math.exp(-t/b):.5*b*Math.exp(t/b)}return t*cdf(t/s)+s*Math.exp(-.5*(t/s)**2)/Math.sqrt(2*Math.PI)}
 const nodes=Array.from({length:9},(_,i)=>i-4),ww=nodes.map(z=>Math.exp(-z*z/2)),norm=sum(ww),sd=Math.sqrt(sum(nodes.map((z,i)=>z*z*ww[i]/norm)));
 const vn=nodes.flatMap((z,i)=>[-1/Math.sqrt(12),1/Math.sqrt(12)].map(u=>({z:z/sd,u,w:ww[i]/norm/2})));
 function frame(t,family="gaussian"){const [a,b,c,sx,sy,d=0]=t,lap=family==="laplace";let out=[];for(const j of rows){const shifts=vn.map(({z,u,w})=>{const y=j-sy*z-u;return {x:a+b*y+c*y*y/2+d*y**3/6,w}});for(const i of cols){let v=0;for(const {x,w} of shifts)v+=w*(primitive(i+.5-x,sx,lap)-primitive(i-.5-x,sx,lap));out.push(v)}}return out}
 function solve(A,b){const M=A.map((r,i)=>[...r,b[i]]),n=b.length;for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[k][i]))k=j;[M[i],M[k]]=[M[k],M[i]];const v=M[i][i];if(Math.abs(v)<1e-18)throw Error("singular");for(let j=i;j<=n;j++)M[i][j]/=v;for(let k=0;k<n;k++)if(k!==i){const v=M[k][i];for(let j=i;j<=n;j++)M[k][j]-=v*M[i][j]}}return M.map(r=>r[n])}
 function normal(J,r,damp){const n=J[0].length,A=Array.from({length:n},()=>Array(n).fill(0)),b=Array(n).fill(0);for(let k=0;k<J.length;k++)for(let i=0;i<n;i++){b[i]+=J[k][i]*r[k];for(let j=0;j<n;j++)A[i][j]+=J[k][i]*J[k][j]}for(let i=0;i<n;i++)A[i][i]+=damp;return solve(A,b)}

 const cases=[];
 for(const c of [0,.005,.02,.06]){
  const base=[.17,.12,c,.65,.65],y=frame(base),n=y.length,step=1e-4;
  const expand=t=>[t[0],t[1],t[2],t[3],t[3]];
  const f=t=>frame(expand(t));
  const p=base.slice(0,4);
  const colsJ=p.map((_,j)=>{let a=p.slice(),b=p.slice();a[j]+=step;b[j]-=step;const ya=f(a),yb=f(b);return ya.map((v,i)=>(v-yb[i])/(2*step))});
  const J=y.map((_,i)=>colsJ.map(t=>t[i]));
  const d=(()=>{let a=base.slice(),b=base.slice();a[4]+=step;b[4]-=step;const ya=frame(a),yb=frame(b);return ya.map((v,i)=>(v-yb[i])/(2*step))})();
  const proj=normal(J,d,0),dp=d.map((v,i)=>v-dot(J[i],proj)),s2=dot(dp,dp),k=proj[0],rho=.3;
  const alpha=rho*rho*s2/(noise*noise+rho*rho*s2);
  const w=J.map(row=>dot(row,solve(colsJ.map(v=>colsJ.map(u=>dot(v,u))),[1,0,0,0]))); // coordinate weight
  const var0=noise*noise*dot(w,w),r0=var0+k*k*rho*rho,r1=s2>1e-18?var0+k*k*noise*noise/s2:null,rr=var0+k*k*rho*rho*noise*noise/(noise*noise+rho*rho*s2);
  const altSy=.95;
  // Optimize remaining four parameters at fixed vertical blur to match base image.
  let t=p.slice(),damp=1e-4;
  const g=t=>frame([t[0],t[1],t[2],t[3],altSy]);
  for(let it=0;it<16;it++){const z=g(t),r=y.map((v,i)=>v-z[i]),cc=t.map((_,j)=>{const tt=t.slice();tt[j]+=step;return g(tt).map((v,i)=>(v-z[i])/step)}),jj=z.map((_,i)=>cc.map(col=>col[i])),inc=normal(jj,r,damp),tt=t.map((v,i)=>clamp(v+inc[i],...([[-.65,.65],[-.4,.4],[-.14,.14],[.25,1.3]][i]))),zz=g(tt),res=y.map((v,i)=>v-zz[i]);if(dot(res,res)<dot(r,r)){t=tt;damp=Math.max(1e-9,damp/2)}else damp*=4;}
  const diff=g(t).map((v,i)=>v-y[i]),D=Math.sqrt(dot(diff,diff))/noise,da=Math.abs(t[0]-base[0]);
  if(rr>r0+1e-14||(r1!==null&&rr>r1+1e-14))throw Error("risk identity");
  cases.push({c,k,observable_norm:Math.sqrt(s2),shrink:alpha,restricted_rmse:Math.sqrt(r0),expanded_rmse:r1===null?null:Math.sqrt(r1),shrink_rmse:Math.sqrt(rr),base,alternative:[...t,altSy],position_difference:da,image_rms:Math.sqrt(dot(diff,diff)/n),whitened_distance:D,two_point_abs_lower_bound:da*cdf(-D/2)});
 }
 // An exact linear toy: q=observable .1 and task sensitivity 1, prior bound .3.
 const toy={k:1,s:.1,sigma:.1,rho:.3};toy.alpha=toy.rho**2*toy.s**2/(toy.sigma**2+toy.rho**2*toy.s**2);
 return {noise,grid:"11x7",rho:.3,cases,toy};
}
console.log(JSON.stringify(run(),null,2));
