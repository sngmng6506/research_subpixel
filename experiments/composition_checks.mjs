// Deterministic algebra and monotone response interpolation checks; not imaging performance.
function verify(){
 const p=1, k=.19, a=.16, n=9, v=Array.from({length:n},(_,i)=>1/(1+Math.exp(-(i-4.2)/.7))), g=v.map((_,i)=>(i-4)/4), sum=x=>x.reduce((s,t)=>s+t,0);
 const R=(t,k)=>t+k*(t*t-t), base=v, gain=v.map((t,i)=>(1+a*g[i])*t);
 const obs=gain.map(t=>R(t,k));
 const predicted=v.map((t,i)=>a*k*g[i]*t*(2*t-1)+a*a*k*g[i]**2*t*t);
 const diff=obs.map((t,i)=>t-R(v[i],k)-gain[i]+base[i]);
 const interactionError=Math.max(...diff.map((t,i)=>Math.abs(t-predicted[i])));
 const sensorError=Math.abs(-p*sum(v.map(t=>R(t,k)-t))-p*k*sum(v.map(t=>t*(1-t))));
 const areaInteraction=-p*sum(diff);
 const e1=.4,e2=.9,q=.25,beta=.08;
 const raw=(e,t,b)=>e*t+q*(e*t)**2+b*(e*t)**3;
 const recover=(t,b)=>(e2*raw(e1,t,b)/e1-e1*raw(e2,t,b)/e2)/(e2-e1);
 const exposureError=Math.max(...v.map(t=>Math.abs(recover(t,0)-t)));
 const cubicError=Math.max(...v.map(t=>Math.abs(recover(t,beta)-t+beta*e1*e2*t**3)));
 // Finite generic reference and target inputs; monotonicity of interpolated response.
 const F=t=>1/(1+Math.exp(-t));
 const anchor=[-2,-1,0,1,2].map(i=>[F(i-.1),F(i-.1)]);
 const dx=.03;
 const targets=[.33,.58].flatMap(x=>[-2,-1,0,1,2].map(i=>[F(i-x-dx),F(i-x)]));
 const knots=[[0,0],...anchor,...targets,[1,1]].sort((x,y)=>x[0]-y[0]);
 const minSlope=Math.min(...knots.slice(1).map((t,i)=>(t[1]-knots[i][1])/(t[0]-knots[i][0])));
 if(interactionError>1e-12||sensorError>1e-12||exposureError>1e-12||cubicError>1e-12||minSlope<=0)throw Error("check failed");
 return {groups:5,interactionError,sensorError,areaInteraction,exposureError,cubicError,minSlope,ambiguousTargetShift:dx};
}
console.log(JSON.stringify(verify(),null,2));
