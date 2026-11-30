// Single-image slanted-edge ordinal enclosure diagnostic; deterministic synthetic images.
function run(){
 const seed=260119;let state=seed;const rnd=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296};
 const cols=Array.from({length:11},(_,i)=>i-5),sizes=[1,3,7,15],slopes=[0,.04,.23],sigmas=[.45,.8],phases=Array.from({length:24},(_,i)=>-.5+(i+.37)/24),eps=.001;
 function cdf(z){if(z===0)return .5;const a=Math.abs(z),t=1/(1+.2316419*a);const q=Math.exp(-a*a/2)/Math.sqrt(2*Math.PI)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return z>0?1-q:q}
 function frame(a,b,s,n,mode,noise){
  const data=[];for(let j=-(n-1)/2;j<=(n-1)/2;j++)for(const i of cols){let v=0;for(let k=0;k<8;k++)for(let l=0;l<8;l++){const x=i+(k+.5)/8-.5,y=j+(l+.5)/8-.5;v+=cdf((x-a-b*y)/(s*Math.sqrt(1+b*b)))/64}
   if(mode==="symmetric")v+=.25*v*(1-v)*(2*v-1);if(mode==="asymmetric")v+=.25*(v*v-v);
   data.push({i,j,v:v+noise*(2*rnd()-1)});
  }return data
 }
 function clip(poly,A,B,C){
  const result=[];for(let k=0;k<poly.length;k++){const p=poly[k],q=poly[(k+1)%poly.length],f=A*p[0]+B*p[1]-C,g=A*q[0]+B*q[1]-C;
   if(f<=1e-12)result.push(p);
   if((f>1e-12)!==(g>1e-12)){const t=f/(f-g);result.push([p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1])])}
  }return result
 }
 function interval(data,noise){
  let poly=[[-.5,-.35],[.5,-.35],[.5,.35],[-.5,.35]];const margin=2*noise+1e-10;
  for(let k=0;k<data.length&&poly.length;k++)for(let l=k;l<data.length&&poly.length;l++){
   const p=data[k],q=data[l],d=p.v-q.v,e=p.v+q.v-1;
   if(Math.abs(d)>margin){const s=Math.sign(d);poly=clip(poly,0,s*(p.j-q.j),s*(p.i-q.i))}
   if(Math.abs(e)>margin){const s=Math.sign(e);poly=clip(poly,2*s,s*(p.j+q.j),s*(p.i+q.i))}
  }
  if(!poly.length)return null;
  const a=poly.map(p=>p[0]);return [Math.min(...a),Math.max(...a)]
 }
 const rows=[];
 for(const mode of ["linear","symmetric","asymmetric"])for(const n of sizes)for(const b of slopes){
  let total=0,covered=0,empty=0,radii=[],err=[],areaErr=[];
  for(const s of sigmas)for(const a of phases){
   const data=frame(a,b,s,n,mode,eps),I=interval(data,eps);total++;
   const area=5.5-data.reduce((v,p)=>v+p.v,0)/n;areaErr.push(area-a);
   if(I){radii.push((I[1]-I[0])/2);err.push((I[0]+I[1])/2-a);if(a>=I[0]-1e-9&&a<=I[1]+1e-9)covered++}else empty++;
  }
  const avg=x=>x.length?x.reduce((a,b)=>a+b,0)/x.length:null,rmse=x=>x.length?Math.sqrt(avg(x.map(v=>v*v))):null;
  if(mode!=="asymmetric"&&covered!==total)throw Error("valid model failed coverage "+[mode,n,b]);
  rows.push({mode,n,b,total,covered,empty,mean_radius:avg(radii),max_radius:radii.length?Math.max(...radii):null,midpoint_rmse_nonempty:rmse(err),area_rmse:rmse(areaErr)});
 }
 return {seed,eps,cols,sizes,slopes,sigmas,phase_count:phases.length,quadrature:"8x8 midpoint aperture; approximate normal CDF",rows}
}
console.log(JSON.stringify(run(),null,2));
