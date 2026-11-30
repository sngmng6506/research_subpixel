// Fixed-coarse stereo evaluator; disparity = x_left - x_right.
function core(){
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),mean=a=>a.reduce((s,x)=>s+x,0)/a.length,center=a=>{let m=mean(a);return a.map(x=>x-m)},clamp=(x,l,h)=>Math.max(l,Math.min(h,x));
 function pfm(bytes){
  let pos=0;function line(){let s="";while(pos<bytes.length&&bytes[pos]!==10)s+=String.fromCharCode(bytes[pos++]);if(pos===bytes.length)throw Error("truncated header");pos++;return s.trim()}
  const header=()=>{let s;do{s=line()}while(!s||s.startsWith("#"));return s};
  if(header()!=="Pf")throw Error("expected single-channel Pf");const [w,h]=header().split(/\s+/).map(Number),s=Number(header());
  if(!Number.isSafeInteger(w)||!Number.isSafeInteger(h)||w<=0||h<=0||!Number.isFinite(s)||!s||bytes.length-pos!==4*w*h)throw Error("invalid PFM");
  const v=new DataView(bytes.buffer,bytes.byteOffset+pos),data=new Float64Array(w*h);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++)data[y*w+x]=v.getFloat32(4*((h-1-y)*w+x),s<0);
  return {w,h,data,scale:Math.abs(s)};
 }
 function score(a,b){const den=Math.sqrt(dot(a,a)*dot(b,b));return den>1e-14?dot(a,b)/den:-Infinity}
 function segment(a,b,e,maxOffset=1){ // maximize ZNCC on raw-feature linear interpolation, after centering
  const v=e.map((x,i)=>x-b[i]),A=dot(a,b),B=dot(a,v),C=dot(b,b),D=dot(b,v),E=dot(v,v),den=B*D-A*E;
  const ts=[0,maxOffset];if(Math.abs(den)>1e-14){const t=(A*D-B*C)/den;if(t>0&&t<maxOffset)ts.push(t)}
  let best={t:0,s:-Infinity};for(const t of ts){const s=score(a,b.map((x,i)=>x+t*v[i]));if(s>best.s)best={t,s}}return best;
 }
 const names=["integer","parabola","equiangular","feature"];
 function fallback(){return {parabola:0,equiangular:0,feature:0,failed:[false,true,true,true]}}
 function offsets(a,l,b,r,maxOffset=.5){
  const L=score(a,l),C=score(a,b),R=score(a,r);
  if(![L,C,R].every(Number.isFinite))return fallback();
  const den=2*(2*C-L-R),m=2*Math.max(C-L,C-R),valid=C>=L&&C>=R,pok=valid&&den>1e-14,eok=valid&&m>1e-14;
  const x=segment(a,b,l,maxOffset),y=segment(a,b,r,maxOffset);
  const f=y.s>x.s?y.t:-x.t;
  return {parabola:pok?clamp((R-L)/den,-maxOffset,maxOffset):0,equiangular:eok?clamp((R-L)/m,-maxOffset,maxOffset):0,feature:f,failed:[false,!pok,!eok,!Number.isFinite(Math.max(x.s,y.s))]};
 }
 function evaluate({left,right,gt,mask,vertical=null,perfect=false,maxY=.05,ndisp,radius=2,stride=4,track="frozen",unit="Q",maxOffset=.5}){
  if(!perfect&&!vertical)throw Error("require verified perfect rectification or vertical GT");
  const {w,h}=left;
  if(!Number.isSafeInteger(w)||!Number.isSafeInteger(h)||w<1||h<1||left.data.length!==w*h||!Number.isFinite(maxY)||maxY<0||![.5,1].includes(maxOffset)||!["Q","H","F"].includes(unit))throw Error("invalid dimensions or options");
  for(const a of [right,gt,mask,...(vertical?[vertical]:[])])if(a.w!==w||a.h!==h||a.data.length!==w*h)throw Error("shape mismatch");
  if(!Number.isInteger(ndisp)||ndisp<1||!Number.isInteger(radius)||radius<1||!Number.isInteger(stride)||stride<1||!["oracle","frozen"].includes(track))throw Error("invalid options");
  const patch=(im,x,y)=>{if(x-radius<0||x+radius>=w)return null;let p=[];for(let j=y-radius;j<=y+radius;j++)for(let i=x-radius;i<=x+radius;i++)p.push(im.data[j*w+i]);return center(p)};
  let cachedY=-1,rightCache=[];
  function rightPatch(x,y){if(y!==cachedY){cachedY=y;rightCache=[]}if(x-radius<0||x+radius>=w)return null;return rightCache[x]??(rightCache[x]=patch(right,x,y))}
  const data=[],counts={sampled:0,masked:0,vertical:0,eligible:0,coarse_unavailable:0,fallback:0};
  for(let y=radius;y<h-radius;y+=stride)for(let x=radius;x<w-radius;x+=stride){
   counts.sampled++;const i=y*w+x,d=gt.data[i];if(mask.data[i]!==255||!Number.isFinite(d)){counts.masked++;continue}
   if(vertical&&(!Number.isFinite(vertical.data[i])||Math.abs(vertical.data[i])>maxY)){counts.vertical++;continue}
   counts.eligible++;const a=patch(left,x,y);let d0=0,best=-Infinity;
   if(track==="oracle"){d0=Math.floor(d+.5);if(!rightPatch(x-d0,y)||!Number.isFinite(score(a,rightPatch(x-d0,y)))){counts.coarse_unavailable++;continue}}
   else {for(let k=0;k<ndisp;k++){const b=rightPatch(x-k,y);if(!b)continue;const s=score(a,b);if(s>best){d0=k;best=s}}if(!Number.isFinite(best)){counts.coarse_unavailable++;continue}}
   const l=rightPatch(x-d0+1,y),b=rightPatch(x-d0,y),r=rightPatch(x-d0-1,y);
   const o=l&&b&&r?offsets(a,l,b,r,maxOffset):fallback();if(o.failed.some(Boolean))counts.fallback++;
   data.push({d,d0,failed:o.failed,errors:[d0-d,d0+o.parabola-d,d0+o.equiangular-d,d0+o.feature-d]});
  }
  function stats(rows){return Object.fromEntries(names.map((n,k)=>{let a=rows.map(r=>r.errors[k]);return [n,{n:a.length,fallback:rows.filter(r=>r.failed[k]).length,improved:rows.filter(r=>Math.abs(r.errors[k])+1e-12<Math.abs(r.errors[0])).length,degraded:rows.filter(r=>Math.abs(r.errors[k])>Math.abs(r.errors[0])+1e-12).length,mae:a.length?mean(a.map(Math.abs)):null,rmse:a.length?Math.sqrt(mean(a.map(x=>x*x))):null,bad:Object.fromEntries([.1,.25,.5].map(t=>[t,a.length?mean(a.map(x=>+(Math.abs(x)>t))):null])),phase:Array.from({length:10},(_,i)=>{const b=rows.filter(r=>Math.min(9,Math.floor(10*(r.d-Math.floor(r.d))))===i).map(r=>r.errors[k]);return {n:b.length,bias:b.length?mean(b):null}})}]}))}
  return {schema:2,track,unit,radius,stride,ndisp,maxOffset,counts,coverage:counts.eligible?data.length/counts.eligible:null,all:stats(data),inliers:stats(data.filter(r=>Math.abs(r.d0-r.d)<=.5))};
 }
 function checks(){
  let cases=0;const assert=(b)=>{if(!b)throw Error("check "+cases);cases++};
  for(const little of [true,false])for(const scale of [1,.003922]){const head=Array.from("Pf\n2 2\n"+(little?-scale:scale)+"\n").map(c=>c.charCodeAt(0)),buf=new Uint8Array(head.length+16);buf.set(head);const v=new DataView(buf.buffer,head.length);[3,4,1,2].forEach((x,i)=>v.setFloat32(i*4,x,little));assert([...pfm(buf).data].join()==="1,2,3,4")}
  const b=center([1,2,4,1]),r=center([2,1,5,3]),a=b.map((v,i)=>v*.7+r[i]*.3);assert(Math.abs(segment(a,b,r).t-.3)<1e-10);
  const w=56,h=24,make=f=>({w,h,data:Float64Array.from({length:w*h},(_,i)=>f(i%w,Math.floor(i/w)))}),texture=(x,y)=>Math.sin(.47*x+.15*y)+.3*Math.cos(.92*x-.7*y)+.2*Math.sin(.17*x*y);
  // Analytic continuous texture sampled independently at shifted coordinates; not real-camera data.
  const d=3.3,left=make(texture),right=make((x,y)=>2*texture(x+d,y)+.4),gt=make(()=>d),mask=make(()=>255);
  const result=evaluate({left,right,gt,mask,perfect:true,ndisp:8,track:"oracle",stride:2});
  assert(result.all.integer.n>0);assert(Math.abs(result.all.integer.mae-.3)<1e-12);assert(result.all.feature.mae<.3);
  const frozen=evaluate({left,right,gt,mask,perfect:true,ndisp:8,track:"frozen",stride:2});assert(frozen.all.integer.n>0);assert(frozen.inliers.integer.n<=frozen.all.integer.n);
  const empty=evaluate({left,right,gt,mask:make(()=>0),perfect:true,ndisp:8});assert(empty.all.integer.n===0&&empty.all.integer.mae===null);
  assert(Math.abs(segment(a,b,r,.2).t-.2)<1e-10);
  assert(result.counts.eligible===result.counts.coarse_unavailable+result.all.integer.n);
  assert(result.counts.sampled===result.counts.masked+result.counts.vertical+result.counts.eligible);
  assert(Object.values(frozen.all).every(v=>v.n===frozen.all.integer.n&&v.improved+v.degraded<=v.n&&v.phase.reduce((s,p)=>s+p.n,0)===v.n));
  const wide=evaluate({left,right,gt,mask,perfect:true,ndisp:8,track:"oracle",stride:2,maxOffset:1});
  assert(wide.all.integer.n===result.all.integer.n);
  const flat=make(()=>.5),unavailable=evaluate({left:flat,right:flat,gt,mask,perfect:true,ndisp:8,track:"oracle"});
  assert(unavailable.coverage===0&&unavailable.all.integer.n===0);
  const vertical=make(()=>.1),rejected=evaluate({left,right,gt,mask,vertical,ndisp:8});assert(rejected.counts.eligible===0&&rejected.coverage===null);
  return {cases,oracle:result,frozen,wide};
 }
 return {pfm,evaluate,checks};
}
export const {pfm,evaluate,checks}=core();
