// Frozen v19.2 exploratory comparator: exact v189/190 patch centers and pairs; central31x31, existing 35px support.
// Keys cubic a=-.5, forward positive-gain affine photometric profile, zero initialization, bounded local GN.
// No known truth, no physical accuracy or exact v163 spline/IC-GN claim.
import {readFileSync,writeFileSync} from "node:fs";
import {join} from "node:path";
function gitBlobSha(a){const hdr=Array.from("blob "+a.length+"\0",c=>c.charCodeAt(0));const n=hdr.length+a.length;const data=new Uint8Array(Math.ceil((n+9)/64)*64);data.set(hdr);data.set(a,hdr.length);data[n]=128;new DataView(data.buffer).setUint32(data.length-4,n*8,false);const dv=new DataView(data.buffer),w=new Uint32Array(80);let H=[0x67452301,0xefcdab89,0x98badcfe,0x10325476,0xc3d2e1f0];const rol=(v,k)=>(v<<k)|(v>>>(32-k));for(let i=0;i<data.length;i+=64){for(let j=0;j<16;j++)w[j]=dv.getUint32(i+4*j,false);for(let j=16;j<80;j++)w[j]=rol(w[j-3]^w[j-8]^w[j-14]^w[j-16],1);let [a,b,c,d,e]=H;for(let j=0;j<80;j++){let f,k;if(j<20){f=(b&c)|(~b&d);k=0x5a827999;}else if(j<40){f=b^c^d;k=0x6ed9eba1;}else if(j<60){f=(b&c)|(b&d)|(c&d);k=0x8f1bbcdc;}else{f=b^c^d;k=0xca62c1d6;}const z=(rol(a,5)+f+e+k+w[j])|0;e=d;d=c;c=rol(b,30);b=a;a=z;}H=H.map((v,i)=>(v+[a,b,c,d,e][i])>>>0);}return H.map(v=>v.toString(16).padStart(8,"0")).join("");}
function decodeTiff(a){const d=new DataView(a.buffer,a.byteOffset,a.byteLength);if(a[0]!==73||a[1]!==73||d.getUint16(2,true)!==42)throw Error("Expected classic little-endian TIFF");const o=d.getUint32(4,true),n=d.getUint16(o,true),t={};for(let i=0;i<n;i++){let p=o+2+12*i,k=d.getUint16(p,true),ty=d.getUint16(p+2,true),c=d.getUint32(p+4,true);if(c===1&&(ty===3||ty===4)){if(k in t)throw Error("Duplicate scalar tag");t[k]=ty===3?d.getUint16(p+8,true):d.getUint32(p+8,true);}}if(d.getUint32(o+2+12*n,true)!==0||t[258]!==8||t[259]!==1||t[262]!==1||t[277]!==1||t[278]!==t[257]||(t[274]??1)!==1||(t[339]??1)!==1||t[279]!==t[256]*t[257]||!Number.isInteger(t[273])||t[273]+t[279]>a.length)throw Error("Unexpected TIFF layout");return {width:t[256],height:t[257],pixels:a.subarray(t[273],t[273]+t[279])};}
function weights(t){return [[-.5*t+t*t-.5*t*t*t,1-2.5*t*t+1.5*t*t*t,.5*t+2*t*t-1.5*t*t*t,-.5*t*t+.5*t*t*t],[-.5+2*t-1.5*t*t,-5*t+4.5*t*t,.5+4*t-4.5*t*t,-t+1.5*t*t]];}
function prepare(a){let x=new Float64Array(961),s=0,k=0;for(let j=2;j<33;j++)for(let i=2;i<33;i++){let v=a[j*35+i];x[k++]=v;s+=v;}let mean=s/961,q=0;for(let i=0;i<x.length;i++){x[i]-=mean;q+=x[i]*x[i];}return {x,q};}
function evalAt(A,b,dx,dy){
  const fx=Math.floor(dx),fy=Math.floor(dy),[wx,dwx]=weights(dx-fx),[wy,dwy]=weights(dy-fy);
  const H=new Float64Array(35*31),G=new Float64Array(35*31);
  for(let j=0;j<35;j++)for(let i=0;i<31;i++){let k=j*35+i+1+fx,l=j*31+i;let v0=b[k],v1=b[k+1],v2=b[k+2],v3=b[k+3];H[l]=wx[0]*v0+wx[1]*v1+wx[2]*v2+wx[3]*v3;G[l]=dwx[0]*v0+dwx[1]*v1+dwx[2]*v2+dwx[3]*v3;}
  let s=0,sx=0,sy=0,bb=0,xx=0,yy=0,xy=0,bx=0,by=0,ab=0,ax=0,ay=0,k=0;
  for(let j=0;j<31;j++)for(let i=0;i<31;i++){let l=(j+1+fy)*31+i,L=l+31,M=l+62,N=l+93;
    let h0=H[l],h1=H[L],h2=H[M],h3=H[N];
    let v=wy[0]*h0+wy[1]*h1+wy[2]*h2+wy[3]*h3,gx=wy[0]*G[l]+wy[1]*G[L]+wy[2]*G[M]+wy[3]*G[N],gy=dwy[0]*h0+dwy[1]*h1+dwy[2]*h2+dwy[3]*h3,a=A.x[k++];
    s+=v;sx+=gx;sy+=gy;bb+=v*v;xx+=gx*gx;yy+=gy*gy;xy+=gx*gy;bx+=v*gx;by+=v*gy;ab+=a*v;ax+=a*gx;ay+=a*gy;
  }
  const n=961;bb-=s*s/n;xx-=sx*sx/n;yy-=sy*sy/n;xy-=sx*sy/n;bx-=s*sx/n;by-=s*sy/n;
  if(!(A.q>1e-6&&bb>1e-6&&ab>0))return null;
  let alpha=ab/bb;xx-=bx*bx/bb;yy-=by*by/bb;xy-=bx*by/bb;
  let det=xx*yy-xy*xy,tr=xx+yy;if(!(det>0&&tr>0))return null;let hi=(tr+Math.hypot(xx-yy,2*xy))/2,lo=det/hi;if(!(lo/n>1e-6&&lo/hi>1e-8))return null;
  let rx=(ax-alpha*bx)/alpha,ry=(ay-alpha*by)/alpha;
  return {loss:Math.max(0,1-ab*ab/(A.q*bb)),step:[(yy*rx-xy*ry)/det,(xx*ry-xy*rx)/det]};
}
function fit(a,b){let A=prepare(a),x=0,y=0,z=evalAt(A,b,0,0);if(!z)return {invalid:"degenerate_start"};let initial=z.loss;
  for(let it=0;it<20;it++){
    let [u,v]=z.step;if(!Number.isFinite(u+v))return {invalid:"nonfinite"};if(Math.hypot(u,v)<=1e-6)return {dx:x,dy:y,iterations:it,loss:z.loss,initial};
    let ok=false;
    for(let k=0;k<9;k++){let t=2**(-k),nx=x+t*u,ny=y+t*v;if(Math.abs(nx)>=.5||Math.abs(ny)>=.5)continue;let q=evalAt(A,b,nx,ny);if(q&&q.loss<z.loss){x=nx;y=ny;z=q;ok=true;break;}}
    if(!ok)return {invalid:"line_search"};
  }
  return {invalid:"iteration_limit"};
}
function selfTest(){let n=0;const ok=(x,msg)=>{if(!x)throw Error("software check: "+msg);n++;};let f=(x,y)=>70+22*Math.sin(.17*x+.11*y)+17*Math.cos(.21*y-.07*x)+11*Math.sin(.25*x-.19*y);
 const patch=(dx,dy,g=1,b=0)=>Float64Array.from({length:1225},(_,i)=>g*f(i%35-dx,Math.floor(i/35)-dy)+b);
 let a=patch(0,0),s=fit(a,a);ok(!s.invalid&&Math.hypot(s.dx,s.dy)<1e-6,"identity");
 for(let [x,y] of [[.12,-.07],[-.18,.22],[.35,.3]]){let q=fit(a,patch(x,y,1.15,9));ok(!q.invalid&&Math.hypot(q.dx-x,q.dy-y)<.003,"signed smooth shift "+JSON.stringify(q));}
 let c=new Float64Array(1225).fill(12);ok(!!fit(c,c).invalid,"flat");
 let d=Float64Array.from({length:1225},(_,i)=>Math.sin(i%35*.25));ok(!!fit(d,d).invalid,"rank one");
 let w=weights(.37);ok(Math.abs(w[0].reduce((s,x)=>s+x,0)-1)<1e-12&&Math.abs(w[1].reduce((s,x)=>s+x,0))<1e-12,"partition of unity and derivative");
 let X=prepare(a),b=patch(.12,-.07),p=evalAt(X,b,.08,.04),p2=evalAt(X,b,.08+p.step[0]*.01,.04+p.step[1]*.01);ok(p2.loss<p.loss,"descent direction");return n;
}
function patch35(frame,x,y){const w=frame.width,h=frame.height;if(x-17<0||y-17<0||x+17>=w||y+17>=h)throw Error("patch outside input");let a=new Float64Array(1225);for(let j=0;j<35;j++)a.set(frame.pixels.subarray((y-17+j)*w+x-17,(y-17+j)*w+x+18),j*35);return a;}
function run(frames,prior){
  if(frames.length!==11||frames.some(f=>f.width!==prior.width||f.height!==prior.height))throw Error("image shape");
  let n=11,results=[],mags=[],diffs=[],bad={},allComplete=[],oldComplete=[],maxIter=0;
  const rms=a=>a.length?Math.sqrt(a.reduce((s,v)=>s+v*v,0)/a.length):null,mean=a=>a.reduce((s,v)=>s+v,0)/a.length,quant=(a,p)=>[...a].sort((x,y)=>x-y)[Math.ceil(p*a.length)-1]??null;
  for(const p of prior.patches){if(p.pairs.length!==55||!p.potential||p.pairs.some(q=>q.invalid))throw Error("unexpected prior selection");let patches=frames.map(f=>patch35(f,p.x,p.y)),pot=Array.from({length:n},()=>[0,0]),rows=[],valid=true,old=Array.from({length:n},()=>[0,0]);let k=0;
    for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){let before=p.pairs[k++];if(before.i!==i||before.j!==j)throw Error("prior index mismatch");let z=fit(patches[i],patches[j]);rows.push(z);if(z.invalid){bad[z.invalid]=(bad[z.invalid]??0)+1;valid=false;continue;}maxIter=Math.max(maxIter,z.iterations);mags.push(Math.hypot(z.dx,z.dy));diffs.push(Math.hypot(z.dx-before.dx,z.dy-before.dy));pot[i][0]-=z.dx/n;pot[i][1]-=z.dy/n;pot[j][0]+=z.dx/n;pot[j][1]+=z.dy/n;old[i][0]-=before.dx/n;old[i][1]-=before.dy/n;old[j][0]+=before.dx/n;old[j][1]+=before.dy/n;}
    if(valid){allComplete.push(pot);oldComplete.push(old);}
    results.push({x:p.x,y:p.y,pairs:rows,complete:valid,potential:valid?pot:null});
  }
  function decomp(ps){if(!ps.length)return null;let means=Array.from({length:n},(_,i)=>({i,dx:mean(ps.map(p=>p[i][0])),dy:mean(ps.map(p=>p[i][1]))}));let total=rms(ps.flatMap(p=>p.map(q=>Math.hypot(...q)))),common=rms(means.map(q=>Math.hypot(q.dx,q.dy))),spatial=rms(ps.flatMap(p=>p.map((q,i)=>Math.hypot(q[0]-means[i].dx,q[1]-means[i].dy))));return {total,common,spatial,share:common**2/total**2,frameMeans:means};}
  let cubic=decomp(allComplete),linear=decomp(oldComplete);let diffCommon=cubic?rms(cubic.frameMeans.map((q,i)=>Math.hypot(q.dx-linear.frameMeans[i].dx,q.dy-linear.frameMeans[i].dy))):null;
  return {attempts:prior.patches.length*55,valid:mags.length,invalid:bad,complete_patches:allComplete.length,max_iterations:maxIter,pair_rms:rms(mags),p95:quant(mags,.95),paired_method_rms:rms(diffs),paired_method_p95:quant(diffs,.95),paired_method_max:diffs.length?Math.max(...diffs):null,cubic,linear_matched:linear,common_difference_rms:diffCommon,rows:results};
}
const allowed={"886343dde7183375cccb1e789d38b1923a73bef5":"Camera2","e6bc3321ca032c6110505bf1098b2675a4e40746":"Camera1"};
if(gitBlobSha(new Uint8Array())!=="e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")throw Error("hash");
const checks=selfTest();
if(process.argv.length!==5)throw Error("expected input directory, frozen prior report, new output path");
const b=readFileSync(process.argv[3]),prior_blob=gitBlobSha(b);if(!allowed[prior_blob])throw Error("unknown prior");
const prior=JSON.parse(b.toString("utf8")),frames=prior.inputs.map(e=>{const b=readFileSync(join(process.argv[2],e.file));if(b.length!==e.bytes||gitBlobSha(b)!==e.git_blob_sha)throw Error("input hash mismatch");return decodeTiff(b);});
writeFileSync(process.argv[4],JSON.stringify({camera:allowed[prior_blob],prior_blob,checks,inputs:prior.inputs,...run(frames,prior)})+"\n",{flag:"wx"});
