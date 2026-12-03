import {readFileSync,writeFileSync} from "node:fs";
import {join} from "node:path";
function gitBlobSha(a){const hdr=Array.from("blob "+a.length+"\0",c=>c.charCodeAt(0));const n=hdr.length+a.length;const data=new Uint8Array(Math.ceil((n+9)/64)*64);data.set(hdr);data.set(a,hdr.length);data[n]=128;new DataView(data.buffer).setUint32(data.length-4,n*8,false);const dv=new DataView(data.buffer),w=new Uint32Array(80);let H=[0x67452301,0xefcdab89,0x98badcfe,0x10325476,0xc3d2e1f0];const rol=(v,k)=>(v<<k)|(v>>>(32-k));for(let i=0;i<data.length;i+=64){for(let j=0;j<16;j++)w[j]=dv.getUint32(i+4*j,false);for(let j=16;j<80;j++)w[j]=rol(w[j-3]^w[j-8]^w[j-14]^w[j-16],1);let [a,b,c,d,e]=H;for(let j=0;j<80;j++){let f,k;if(j<20){f=(b&c)|(~b&d);k=0x5a827999;}else if(j<40){f=b^c^d;k=0x6ed9eba1;}else if(j<60){f=(b&c)|(b&d)|(c&d);k=0x8f1bbcdc;}else{f=b^c^d;k=0xca62c1d6;}const z=(rol(a,5)+f+e+k+w[j])|0;e=d;d=c;c=rol(b,30);b=a;a=z;}H=H.map((v,i)=>(v+[a,b,c,d,e][i])>>>0);}return H.map(v=>v.toString(16).padStart(8,"0")).join("");}
function decodeTiff(a){const d=new DataView(a.buffer,a.byteOffset,a.byteLength);if(a[0]!==73||a[1]!==73||d.getUint16(2,true)!==42)throw Error("Expected classic little-endian TIFF");const o=d.getUint32(4,true),n=d.getUint16(o,true),t={};for(let i=0;i<n;i++){let p=o+2+12*i,k=d.getUint16(p,true),ty=d.getUint16(p+2,true),c=d.getUint32(p+4,true);if(c===1&&(ty===3||ty===4)){if(k in t)throw Error("Duplicate scalar tag");t[k]=ty===3?d.getUint16(p+8,true):d.getUint32(p+8,true);}}if(d.getUint32(o+2+12*n,true)!==0||t[258]!==8||t[259]!==1||t[262]!==1||t[277]!==1||t[278]!==t[257]||(t[274]??1)!==1||(t[339]??1)!==1||t[279]!==t[256]*t[257]||!Number.isInteger(t[273])||t[273]+t[279]>a.length)throw Error("Unexpected TIFF layout");return {width:t[256],height:t[257],pixels:a.subarray(t[273],t[273]+t[279])};}
function solve(rows){let s=[0,0,0,0],m=Array.from({length:4},()=>[0,0,0,0]);const n=rows.length;for(const v of rows){for(let i=0;i<4;i++){s[i]+=v[i];for(let j=i;j<4;j++)m[i][j]+=v[i]*v[j];}}for(let i=0;i<4;i++)for(let j=i;j<4;j++)m[i][j]=m[j][i]=m[i][j]/n-s[i]*s[j]/n**2;if(!(m[2][2]>1e-6))return null;const p=(i,j)=>m[i][j]-m[i][2]*m[j][2]/m[2][2];let xx=p(0,0),xy=p(0,1),yy=p(1,1),xr=p(0,3),yr=p(1,3),tr=xx+yy,det=xx*yy-xy*xy;if(!(tr>0&&det>0))return null;let hi=(tr+Math.hypot(xx-yy,2*xy))/2,lo=det/hi;if(!(lo>1e-6&&lo/hi>1e-8))return null;let a=(yy*xr-xy*yr)/det,b=(xx*yr-xy*xr)/det;return {dx:-a,dy:-b,lambda_min:lo,condition:hi/lo,residual_rms:Math.sqrt(Math.max(0,p(3,3)-a*xr-b*yr))};}
function patchRows(a,b,w,x,y){let rows=[];for(let j=y-16;j<=y+16;j++)for(let i=x-16;i<=x+16;i++){let k=j*w+i;rows.push([(a[k+1]-a[k-1]+b[k+1]-b[k-1])/4,(a[k+w]-a[k-w]+b[k+w]-b[k-w])/4,(a[k]+b[k])/2,b[k]-a[k]]);}return rows;}
function selfTest(){let checks=0;function ok(x){if(!x)throw Error("self-test failure "+checks);checks++;}const rows=Array.from({length:100},(_,i)=>{let x=Math.sin(i),y=Math.cos(2*i),m=(i%7)*10;return [x,y,m,-.08*x+.04*y+.02*m+3];});let a=solve(rows);ok(Math.abs(a.dx-.08)<1e-10);ok(Math.abs(a.dy+.04)<1e-10);let b=solve(rows.map(v=>[v[0],v[1],v[2],-v[3]]));ok(Math.abs(a.dx+b.dx)<1e-12&&Math.abs(a.dy+b.dy)<1e-12);ok(solve(rows.map(v=>[0,0,v[2],v[3]]))===null);ok(solve(rows.map(v=>[v[0],v[0],v[2],v[3]]))===null);ok(solve(rows.map(v=>[v[0],v[1],5,v[3]]))===null);return checks;}
function run(frames){const w=frames[0].width,h=frames[0].height,n=frames.length;if(n!==11||frames.some(f=>f.width!==w||f.height!==h)||w!==1552||h!==836)throw Error("Unexpected image dimensions");let patches=[],pairs=[],excluded=[];const rms=arr=>Math.sqrt(arr.reduce((s,v)=>s+v*v,0)/arr.length);const mean=arr=>arr.reduce((s,v)=>s+v,0)/arr.length;const quant=(arr,p)=>{let a=[...arr].sort((a,b)=>a-b);return a[Math.ceil(p*a.length)-1];};
for(let y=247;y<=572;y+=66)for(let x=47;x<=1497;x+=66){let sum=0,zeros=0,full=0;for(let j=y-16;j<=y+16;j++)for(let i=x-16;i<=x+16;i++){let v=frames[0].pixels[j*w+i];sum+=v;zeros+=v===0;full+=v===255;}let avg=sum/1089;if(avg<=25){excluded.push({x,y,mean:avg});continue;}let p={x,y,mean:avg,zeros,full,pairs:[]};let pot=Array.from({length:n},()=>[0,0]);let valid=true;for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){let s=solve(patchRows(frames[i].pixels,frames[j].pixels,w,x,y));p.pairs.push({i,j,...(s??{invalid:true})});if(!s){valid=false;continue;}pot[i][0]-=s.dx/n;pot[i][1]-=s.dy/n;pot[j][0]+=s.dx/n;pot[j][1]+=s.dy/n;pairs.push({i,j,x,y,...s});}if(valid){p.potential=pot;p.pair_rms=rms(p.pairs.map(q=>Math.hypot(q.dx,q.dy)));p.nonadditive_rms=rms(p.pairs.map(q=>Math.hypot(q.dx-pot[q.j][0]+pot[q.i][0],q.dy-pot[q.j][1]+pot[q.i][1])));}patches.push(p);}
let valid=patches.filter(p=>p.potential);if(!valid.length)throw Error("No complete patch");let mags=pairs.map(q=>Math.hypot(q.dx,q.dy));let frameMeans=Array.from({length:n},(_,i)=>({i,dx:mean(valid.map(p=>p.potential[i][0])),dy:mean(valid.map(p=>p.potential[i][1]))}));let spatialRms=rms(valid.flatMap(p=>p.potential.map((v,i)=>Math.hypot(v[0]-frameMeans[i].dx,v[1]-frameMeans[i].dy))));let totalPotRms=rms(valid.flatMap(p=>p.potential.map(v=>Math.hypot(...v))));let frameMeanRms=rms(frameMeans.map(v=>Math.hypot(v.dx,v.dy)));return {width:w,height:h,checks:selfTest(),candidate_patches:patches.length+excluded.length,eligible_patches:patches.length,excluded,complete_patches:valid.length,attempts:patches.length*55,valid_pairs:pairs.length,linearization_warn_pairs:mags.filter(v=>v>.25).length,pair_rms:rms(mags),pair_p50:quant(mags,.5),pair_p95:quant(mags,.95),pair_max:Math.max(...mags),fixed_reference_rms:rms(pairs.filter(p=>p.i===0).map(p=>Math.hypot(p.dx,p.dy))),nonadditive_rms:rms(valid.map(p=>p.nonadditive_rms)),complete_pair_rms:rms(valid.map(p=>p.pair_rms)),frame_potential_rms:totalPotRms,common_frame_rms:frameMeanRms,spatial_rms:spatialRms,frameMeans,patches};}
const meta={
  "repo": "gventer/SUN-DICDataSets",
  "ref": "91fa65bb85141cf8b3ca6e5c54b0e71685b92967",
  "path": "HEDogbone/Sample6/NoiseFloor/8bit/Camera2/",
  "inputs": [
    {
      "file": "series_step_0.tif",
      "git_blob_sha": "e60305a2ecd0a3f5b443ffd958ff61ddb12fe313",
      "bytes": 1297728
    },
    {
      "file": "series_step_1.tif",
      "git_blob_sha": "c5c3917e36144fb9c450b448e71e0be5f5c08c8f",
      "bytes": 1297728
    },
    {
      "file": "series_step_2.tif",
      "git_blob_sha": "6f22b330089a7e55b1336c2f785c814cd54583f7",
      "bytes": 1297728
    },
    {
      "file": "series_step_3.tif",
      "git_blob_sha": "4eb12cfa0c8e6d1ea1d6aa55e8279d98f5346d1a",
      "bytes": 1297728
    },
    {
      "file": "series_step_4.tif",
      "git_blob_sha": "f0d2c75ac94ad201f56ed7b27edb979783ba0b60",
      "bytes": 1297728
    },
    {
      "file": "series_step_5.tif",
      "git_blob_sha": "0069fb125ec9a0441a24ddfc12c6636755a62d9c",
      "bytes": 1297728
    },
    {
      "file": "series_step_6.tif",
      "git_blob_sha": "6f333970608bee558054f0cbcdd2a4b32f6a49a6",
      "bytes": 1297728
    },
    {
      "file": "series_step_7.tif",
      "git_blob_sha": "91320a96020d90af035197c6d7c9470f462ebfdd",
      "bytes": 1297728
    },
    {
      "file": "series_step_8.tif",
      "git_blob_sha": "659e87cab7e031931e6760a11cdce42f854852b3",
      "bytes": 1297728
    },
    {
      "file": "series_step_9.tif",
      "git_blob_sha": "1dc07ddd59d3f7813fa0d1affbe7ffb31978c49e",
      "bytes": 1297728
    },
    {
      "file": "series_step_10.tif",
      "git_blob_sha": "b69359043ca3ecf44684aabee8c1a11a4e040aba",
      "bytes": 1297728
    }
  ],
  "scope": "Small descriptive nominal-stationary first-order translation diagnostic. Original INI ROI (30,230,1485,360), 33x33, stride66, first-frame mean>25 (own guard). Symmetric central gradient, midpoint intensity and intercept nuisance. No image warping, no IC-GN reproduction, no true displacement or noise-only claim. 55 unordered frame pairs; graph centered potential is descriptive, not truth. Units stored pixels."
};
if(gitBlobSha(new Uint8Array())!=="e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")throw Error("hash self test");selfTest();
if(process.argv.length!==4)throw Error("expected input directory and new output path");
const frames=meta.inputs.map(e=>{const b=readFileSync(join(process.argv[2],e.file));if(b.length!==e.bytes||gitBlobSha(b)!==e.git_blob_sha)throw Error("Input mismatch");return decodeTiff(b);});
writeFileSync(process.argv[3],JSON.stringify({...meta,...run(frames)},null,2)+"\n",{flag:"wx"});
