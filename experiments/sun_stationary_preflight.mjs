// v18.8 exact executed core (JS); input verified against original Git blob hashes.
// Node CLI: node sun_stationary_preflight.mjs /path/to/Camera2 report.json
import {readFileSync,writeFileSync} from "node:fs";
import {join} from "node:path";
function gitBlobSha(a){const hdr=Array.from("blob "+a.length+"\0",c=>c.charCodeAt(0));const n=hdr.length+a.length;const data=new Uint8Array(Math.ceil((n+9)/64)*64);data.set(hdr);data.set(a,hdr.length);data[n]=128;new DataView(data.buffer).setUint32(data.length-4,n*8,false);const dv=new DataView(data.buffer),w=new Uint32Array(80);let H=[0x67452301,0xefcdab89,0x98badcfe,0x10325476,0xc3d2e1f0];const rol=(v,k)=>(v<<k)|(v>>>(32-k));for(let i=0;i<data.length;i+=64){for(let j=0;j<16;j++)w[j]=dv.getUint32(i+4*j,false);for(let j=16;j<80;j++)w[j]=rol(w[j-3]^w[j-8]^w[j-14]^w[j-16],1);let [a,b,c,d,e]=H;for(let j=0;j<80;j++){let f,k;if(j<20){f=(b&c)|(~b&d);k=0x5a827999;}else if(j<40){f=b^c^d;k=0x6ed9eba1;}else if(j<60){f=(b&c)|(b&d)|(c&d);k=0x8f1bbcdc;}else{f=b^c^d;k=0xca62c1d6;}const z=(rol(a,5)+f+e+k+w[j])|0;e=d;d=c;c=rol(b,30);b=a;a=z;}H=H.map((v,i)=>(v+[a,b,c,d,e][i])>>>0);}return H.map(v=>v.toString(16).padStart(8,"0")).join("");}
function decodeTiff(a){const d=new DataView(a.buffer,a.byteOffset,a.byteLength);if(a[0]!==73||a[1]!==73||d.getUint16(2,true)!==42)throw Error("Expected classic little-endian TIFF");const o=d.getUint32(4,true),n=d.getUint16(o,true),t={};for(let i=0;i<n;i++){let p=o+2+12*i,k=d.getUint16(p,true),ty=d.getUint16(p+2,true),c=d.getUint32(p+4,true);if(c===1&&(ty===3||ty===4)){if(k in t)throw Error("Duplicate scalar tag");t[k]=ty===3?d.getUint16(p+8,true):d.getUint32(p+8,true);}}if(d.getUint32(o+2+12*n,true)!==0||t[258]!==8||t[259]!==1||t[262]!==1||t[277]!==1||t[278]!==t[257]||(t[274]??1)!==1||(t[339]??1)!==1||t[279]!==t[256]*t[257]||!Number.isInteger(t[273])||t[273]+t[279]>a.length)throw Error("Unexpected TIFF layout");return {width:t[256],height:t[257],pixels:a.subarray(t[273],t[273]+t[279])};}
function summarize(frames){if(frames.length!==11||frames.some(f=>f.width!==frames[0].width||f.height!==frames[0].height))throw Error("Expected complete same-size 11-frame series");const N=frames[0].pixels.length;function pair(a,b){let s=0,q=0;for(let i=0;i<N;i++){let v=b[i]-a[i];s+=v;q+=v*v;}return {mean:s/N,rms:Math.sqrt(q/N),centered_rms:Math.sqrt(Math.max(0,q/N-(s/N)**2))};}return {width:frames[0].width,height:frames[0].height,pixels_per_frame:N,frames:frames.map((f,i)=>{let s=0,lo=0,hi=0;for(let v of f.pixels){s+=v;lo+=v===0;hi+=v===255;}return {index:i,mean:s/N,zero:lo,full_scale:hi};}),adjacent:frames.slice(1).map((f,i)=>({from:i,to:i+1,...pair(frames[i].pixels,f.pixels)})),fixed_reference:frames.slice(1).map((f,i)=>({from:0,to:i+1,...pair(frames[0].pixels,f.pixels)}))};}
const meta={
  "scope": "Descriptive exploratory acquisition preflight only; nominally stationary, not independently measured zero displacement or sensor-only noise. Full frames, including background; no ROI selection, no fitting, no inference. 8-bit stored intensity units.",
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
  ]
};
if(gitBlobSha(new Uint8Array())!=="e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")throw Error("SHA1 self-test failed");
if(process.argv.length!==4)throw Error("expected input directory and new output path");
const frames=meta.inputs.map(e=>{const b=readFileSync(join(process.argv[2],e.file));if(b.length!==e.bytes||gitBlobSha(b)!==e.git_blob_sha)throw Error("Input mismatch: "+e.file);return decodeTiff(b);});
writeFileSync(process.argv[3],JSON.stringify({...meta,...summarize(frames)},null,2)+"\n",{flag:"wx"});
