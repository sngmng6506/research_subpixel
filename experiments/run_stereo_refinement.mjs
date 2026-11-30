// Usage: node experiments/run_stereo_refinement.mjs --self-test
import {readFileSync,writeFileSync} from "node:fs";
import {join} from "node:path";
import {spawnSync} from "node:child_process";
import {pfm,evaluate,checks} from "./stereo_refinement.mjs";
const args=process.argv.slice(2);
if(args[0]==="--self-test"){console.log(JSON.stringify(checks(),null,2));process.exit(0)}
const root=args.shift();if(!root)throw Error("scene directory required");
const opts={};
const flags=new Set(["--perfect"]),values=new Set(["--vertical","--max-y","--unit","--track","--stride","--radius","--gt","--mask","--output","--max-offset","--scene-id","--python"]);
while(args.length){const k=args.shift();if(k in opts)throw Error("duplicate option "+k);if(flags.has(k))opts[k]=true;else if(values.has(k)){if(!args.length||args[0].startsWith("--"))throw Error("missing value "+k);opts[k]=args.shift()}else throw Error("unknown option "+k)}
if(!opts["--perfect"]&&!opts["--vertical"])throw Error("specify --perfect only for verified perfect data, or --vertical FILE for vertical-error subset");
if(opts["--perfect"]&&opts["--vertical"])throw Error("choose one rectification mode");
if(!["Q","H","F"].includes(opts["--unit"]))throw Error("explicit --unit Q|H|F required");
const PNG=opts["--python"]?null:(await import("pngjs")).PNG;
const pillowScript=`from PIL import Image
import sys, struct
with Image.open(sys.argv[1]) as im:
    if im.format != 'PNG': raise ValueError('expected PNG')
    if im.mode not in ('1','L','LA','P','RGB','RGBA'): raise ValueError('unsupported PNG mode '+im.mode)
    im = im.convert('RGBA')
    sys.stdout.buffer.write(struct.pack('<II', *im.size) + im.tobytes())
`;
function decode(file){
 const full=join(root,file);
 if(PNG)return PNG.sync.read(readFileSync(full));
 const r=spawnSync(opts["--python"],["-c",pillowScript,full],{maxBuffer:256*1024*1024});
 if(r.error||r.status!==0)throw Error(`PNG decode failed: ${full}: ${r.error??r.stderr.toString()}`);
 if(r.stdout.length<8)throw Error("truncated PNG decode");
 const width=r.stdout.readUInt32LE(0),height=r.stdout.readUInt32LE(4),data=r.stdout.subarray(8);
 if(!width||!height||data.length!==width*height*4)throw Error("invalid decoded PNG size");
 return {width,height,data};
}
function image(file,mask=false){const p=decode(file);const data=new Float64Array(p.width*p.height);for(let i=0;i<data.length;i++){const k=4*i;if(p.data[k+3]!==255)throw Error("transparent pixel in "+file);data[i]=mask?p.data[k]:(.299*p.data[k]+.587*p.data[k+1]+.114*p.data[k+2])/255;if(mask&&!(p.data[k]===p.data[k+1]&&p.data[k]===p.data[k+2]))throw Error("mask not grayscale")}return {w:p.width,h:p.height,data}}
const left=image("im0.png"),right=image("im1.png"),gt=pfm(readFileSync(join(root,opts["--gt"]??"disp0GT.pfm"))),mask=image(opts["--mask"]??"mask0nocc.png",true);
const calib=Object.fromEntries(readFileSync(join(root,"calib.txt"),"utf8").split(/\r?\n/).filter(l=>l.includes("=")).map(l=>{const i=l.indexOf("=");return [l.slice(0,i).trim(),l.slice(i+1).trim()]}));
if(Number(calib.width)!==left.w||Number(calib.height)!==left.h)throw Error("calibration/image dimension mismatch");
const vertical=opts["--vertical"]?pfm(readFileSync(join(root,opts["--vertical"]))):null,maxY=Number(opts["--max-y"]??.05);
const result=evaluate({left,right,gt,mask,vertical,perfect:!!opts["--perfect"],maxY,ndisp:Number(calib.ndisp),radius:Number(opts["--radius"]??2),stride:Number(opts["--stride"]??4),track:opts["--track"]??"frozen",unit:opts["--unit"],maxOffset:Number(opts["--max-offset"]??.5)});
const report={scene:root,scene_id:opts["--scene-id"]??null,decoder:PNG?"pngjs":"pillow",rectification:vertical?"vertical-GT scoring subset":"caller-verified perfect",maxY:vertical?maxY:null,gt:opts["--gt"]??"disp0GT.pfm",mask:opts["--mask"]??"mask0nocc.png",...result};
const out=JSON.stringify(report,null,2)+"\n";if(opts["--output"])writeFileSync(opts["--output"],out);else console.log(out);
