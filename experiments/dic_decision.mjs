// Frozen v3.7 report postprocessor; no estimator modifications.
import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
const E=['1000','200','50'], M=['parabola','linear','cubic'], K=[1,2,4,8,16,23], P=['scale','joint','fixed_source_phase','adaptive_source_phase'];
const C=E.flatMap(e=>['x1','x2','x4','x8'].map(a=>e+'/'+a));
const check=(ok,msg)=>{if(!ok)throw Error(msg)}, eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
function order(){const a=[45],odd=Array.from({length:23},(_,i)=>2*i+1);while(a.length<23){const d=i=>Math.min(...[0,...a].map(j=>Math.abs(i-j)));a.push(odd.filter(i=>!a.includes(i)).sort((i,j)=>d(j)-d(i)||i-j)[0])}return a}
function metric(v){check(v?.n===22&&[v.mae_um,v.max_um,v.within_tau].every(Number.isFinite),'invalid metric');check(v.mae_um>=0&&v.max_um>=0&&v.mae_um<=v.max_um+1e-12&&v.within_tau>=0&&v.within_tau<=1,'metric range');check(Math.abs(v.within_tau*22-Math.round(v.within_tau*22))<1e-9,'invalid success count');check(typeof v.pass_all==='boolean'&&v.pass_all===(v.max_um<=.1)&&v.pass_all===(v.within_tau===1),'inconsistent success')}
function summarize(input){
 check(input?.schema===1&&input.tau_um===.1&&input.lambda===.1&&eq(input.order,order()),'protocol mismatch');
 check(Array.isArray(input.rows)&&input.rows.length===36,'expected 36 rows');const rows=new Map();
 for(const r of input.rows){const key=r.method+'|'+r.condition;
 check(M.includes(r.method)&&C.includes(r.condition)&&!rows.has(key),'unknown or duplicate row');
 check(eq(r.source_conditions,C.filter(c=>c.split('/')[0]!==r.condition.split('/')[0])),'source split mismatch');
 check(r.zero?.target_labels===0&&r.zero.source_label_uses===184,'zero budget cost');metric(r.zero.metrics);
 check(eq(Object.keys(r.results??{}).map(Number),K),'budget grid');
 for(const k of K){const cell=r.results[k];check(eq(cell.ids,input.order.slice(0,k)),'anchor mismatch');check(Object.keys(cell.policies??{}).length===P.length,'policy count');
 for(const p of P){const v=cell.policies[p];check(v?.target_labels===k&&v.source_label_uses===(p.includes('source')?184:0),'policy cost');metric(v.metrics)}}rows.set(key,r)}
 const comparisons=[];
 for(const method of M){const rs=C.map(c=>rows.get(method+'|'+c)),pass=(r,p,k)=>r.results[k].policies[p].metrics.pass_all,min=(r,p)=>K.find(k=>pass(r,p,k))??null;
 for(const [a,b] of [['joint','scale'],...P.slice(2).flatMap(p=>P.slice(0,2).map(q=>[p,q]))]){
 const budgets=K.map(k=>{const n={both_pass:0,a_only:0,b_only:0,both_fail:0};for(const r of rs){const x=pass(r,a,k),y=pass(r,b,k);n[x?(y?'both_pass':'a_only'):(y?'b_only':'both_fail')]++}return {k,intended:12,...n,net_pass_difference:(n.a_only-n.b_only)/12}});
 const minima=rs.map(r=>{const x=min(r,a),y=min(r,b);return {condition:r.condition,a:x,b:y,category:x===null?(y===null?'neither':'b_only'):(y===null?'a_only':'both'),ratio_b_over_a:x!==null&&y!==null?y/x:null}});
 comparisons.push({method,a,b,budgets,minima})}}
 return {schema:1,purpose:'descriptive_frozen_report_summary',physical_validity_verified:false,independent_setup_inference:false,comparisons};
}
function selfTest(){const o=order(),metric=p=>({n:22,mae_um:p?.02:.12,max_um:p?.05:.2,within_tau:p?1:0,pass_all:p});
 const f={schema:1,tau_um:.1,lambda:.1,order:o,rows:M.flatMap(method=>C.map((condition,i)=>({method,condition,source_conditions:C.filter(c=>c.split('/')[0]!==condition.split('/')[0]),zero:{target_labels:0,source_label_uses:184,metrics:metric(false)},results:Object.fromEntries(K.map(k=>[k,{ids:o.slice(0,k),policies:Object.fromEntries(P.map(p=>[p,{target_labels:k,source_label_uses:p.includes('source')?184:0,metrics:metric(p==='scale'?i<3:p==='joint'?i>=2&&i<5:i<4)}]))}]))})))};
 const s=summarize(f);assert.equal(s.comparisons.length,15);assert.deepEqual(s.comparisons[0].budgets[0],{k:1,intended:12,both_pass:1,a_only:2,b_only:2,both_fail:7,net_pass_difference:0});assert.equal(s.comparisons[0].minima[11].category,'neither');
 for(const mutate of [x=>x.rows.pop(),x=>x.rows[1]=x.rows[0],x=>x.rows[0].results[1].ids=[1],x=>x.rows[0].results[1].policies.scale.metrics.pass_all=false,x=>x.rows[0].source_conditions.reverse(),x=>x.rows[0].results[1].policies.scale.metrics.max_um=NaN]){const copy=JSON.parse(JSON.stringify(f));mutate(copy);assert.throws(()=>summarize(copy))}
 return {checks:9,synthetic_only:true}}
const args=process.argv.slice(2);
if(args[0]==='--self-test')console.log(JSON.stringify(selfTest()));
else {check(args.length===2,'usage: node dic_decision.mjs transfer.json new-summary.json');const raw=readFileSync(args[0]);const out=summarize(JSON.parse(raw));out.input_sha256=createHash('sha256').update(raw).digest('hex');writeFileSync(args[1],JSON.stringify(out,null,2)+'\n',{flag:'wx'})}
