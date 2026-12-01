// Cross-report Stage B audit. No registration or physical certification.
import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
const C=['1000','200','50'].flatMap(e=>['x1','x2','x4','x8'].map(a=>e+'/'+a)), K=[1,2,4,8,16,23], Q=Array.from({length:22},(_,i)=>2*i+2);
const specs=[
 ['B_comparator_development',['parabola','linear','cubic','fourier128']],
 ['B_spectrum_comparator',['parabola','linear_exact','parabola_spectrum','linear_spectrum']],
 ['B_symmetric_comparator',['one_sided','midpoint','gaussian_one_sided','gaussian_midpoint']]
];
const check=(ok,msg)=>{if(!ok)throw Error(msg)}, eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b), near=(a,b)=>Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<=1e-9*(1+Math.abs(b));
function schedule(){const a=[45],odd=Array.from({length:23},(_,i)=>2*i+1);while(a.length<23){const d=i=>Math.min(...[0,...a].map(j=>Math.abs(i-j)));a.push(odd.filter(i=>!a.includes(i)).sort((i,j)=>d(j)-d(i)||i-j)[0])}return a}
function keys(o,k){return o&&eq(Object.keys(o).sort(),[...k].sort())}
function audit(base,reports){
 check(keys(base.conditions,C),'Stage A conditions');check(reports.length===3,'three reports required');
 const rows=[], order=schedule();
 for(const [i,[stage,methods]] of specs.entries()){
 const r=reports[i];check(r.stage===stage&&keys(r.conditions,C),'stage or condition mismatch');
 if(i===0)check(r.tau_um===.1&&r.upsample===128&&r.original_source_sha256===base.source_sha256,'Fourier protocol/source mismatch');
 else check(eq(r.methods,methods)&&r.source_sha256?.['dic_budget.py']===base.source_sha256&&r.source_sha256?.['dic_fourier_baseline.py']===reports[0].source_sha256,'shared source mismatch');
 if(i===2)check(r.grid_step_px===1/128&&r.gaussian_sigma_px===.8,'symmetric protocol mismatch');
 for(const c of C){const a=base.conditions[c],v=r.conditions[c];
 check(a.reference_um?.length===46&&a.reference_um.every(Number.isFinite)&&a.reference_um[0]===0&&eq(v.reference_um,a.reference_um),'label mismatch '+c);
 check(a.estimates_px?.length===46&&a.estimates_px.every(x=>x.length===3&&x.every(Number.isFinite)),'Stage A estimate shape');
 check(v.estimates_px?.length===46&&v.estimates_px.every(x=>x.length===4&&x.every(Number.isFinite))&&v.estimates_px[0].every(x=>x===0),'estimate shape '+c);
 if(i===0)check(eq(v.methods,methods)&&v.estimates_px.every((x,j)=>x.slice(0,3).every((z,m)=>near(z,a.estimates_px[j][m]))),'Fourier repeated Stage A mismatch');
 if(i===1){check(v.inverse_used_patch_counts?.length===45&&v.inverse_used_patch_counts.every(x=>x.length===2&&x.every(n=>Number.isInteger(n)&&n>=0&&n<=9)),'inverse counts');check(v.nyquist_power_fractions?.length===9&&v.nyquist_power_fractions.every(n=>Number.isFinite(n)&&n>=0&&n<=1),'Nyquist fractions')}
 check(keys(v.budget,methods),'method budget mismatch');
 for(const [m,method] of methods.entries()){check(keys(v.budget[method],K.map(String)),'budget grid mismatch');
 for(const k of K){const b=v.budget[method][k];check(eq(b.ids,order.slice(0,k))&&eq(b.test_ids,Q)&&keys(b.policies,['scale','joint']),'label split mismatch');
 for(const policy of ['scale','joint']){const p=b.policies[policy], beta=p.coefficients;check(beta?.length===3&&beta.every(Number.isFinite),'coefficients');if(policy==='scale')check(beta[1]===0&&beta[2]===0,'scale policy');
 const errors=Q.map(j=>{const u=v.estimates_px[j][m];return Math.abs(beta[0]*u+beta[1]*Math.sin(2*Math.PI*u)+beta[2]*(Math.cos(2*Math.PI*u)-1)-a.reference_um[j])});
 const mae=errors.reduce((s,e)=>s+e,0)/Q.length,max=Math.max(...errors),within=errors.filter(e=>e<=.1).length/Q.length;
 check(near(p.mae_um,mae)&&near(p.max_um,max)&&near(p.within_tau,within)&&p.pass_all===(within===1),'metric mismatch '+stage+'/'+c+'/'+method+'/'+k+'/'+policy);
 rows.push({stage,condition:c,method,k,policy,mae_um:mae,max_um:max,within_tau:within,pass_all:within===1});
 }}}}}
 return {schema:1,purpose:'cross_report_arithmetic_audit',physical_validity_verified:false,fit_optimality_verified:false,rows};
}
function selfTest(){
 const y=Array.from({length:46},(_,i)=>i/8),u=y.map(x=>x/8),h='fixture';const base={source_sha256:h,conditions:Object.fromEntries(C.map(c=>[c,{reference_um:y,estimates_px:u.map(x=>[x,x,x])}]))};
 const reports=specs.map(([stage,methods],i)=>({stage,methods,tau_um:.1,upsample:128,grid_step_px:1/128,gaussian_sigma_px:.8,original_source_sha256:h,source_sha256:i===0?'fourier':{'dic_budget.py':h,'dic_fourier_baseline.py':'fourier'},conditions:Object.fromEntries(C.map(c=>[c,{methods,reference_um:y,estimates_px:u.map(x=>[x,x,x,x]),inverse_used_patch_counts:Array.from({length:45},()=>[9,9]),nyquist_power_fractions:Array(9).fill(0),budget:Object.fromEntries(methods.map(m=>[m,Object.fromEntries(K.map(k=>[k,{ids:schedule().slice(0,k),test_ids:Q,policies:Object.fromEntries(['scale','joint'].map(p=>[p,{coefficients:[8,0,0],mae_um:0,max_um:0,within_tau:1,pass_all:true}]))}]))]))}]))}));
 assert.equal(audit(base,reports).rows.length,1728);
 for(const mutate of [r=>r[0].conditions[C[0]].reference_um[1]+=1,r=>r[0].conditions[C[0]].estimates_px[1][0]+=1,r=>r[1].conditions[C[0]].inverse_used_patch_counts[0][0]=10,r=>r[2].conditions[C[0]].budget.one_sided[1].policies.scale.mae_um=1,r=>r[2].conditions[C[0]].budget.midpoint[1].ids=[1],r=>delete r[1].conditions[C[0]],r=>r[2].source_sha256['dic_budget.py']='wrong']){
 const copy=JSON.parse(JSON.stringify(reports));mutate(copy);assert.throws(()=>audit(base,copy))}
 return {checks:8,synthetic_report_only:true};
}
const args=process.argv.slice(2);
if(args[0]==='--self-test')console.log(JSON.stringify(selfTest()));
else {check(args.length===5,'usage: node dic_stage_b_audit.mjs budget.json fourier.json spectrum.json symmetric.json new-audit.json');const files=args.slice(0,4).map(p=>readFileSync(p));const [base,...reports]=files.map(b=>JSON.parse(b));const out=audit(base,reports);out.input_sha256=files.map(b=>createHash('sha256').update(b).digest('hex'));writeFileSync(args[4],JSON.stringify(out,null,2)+'\n',{flag:'wx'})}
