// Exposure-held-out evaluation of dic_budget.py report; no real-data results until input is supplied.
function core(){
 const exposures=["1000","200","50"],averages=["x1","x2","x4","x8"],methods=["parabola","linear","cubic"],budgets=[1,2,4,8,16,23],odd=Array.from({length:23},(_,i)=>2*i+1),even=Array.from({length:22},(_,i)=>2*i+2),lambda=.1,tau=.1;
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),phase=u=>[Math.sin(2*Math.PI*u),Math.cos(2*Math.PI*u)-1],keys=exposures.flatMap(e=>averages.map(a=>e+"/"+a));
 function schedule(){let chosen=[45];while(chosen.length<23){let next=odd.filter(i=>!chosen.includes(i)).sort((a,b)=>Math.min(...[0,...chosen].map(j=>Math.abs(b-j)))-Math.min(...[0,...chosen].map(j=>Math.abs(a-j)))||a-b)[0];chosen.push(next)}return chosen}
 function samples(r,m,ids){return ids.map(i=>({u:r.estimates_px[i][m],y:r.reference_um[i]}))}
 function fit(groups,prior=[0,0],fixed=false){
  const residual=[];for(const g of groups){const x=g.map(r=>r.u),y=g.map(r=>r.y),H=[0,1].map(j=>x.map(u=>phase(u)[j])),den=dot(x,x);if(den<=1e-12)throw Error("unobservable scale");const proj=z=>{const c=dot(x,z)/den;return z.map((v,i)=>v-c*x[i])};const yp=proj(y),hp=H.map(proj);residual.push({yp,hp,x,y,H,den})}
  let beta=prior.slice();if(!fixed){let A=lambda,B=0,C=lambda,p=lambda*prior[0],q=lambda*prior[1];for(const {yp,hp:[h,j]} of residual){A+=dot(h,h);B+=dot(h,j);C+=dot(j,j);p+=dot(h,yp);q+=dot(j,yp)}const det=A*C-B*B;beta=[(C*p-B*q)/det,(A*q-B*p)/det]}
  return {beta,slopes:residual.map(({x,y,H,den})=>dot(x,y.map((v,i)=>v-beta[0]*H[0][i]-beta[1]*H[1][i]))/den)};
 }
 function metrics(model,test){const es=test.map(({u,y})=>Math.abs(model.slopes[0]*u+dot(phase(u),model.beta)-y));return {n:es.length,mae_um:es.reduce((a,b)=>a+b,0)/es.length,max_um:Math.max(...es),within_tau:es.filter(e=>e<=tau).length/es.length,pass_all:es.every(e=>e<=tau)}}
 function run(input){const data=input.conditions;if(!data||Object.keys(data).length!==12||keys.some(k=>!data[k]))throw Error("expected exactly twelve conditions");for(const k of keys){const r=data[k];if(r.reference_um.length!==46||r.estimates_px.length!==46||!r.reference_um.every(Number.isFinite)||r.estimates_px.some(x=>x.length!==3||!x.every(Number.isFinite))||Math.abs(r.reference_um[0])>1e-12||r.estimates_px[0].some(v=>Math.abs(v)>1e-12))throw Error("invalid sequence "+k)}
 const order=schedule(),rows=[];
 for(let m=0;m<3;m++)for(const e of exposures){const src=keys.filter(k=>!k.startsWith(e+"/")),groups=src.map(k=>samples(data[k],m,odd)),source=fit(groups),pooled=fit([groups.flat()]);
 for(const k of keys.filter(k=>k.startsWith(e+"/"))){const test=samples(data[k],m,even),zero={model:pooled,metrics:metrics(pooled,test),source_label_uses:184,target_labels:0};
 const results={};for(const n of budgets){const ids=order.slice(0,n),g=[samples(data[k],m,ids)],models={scale:fit(g,[0,0],true),joint:fit(g),fixed_source_phase:fit(g,source.beta,true),adaptive_source_phase:fit(g,source.beta)};
 results[n]={ids,policies:Object.fromEntries(Object.entries(models).map(([p,model])=>[p,{model,metrics:metrics(model,test),target_labels:n,source_label_uses:p.includes("source")?184:0}]))}}
 rows.push({method:methods[m],condition:k,source_conditions:src,source_phase:source.beta,zero,results})}}
 const summaries={};for(const m of methods){const rs=rows.filter(r=>r.method===m);summaries[m]={};for(const p of ["scale","joint","fixed_source_phase","adaptive_source_phase"]){summaries[m][p]={by_budget:Object.fromEntries(budgets.map(n=>[n,{passing_conditions:rs.filter(r=>r.results[n].policies[p].metrics.pass_all).length,conditions:rs.length}])),minimum_tested_budget:rs.map(r=>({condition:r.condition,budget:budgets.find(n=>r.results[n].policies[p].metrics.pass_all)??null}))}}}
 return {schema:1,tau_um:tau,lambda,order,rows,summaries}}
 function checks(){let n=0;const assert=x=>{if(!x)throw Error("test "+n);n++};const fixture={conditions:Object.fromEntries(keys.map((k,i)=>[k,{reference_um:Array.from({length:46},(_,j)=>8.2*j/45),estimates_px:Array.from({length:46},(_,j)=>[j/45,j/45,j/45])}]))};const out=run(fixture);
 assert(out.rows.length===36);assert(new Set(out.order).size===23&&out.order.every(i=>i%2===1));assert(out.rows.every(r=>r.source_conditions.length===8&&r.source_conditions.every(k=>k.split("/")[0]!==r.condition.split("/")[0])));
 assert(out.rows.every(r=>budgets.every(n=>r.results[n].policies.scale.metrics.max_um<1e-10)));
 assert(out.rows.every(r=>budgets.every(n=>r.results[n].ids.length===n&&r.results[n].ids.every(i=>i%2===1))));
 const changed=JSON.parse(JSON.stringify(fixture));for(const k of keys)for(const i of even)changed.conditions[k].reference_um[i]+=100;const c=run(changed);
 assert(out.rows.every((r,i)=>JSON.stringify(r.source_phase)===JSON.stringify(c.rows[i].source_phase)&&budgets.every(n=>Object.keys(r.results[n].policies).every(p=>JSON.stringify(r.results[n].policies[p].model)===JSON.stringify(c.rows[i].results[n].policies[p].model)))));
 const held=JSON.parse(JSON.stringify(fixture));for(const k of keys.filter(k=>k.startsWith("1000/")))for(const i of odd)held.conditions[k].reference_um[i]+=1;const h=run(held);
 assert(out.rows.every((r,i)=>!r.condition.startsWith("1000/")||JSON.stringify(r.source_phase)===JSON.stringify(h.rows[i].source_phase)));
 return {checks:n,synthetic_only:true,scope:"algebra, splits, label isolation; no DIC performance"};
 }
 return {run,checks};
}
import {readFileSync,writeFileSync} from "node:fs";
const {run,checks}=core();
const args=process.argv.slice(2);
if(args[0]==="--self-test")console.log(JSON.stringify(checks(),null,2));
else {if(args.length!==2)throw Error("usage: node experiments/dic_transfer.mjs input.json output.json");const r=run(JSON.parse(readFileSync(args[0],"utf8")));writeFileSync(args[1],JSON.stringify(r,null,2)+"\n",{flag:"wx"});}
