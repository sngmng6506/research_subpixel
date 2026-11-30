// Aggregate explicit physical-scene groups; variants pooled within each group.
function aggregate(reports){
 const names=["integer","parabola","equiangular","feature"],sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>a.length?sum(a)/a.length:null;
 if(!reports.length)throw Error("no reports");
 const keys=["schema","track","unit","radius","stride","maxOffset","rectification","maxY"],p=reports[0],seen=new Set();
 for(const r of reports){if(r.schema!==2||typeof r.scene_id!=="string"||!r.scene_id.trim()||typeof r.scene!=="string"||seen.has(r.scene)||keys.some(k=>r[k]!==p[k]))throw Error("incompatible or duplicate reports; explicit scene_id required");seen.add(r.scene);
 for(const s of ["all","inliers"])for(const n of names){const v=r[s][n];if(v.n!==r[s].integer.n||v.phase.length!==10||sum(v.phase.map(b=>b.n))!==v.n)throw Error("unmatched method samples")}}
 const groups=[...new Set(reports.map(r=>r.scene_id))].sort().map(id=>({id,items:reports.filter(r=>r.scene_id===id)}));
 function pool(rows){const n=sum(rows.map(v=>v.n)),weighted=f=>n?sum(rows.filter(v=>v.n).map(v=>v.n*f(v)))/n:null;
 return {n,mae:weighted(v=>v.mae),rmse:n?Math.sqrt(weighted(v=>v.rmse**2)):null,fallback:sum(rows.map(v=>v.fallback)),improved:sum(rows.map(v=>v.improved)),degraded:sum(rows.map(v=>v.degraded)),bad:Object.fromEntries([.1,.25,.5].map(t=>[t,weighted(v=>v.bad[t])])),phase:Array.from({length:10},(_,i)=>{const q=rows.map(v=>v.phase[i]),n=sum(q.map(b=>b.n));return {n,bias:n?sum(q.filter(b=>b.n).map(b=>b.n*b.bias))/n:null}})}}
 const result={};for(const subset of ["all","inliers"]){
 const scenes=groups.map(g=>({scene_id:g.id,metrics:Object.fromEntries(names.map(n=>[n,pool(g.items.map(r=>r[subset][n]))]))}));
 const valid=scenes.filter(s=>s.metrics.integer.n>0);
 result[subset]={scenes,nonempty_scene_count:valid.length,pooled:Object.fromEntries(names.map(n=>[n,pool(reports.map(r=>r[subset][n]))])),macro:Object.fromEntries(names.map(n=>[n,{mae:mean(valid.map(s=>s.metrics[n].mae)),rmse:valid.length?Math.sqrt(mean(valid.map(s=>s.metrics[n].rmse**2))):null,paired_mae_delta:mean(valid.map(s=>s.metrics[n].mae-s.metrics.integer.mae))}]))};
 }
 const eligible=sum(reports.map(r=>r.counts.eligible)),available=sum(reports.map(r=>r.all.integer.n));
 return {schema:2,settings:Object.fromEntries(keys.map(k=>[k,p[k]])),reports:reports.length,physical_scenes:groups.length,eligible,available,coverage:eligible?available/eligible:null,...result};
}
export {aggregate};
