// Exact finite-distribution and analytic risk checks; not optical-image performance.
function run(){
 const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
 // population PCA discards low-variance task-relevant coordinate
 const pca=[];for(const u of [-1,1])for(const v of [-1,1])pca.push({z:[10*u,.1*v],q:.03*v});
 const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
 const risk=(data,f)=>mean(data.map(r=>(r.q-f(r.z))**2));
 const pcaRisk=risk(pca,z=>0),linearRisk=risk(pca,z=>.3*z[1]);
 // nonlinear interaction invisible to every affine predictor
 const data=[];for(const u of [-1,1])for(const v of [-1,1])data.push({z:[u,v],q:.03*u*v});
 const cov=[0,1].map(i=>mean(data.map(r=>r.q*r.z[i])));
 const interaction={linear:risk(data,z=>0),quadratic:risk(data,z=>.03*z[0]*z[1]),cross_covariance:cov};
 // train/test sign reversal with identical unlabeled residual distribution
 const shifted=data.map(r=>({...r,q:-r.q}));
 const shift={no_correction:risk(shifted,z=>0),learned:risk(shifted,z=>.03*z[0]*z[1])};
 if(Math.abs(pcaRisk-.0009)>1e-15||linearRisk>1e-15||interaction.quadratic>1e-15||cov.some(v=>Math.abs(v)>1e-15)||Math.abs(shift.learned-.0036)>1e-15)throw Error("identity check");
 // analytic linear Gaussian model; scalar residual signal u, independent N noise
 const v0=.002**2, rho=.03, sd=.01, gain=rho**2/(rho**2+sd**2);
 const base=v0+rho**2, optimal=v0+rho**2*sd**2/(rho**2+sd**2);
 return {pca:{variance:[100,.01],discarded_task_risk:pcaRisk,full_linear_risk:linearRisk},interaction,shift,gaussian:{v0,rho,sd,gain,base,optimal}};
}
console.log(JSON.stringify(run(),null,2));
