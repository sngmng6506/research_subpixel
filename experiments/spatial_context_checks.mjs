// Analytic risk and deterministic curved-edge aperture integration checks; no learned model.
function run(){
 const s=.6,V=s*s+1/12,c=.02,b=.12,a=.17,cols=31,sigmaPix=.005,sigmaA=Math.sqrt(cols)*sigmaPix;
 const sum=x=>x.reduce((u,v)=>u+v,0);
 const rows=[];for(const m of [0,1,2,3,4,6,8]){
  const y=Array.from({length:2*m+1},(_,i)=>i-m),n=y.length,S2=sum(y.map(j=>j*j)),S4=sum(y.map(j=>j**4)),mu=y.map(j=>a+b*j+c/2*(j*j+V));
  const bias=sum(mu)/n-a,variance=sigmaA**2/n,expected=c/2*(V+m*(m+1)/3);
  if(Math.abs(bias-expected)>1e-12)throw Error("mean identity");
  let quadratic=null;if(m){const D=n*S4-S2*S2,w=y.map(j=>(S4-S2*j*j)/D),v=sum(w.map(t=>t*t))*sigmaA**2,intercept=sum(w.map((t,i)=>t*mu[i]));if(Math.abs(intercept-a-c*V/2)>1e-12||Math.abs(sum(w)-1)>1e-12||Math.abs(sum(w.map((t,i)=>t*y[i]**2)))>1e-12)throw Error("quadratic");
   quadratic={bias:intercept-a,variance:v,rmse:Math.sqrt((intercept-a)**2+v),known_blur_corrected_rmse:Math.sqrt(v)};
  }
  rows.push({m,n,mean_bias:bias,mean_rmse:Math.sqrt(bias*bias+variance),quadratic});
 }
 // Numerical 2D image: separable Gaussian and rectangular unit aperture.
 function cdf(z){if(z===0)return .5;const a=Math.abs(z),t=1/(1+.2316419*a);const q=Math.exp(-a*a/2)/Math.sqrt(2*Math.PI)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return z>0?1-q:q}
 function primitive(t){return t*cdf(t/s)+s*Math.exp(-.5*(t/s)**2)/Math.sqrt(2*Math.PI)}
 const zs=Array.from({length:97},(_,i)=>(i-48)*s/8),weights=zs.map(z=>Math.exp(-.5*(z/s)**2)),norm=sum(weights),vertical=zs.flatMap((z,i)=>Array.from({length:32},(_,l)=>({z:z+(l+.5)/32-.5,w:weights[i]/norm/32})));
 const actualV=sum(vertical.map(z=>z.w*z.z*z.z));
 let discrepancy=0;for(let j=-8;j<=8;j++){let intensity=0;for(let i=-15;i<=15;i++)intensity+=sum(vertical.map(({z,w})=>{const g=a+b*(j-z)+c/2*(j-z)**2;return w*(primitive(i+.5-g)-primitive(i-.5-g))}));const area=15.5-intensity;discrepancy=Math.max(discrepancy,Math.abs(area-(a+b*j+c/2*(j*j+actualV))))}
 if(discrepancy>1e-8)throw Error("image check");
 // Exact ambiguity of row area statistics for two different blur variances.
 const V2=.9**2+1/12,a2=a+c*(V-V2)/2;
 const ambiguity=Math.max(...Array.from({length:17},(_,i)=>i-8).map(j=>Math.abs((a+b*j+c/2*(j*j+V))-(a2+b*j+c/2*(j*j+V2)))));
 if(ambiguity>1e-12)throw Error("ambiguity");
 return {s,V,c,b,a,cols,sigmaPix,sigmaA,rows,quadrature:{actualV,max_area_identity_discrepancy:discrepancy},area_ambiguity:{V2,a2,position_difference:Math.abs(a2-a),max_row_stat_difference:ambiguity}};
}
console.log(JSON.stringify(run(),null,2));
