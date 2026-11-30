// Deterministic ideal edge / Gaussian line-spread sanity checks. Not a camera benchmark.
function run(){
  const sinc=x=>Math.abs(x)<1e-12?1:Math.sin(Math.PI*x)/(Math.PI*x);
  // Standard normal CDF approximation; no randomness.
  function cdf(z){if(z===0)return .5;const a=Math.abs(z),t=1/(1+.2316419*a);const q=Math.exp(-a*a/2)/Math.sqrt(2*Math.PI)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return z>0?1-q:q;}
  function integratedCDF(t,s,w){if(!w)return cdf(t/s);const primitive=u=>u*cdf(u/s)+s*Math.exp(-.5*(u/s)**2)/Math.sqrt(2*Math.PI);return (primitive(t+w/2)-primitive(t-w/2))/w;}
  function direct(x,s,w){let u=0;for(let i=-12;i<=12;i++)u+=(i+.5)*(integratedCDF(i+1-x,s,w)-integratedCDF(i-x,s,w));return u-x;}
  function series(x,s,w,M){let b=0;for(let m=1;m<=M;m++)b+=Math.exp(-2*Math.PI**2*s*s*m*m)*sinc(w*m)*Math.sin(2*Math.PI*m*x)/(Math.PI*m);return b;}
  let maxDiff=0,fullFill=0;
  const rows=[];
  for(const s of [.2,.4,.7])for(const w of [0,.5,1]){
    let amplitude=0,tail=0;
    for(let j=0;j<101;j++){const x=j/101,b=direct(x,s,w),f=series(x,s,w,40);maxDiff=Math.max(maxDiff,Math.abs(b-f));amplitude=Math.max(amplitude,Math.abs(f));tail=Math.max(tail,Math.abs(f-series(x,s,w,2)));if(w===1)fullFill=Math.max(fullFill,Math.abs(b));}
    rows.push({sigma:s,aperture:w,maxBias:amplitude,maxTwoHarmonicRemainder:tail});
  }
  if(maxDiff>2e-6||fullFill>2e-6)throw Error("numerical comparison failed");
  // Inverse-response approximation bound: c(u)=-b(x), u=x+b(x).
  let inverseGap=0;let B=0,L=0;
  for(let m=1;m<=40;m++){const a=Math.exp(-2*Math.PI**2*.2**2*m*m)*sinc(.5*m)/(Math.PI*m);B+=Math.abs(a);L+=2*Math.PI*m*Math.abs(a);}
  for(let j=0;j<101;j++){const x=j/101,b=series(x,.2,.5,40),u=x+b;inverseGap=Math.max(inverseGap,Math.abs(series(u,.2,.5,40)-b));}
  if(L>=1||inverseGap>L*B+1e-12)throw Error("inverse approximation");
  return {maxDirectSeriesDifference:maxDiff,fullFillMaxNumericalError:fullFill,inverseGap,inverseBound:L*B,rows};
}
console.log(JSON.stringify(run(), null, 2));
