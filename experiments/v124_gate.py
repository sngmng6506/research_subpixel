"""Prospective gate helpers; no real validation data supplied in v12.4.
Deterministic label bounds conditional on calibration; iid block sampling is an
external design assumption, not established by unique IDs or this program.
"""
import json, hashlib, math, sys
from pathlib import Path
from scipy.stats import beta

TAU_UM = .1
TAU_PX = .05
EXPECTED = '4016c3ca538aaf846ec3eb95034af9c454e820aecdbd66f2e5c58390de09b14b'

def pair_audit(path):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!=EXPECTED: raise ValueError('v117 report hash mismatch')
    rows=json.loads(b)['rows']; out=[]
    for delta in (.01,.05,.12):
        for scope in ('selected','full'):
            group=[r for r in rows if r['delta']==delta and r['scope']==scope]
            r=min(group,key=lambda r:r['kl'])
            prob=.5*math.erfc(math.sqrt(r['kl'])/2)
            out.append(dict(delta_px=delta,scope=scope,n=len(group),kl=r['kl'],lower=min(z['lower'] for z in group),witness={k:r[k] for k in ('texture','scene','A','n','kl_selected','kl_full')},risk_lower_tight=prob if delta>2*TAU_UM/8.3 else None,risk_lower_loose=prob if delta>2*TAU_PX else None))
    return out

def cp_upper(k,n,alpha=.05):
    if not (0<=k<=n) or n<0: raise ValueError('counts')
    return 1. if n==0 or k==n else float(beta.ppf(1-alpha,k+1,n-k))

def cp_lower(k,n,alpha=.05):
    if not (0<=k<=n) or n<0: raise ValueError('counts')
    return 0. if n==0 or k==0 else float(beta.ppf(alpha,k,n-k+1))

def classify(pred,label,halfwidth,tau=.1):
    if not all(map(math.isfinite,(pred,label,halfwidth,tau))) or halfwidth<0 or tau<=0: raise ValueError('invalid values')
    e=abs(pred-label); lo=max(0.,e-halfwidth); hi=e+halfwidth
    return 'success' if hi<=tau else 'failure' if lo>tau else 'indeterminate'

def gate(rows,tau=.1,alpha=.05):
    """One preregistered evaluation attempt per iid block; all units in um.
    Missing labels, invalid acquisitions and wide bounds remain in denominator.
    A missing label on an accepted trial is conservatively unresolved/failure.
    alpha/2 per criterion for simultaneous 95% approval/risk statements.
    Not a data provenance or independence certificate.
    """
    ids=[r['block_id'] for r in rows]
    if len(set(ids))!=len(ids) or any(not isinstance(i,str) or not i.strip() for i in ids): raise ValueError('one registered attempt per distinct block required')
    n=len(rows); accepted=success=failure=indeterminate=0
    for r in rows:
        if type(r['accepted']) is not bool: raise ValueError('accepted must be boolean')
        if not r['accepted']: continue
        accepted+=1
        if any(r.get(k) is None for k in ('prediction_um','label_um','label_bound_um')):
            indeterminate+=1; continue
        c=classify(r['prediction_um'],r['label_um'],r['label_bound_um'],tau)
        if c=='success': success+=1
        elif c=='failure': failure+=1
        else: indeterminate+=1
    upper=cp_upper(failure+indeterminate,accepted,alpha/2)
    lower=cp_lower(accepted,n,alpha/2)
    return dict(attempted=n,accepted=accepted,certain_success=success,certain_failure=failure,indeterminate=indeterminate,risk_upper=upper,approval_lower=lower,conditional_numeric_pass=bool(n and accepted and upper<=.01 and lower>=.90),assumption='Conditional on valid deterministic label bounds, frozen method and iid representative independent blocks; verify externally.')

def selftest():
    assert classify(.05,0.,.02)=='success'
    assert classify(.12,0.,.03)=='indeterminate'
    assert classify(.15,0.,.02)=='failure'
    assert classify(0.,0.,.1)=='success'
    assert cp_upper(0,298)>.01>=cp_upper(0,299)
    assert cp_upper(0,367,.025)>.01>=cp_upper(0,368,.025)
    def sample(n): return [dict(block_id=str(i),accepted=True,prediction_um=0.,label_um=0.,label_bound_um=.02) for i in range(n)]
    assert not gate([])['conditional_numeric_pass']
    assert not gate(sample(367))['conditional_numeric_pass']
    assert gate(sample(368))['conditional_numeric_pass']
    a=sample(368); a[0]['label_um']=None
    assert gate(a)['indeterminate']==1 and not gate(a)['conditional_numeric_pass']
    a=sample(368); a[0]['accepted']=False
    assert not gate(a)['conditional_numeric_pass']
    try: gate([sample(1)[0]]*2)
    except ValueError: pass
    else: raise AssertionError('duplicate block passed')
    a=sample(500)
    for r in a[:100]:r['accepted']=False
    assert gate(a)['risk_upper']<=.01 and not gate(a)['conditional_numeric_pass']
    return {'status':'pass','assertion_groups':13,'zero_failures_95pct_one_sided_n':299,'zero_failures_97_5pct_one_sided_n':368,'fixtures':'synthetic software tests only'}

if __name__=='__main__':
    print(json.dumps({'software_tests':selftest(),'frozen_v117_posthoc_audit':pair_audit(sys.argv[1]),'measured_gate':'NOT_RUN_NO_INDEPENDENT_DATA'},indent=2))
