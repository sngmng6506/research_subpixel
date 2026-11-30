"""Read-only DIC input audit; does not modify frozen Stage A or score accuracy."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from dic_budget import EXPOSURES, AVERAGES, sequence


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def coarse_issues(ref, img):
    """Detect cases where frozen integer ZNCC has no usable support."""
    if ref.shape != img.shape or ref.ndim != 2 or min(ref.shape) < 128:
        raise ValueError('invalid image pair')
    if not np.isfinite(ref).all() or not np.isfinite(img).all():
        raise ValueError('nonfinite image')
    h, w = ref.shape
    q = np.arange(-24, 24)
    issues = []
    for cy in (h//4, h//2, 3*h//4):
        for cx in (w//4, w//2, 3*w//4):
            a = ref[np.ix_(cy+q, cx+q)]
            if np.linalg.norm(a-a.mean()) < 1e-10:
                issues.append([cy, cx, 'flat_reference'])
                continue
            ok = False
            for d in range(-3, 4):
                b = img[np.ix_(cy+q, cx+q+d)]
                if np.linalg.norm(b-b.mean()) > 1e-10:
                    ok = True
                    break
            if not ok:
                issues.append([cy, cx, 'no_valid_coarse_target'])
    return issues


def audit_condition(folder):
    image, um, px = sequence(folder)
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix in ('.bin','.um','.px'))
    manifest = [{'name':p.name,'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]
    ref = image(0)
    failures = []
    for i in range(1,46):
        for cy,cx,reason in coarse_issues(ref,image(i)):
            failures.append({'frame':i,'cy':cy,'cx':cx,'reason':reason})
    return {'files':manifest,'reference_um_range':[float(um.min()),float(um.max())],
            'secondary_px_range':[float(px.min()),float(px.max())],
            'coarse_failures':failures,'passed':not failures}


def audit(root):
    report = {'schema':1,'purpose':'input_readiness_only','conditions':{},
              'requires_manual_review':['frame/label correspondence and sign','reference uncertainty','actual acquisition grouping']}
    for e in EXPOSURES:
        for n in AVERAGES:
            key=e+'/'+n
            try: result=audit_condition(root/e/n)
            except (OSError, ValueError) as exc: result={'passed':False,'error':str(exc)}
            report['conditions'][key]=result
    report['passed']=all(v['passed'] for v in report['conditions'].values())
    return report


def self_test():
    y,x=np.mgrid[:192,:192]
    ref=.5+.2*np.sin(.31*x+.19*y)
    assert coarse_issues(ref,ref)==[]
    assert len(coarse_issues(ref,np.ones_like(ref)*.5))==9
    assert all(v[2]=='flat_reference' for v in coarse_issues(np.ones_like(ref),ref))
    with tempfile.TemporaryDirectory() as t:
        root=Path(t); folder=root/'1000'/'x1'; folder.mkdir(parents=True)
        # Actual raw file shape and frame naming, but synthetic repeated image only.
        raw=np.tile(np.arange(1600,dtype=np.uint8),(1200,1)); raw.tofile(folder/'frame0.bin')
        for i in range(1,46): (folder/f'frame{i}.bin').hardlink_to(folder/'frame0.bin')
        for ext in ('um','px'): np.savetxt(folder/f'labels.{ext}',np.arange(1,46)*.1)
        r=audit_condition(folder); assert r['passed'] and len(r['files'])==48
        assert len({v['sha256'] for v in r['files'] if v['name'].endswith('.bin')})==1
        (folder/'frame45.bin').unlink()
        try: audit_condition(folder)
        except ValueError: pass
        else: raise AssertionError('missing frame accepted')
        (folder/'frame45.bin').write_bytes(b'bad')
        try: audit_condition(folder)
        except ValueError: pass
        else: raise AssertionError('invalid raw size accepted')
    return {'synthetic_only':True,'checks':['valid support','flat target','flat reference','raw manifest and hashes','missing frame','invalid raw size']}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path); p.add_argument('--output',type=Path); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: print(json.dumps(self_test(),indent=2)); return
    if not a.root or not a.output or a.output.exists():p.error('root and new output required')
    r=audit(a.root)
    with a.output.open('x') as f: json.dump(r,f,indent=2,allow_nan=False); f.write('\n')
    if not r['passed']: raise SystemExit(2)


if __name__=='__main__':main()
