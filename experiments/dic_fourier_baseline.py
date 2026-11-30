"""Separate Stage-B Fourier interpolation comparator; frozen Stage-A unchanged."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.signal import resample
from dic_budget import EXPOSURES, AVERAGES, METHODS, sequence, estimate

UPSAMPLE = 128
BUDGETS = (1, 2, 4, 8, 16, 23)


def scores(a, b):
    """Columns of b represent candidate patches, flattened in a's order."""
    a = a - a.mean()
    b = b - b.mean(axis=0)
    den = np.linalg.norm(a) * np.linalg.norm(b, axis=0)
    return np.divide(a @ b, den, out=np.full(b.shape[1], -np.inf), where=den > 1e-10)


def fourier_estimate(ref, img):
    if ref.shape != img.shape or ref.ndim != 2 or not np.isfinite(ref).all() or not np.isfinite(img).all():
        raise ValueError('invalid image pair')
    h, w = ref.shape
    if min(h, w) < 128:
        raise ValueError('insufficient fixed interior support')
    q = np.arange(-24, 24)
    integer = np.arange(-3, 4)
    delta = np.arange(-UPSAMPLE//2, UPSAMPLE//2+1)
    offsets = []
    for cy in (h//4, h//2, 3*h//4):
        strip = img[cy+q, :]
        # Whole rows, periodic Fourier extension; no windowing or label-dependent tuning.
        hi = resample(strip, w*UPSAMPLE, axis=1)
        for cx in (w//4, w//2, 3*w//4):
            cols = cx+q
            a = ref[np.ix_(cy+q, cols)].ravel()
            coarse = scores(a, strip[:, cols[:, None]+integer].reshape(-1, len(integer)))
            if not np.isfinite(coarse).any():
                raise ValueError('unobservable patch')
            d = int(integer[np.argmax(coarse)])
            # Same integer search and +/-0.5 refinement domain as original DIC baselines.
            shifts = d*UPSAMPLE + delta
            v = scores(a, hi[:, cols[:, None]*UPSAMPLE+shifts].reshape(-1, len(shifts)))
            if not np.isfinite(v).any():
                raise ValueError('unobservable Fourier patch')
            offsets.append(float(shifts[np.argmax(v)]/UPSAMPLE))
    return float(np.median(offsets))


def schedule():
    chosen = [45]
    while len(chosen) < 23:
        pool = set(range(1, 46, 2))-set(chosen)
        chosen.append(min(pool, key=lambda i: (-min(abs(i-j) for j in [0]+chosen), i)))
    return chosen


def fit(u, y, ids, harmonic):
    x = u[ids]
    if x@x <= 1e-12:
        raise ValueError('unobservable scale')
    if not harmonic:
        return np.array([x@y[ids]/(x@x), 0., 0.])
    A = design(x)
    # Same joint first-harmonic ridge, penalty .1, scale unpenalized, as v3.7.
    return np.linalg.lstsq(np.vstack([A, np.diag([0., np.sqrt(.1), np.sqrt(.1)])]), np.r_[y[ids], 0., 0., 0.], rcond=None)[0]


def design(x):
    return np.column_stack([x, np.sin(2*np.pi*x), np.cos(2*np.pi*x)-1])


def evaluate(u, y):
    u, y = np.asarray(u), np.asarray(y)
    if u.shape != (46,) or y.shape != (46,) or not np.isfinite(u).all() or not np.isfinite(y).all() or abs(u[0])+abs(y[0]) > 1e-12:
        raise ValueError('invalid sequence')
    test = np.arange(2, 46, 2)
    out = {}
    for k in BUDGETS:
        ids = schedule()[:k]
        policies = {}
        for name in ('scale', 'joint'):
            b = fit(u, y, ids, name == 'joint')
            e = np.abs(design(u[test])@b-y[test])
            policies[name] = {'coefficients':b.tolist(), 'mae_um':float(e.mean()), 'max_um':float(e.max()), 'within_tau':float((e<=.1).mean()), 'pass_all':bool((e<=.1).all())}
        out[str(k)] = {'ids':ids, 'test_ids':test.tolist(), 'policies':policies}
    return out


def self_test():
    h, w = 192, 256
    y,x = np.mgrid[:h,:w]
    # Independent analytic periodic texture, not generated using tested resampler.
    f = lambda x: .5+.16*np.sin(2*np.pi*(13*x/w+3*y/h))+.11*np.cos(2*np.pi*(27*x/w-5*y/h))+.08*np.sin(2*np.pi*(41*x/w+7*y/h))
    ref = f(x)
    shifts = [-2.375, -.37, 0., .38, 1.08, 2.25]
    err = [fourier_estimate(ref, 1.2*f(x-d)+.07)-d for d in shifts]
    assert max(map(abs,err)) <= .5/UPSAMPLE+1e-12,err
    try: fourier_estimate(np.ones_like(ref), ref)
    except ValueError: pass
    else: raise AssertionError('flat patch accepted')
    u = np.linspace(0, 1.1, 46); target = 8.23*u
    a = evaluate(u, target)
    assert all(v['policies']['scale']['max_um'] < 1e-12 for v in a.values())
    assert len(set(schedule()))==23 and set(schedule())==set(range(1,46,2))
    altered = target.copy(); altered[2::2]+=100
    b = evaluate(u, altered)
    assert all(a[k]['policies'][p]['coefficients']==b[k]['policies'][p]['coefficients'] for k in a for p in a[k]['policies'])
    return {'synthetic_only':True,'shifts_px':shifts,'errors_px':err,'grid_step_px':1/UPSAMPLE,'checks':['periodic sign/gain/offset and grid quantization','flat rejection','scale recovery','nested label schedule','held-out label isolation']}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); p.add_argument('--root',type=Path); p.add_argument('--output',type=Path); a=p.parse_args()
    if a.self_test: print(json.dumps(self_test(),indent=2)); return
    if not a.root or not a.output or a.output.exists(): p.error('root and new output path required')
    report={'stage':'B_comparator_development','tau_um':.1,'upsample':UPSAMPLE,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'original_source_sha256':hashlib.sha256(Path(__file__).with_name('dic_budget.py').read_bytes()).hexdigest(),'conditions':{}}
    for e in EXPOSURES:
        for n in AVERAGES:
            folder=a.root/e/n; image,um,px=sequence(folder); ref=image(0); rows=[np.zeros(4)]
            for i in range(1,46):
                im=image(i); rows.append(np.r_[estimate(ref,im), fourier_estimate(ref,im)])
            arr=np.vstack(rows)
            report['conditions'][e+'/'+n]={'reference_um':um.tolist(),'estimates_px':arr.tolist(),'methods':[*METHODS,'fourier128'],'budget':{k:evaluate(arr[:,i],um) for i,k in enumerate([*METHODS,'fourier128'])}}
    with a.output.open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')

if __name__=='__main__': main()
