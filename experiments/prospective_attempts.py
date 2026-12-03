"""Check frozen attempt roster before calling the unchanged v12.4 gate.
This verifies accounting, not independence, metrology or preregistration timing.
"""
import argparse
import hashlib
import json
import math
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from v124_gate import gate


def unique_ids(ids):
    if not isinstance(ids, list) or not ids or any(type(i) is not str or not i.strip() for i in ids):
        raise ValueError('nonempty list of nonblank block IDs required')
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate block IDs')
    return set(ids)


def evaluate(plan_bytes, expected_sha256, rows):
    digest = hashlib.sha256(plan_bytes).hexdigest()
    if digest != expected_sha256:
        raise ValueError('registered plan hash mismatch')
    planned = unique_ids(json.loads(plan_bytes))
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError('results must be a list of objects')
    actual = unique_ids([r.get('block_id') for r in rows])
    if actual != planned:
        raise ValueError(f'roster mismatch: missing={sorted(planned-actual)}, unexpected={sorted(actual-planned)}')
    exact_rows = []
    for r in rows:
        exact = dict(r)
        if type(r.get('accepted')) is not bool:
            raise ValueError('accepted must be boolean')
        if not r['accepted'] and (type(r.get('reason')) is not str or not r['reason'].strip()):
            raise ValueError('rejected or unavailable attempt needs a reason')
        for key in ('prediction_um', 'label_um', 'label_bound_um'):
            v = r.get(key)
            if v is not None:
                if type(v) not in (int, float, Decimal):
                    raise ValueError(f'invalid {key}')
                try:
                    if not math.isfinite(v):
                        raise ValueError(f'invalid {key}')
                    # CLI decimals are exact; API floats use their shortest decimal spelling.
                    exact[key] = Fraction(str(v))
                except (OverflowError, ValueError) as exc:
                    raise ValueError(f'invalid {key}') from exc
        if exact.get('label_bound_um') is not None and exact['label_bound_um'] < 0:
            raise ValueError('negative label bound')
        exact_rows.append(exact)
    return {'plan_sha256': digest, 'roster_complete': True,
            'conditional_gate': gate(exact_rows, tau=Fraction(1, 10)),
            'label_arithmetic': 'exact decimal rational; API floats interpreted via str',
            'warning': 'Accounting only; confirm frozen method, actual registration timing, iid blocks and valid label bounds externally.'}


def selftest():
    ids = [str(i) for i in range(368)]
    plan = json.dumps(ids).encode()
    digest = hashlib.sha256(plan).hexdigest()
    rows = [dict(block_id=i, accepted=True, prediction_um=0., label_um=0., label_bound_um=.02) for i in ids]
    assert evaluate(plan, digest, rows)['conditional_gate']['conditional_numeric_pass']
    def rejected(p, d, rs):
        try:
            evaluate(p, d, rs)
        except ValueError:
            return
        raise AssertionError('invalid input accepted')
    rejected(plan, digest, rows[:-1])
    rejected(plan, digest, rows+[dict(block_id='extra', accepted=False, reason='invalid acquisition')])
    rejected(plan, digest, rows+[rows[0]])
    rejected(plan, '0'*64, rows)
    dup = json.dumps(ids+[ids[0]]).encode()
    rejected(dup, hashlib.sha256(dup).hexdigest(), rows)
    rejected(plan, digest, [dict(rows[0], accepted=False)]+rows[1:])
    rejected(plan, digest, [dict(rows[0], label_um=True)]+rows[1:])
    rejected(plan, digest, [dict(rows[0], label_bound_um=-1.)]+rows[1:])
    missing = evaluate(plan, digest, [dict(rows[0], label_um=None)]+rows[1:])['conditional_gate']
    assert missing['indeterminate']==1 and not missing['conditional_numeric_pass']
    failed = evaluate(plan, digest, [dict(rows[0], accepted=False, reason='acquisition failed')]+rows[1:])['conditional_gate']
    assert failed['attempted']==368 and failed['accepted']==367 and not failed['conditional_numeric_pass']
    # Verify exact closed success boundary and strict failure boundary.
    def boundary(pred, label, bound, expected):
        row = dict(rows[0], prediction_um=pred, label_um=label, label_bound_um=bound)
        result = evaluate(plan, digest, [row]+rows[1:])['conditional_gate']
        assert result[expected] == (368 if expected == 'certain_success' else 1)
        assert result['conditional_numeric_pass'] == (expected == 'certain_success')
    boundary(.1, 0, 1e-20, 'indeterminate')
    boundary(.08, 0, .02, 'certain_success')
    boundary(.12, 0, .02, 'indeterminate')
    boundary(Decimal('0.12000000000000000001'), 0, .02, 'certain_failure')
    boundary(Decimal('10000000000000000.11'), 10000000000000000, 0, 'certain_failure')
    boundary(-.1, 0, 0, 'certain_success')
    parsed = json.loads('[0.10000000000000000001]', parse_float=Decimal)[0]
    boundary(parsed, 0, 0, 'certain_failure')
    return {'software_checks': 18, 'status': 'PASS', 'real_data': 'NOT_RUN'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--plan', type=Path)
    p.add_argument('--plan-sha256')
    p.add_argument('--results', type=Path)
    a = p.parse_args()
    if a.self_test:
        print(json.dumps(selftest(), indent=2))
    elif a.plan and a.plan_sha256 and a.results:
        print(json.dumps(evaluate(a.plan.read_bytes(), a.plan_sha256, json.loads(a.results.read_text(), parse_float=Decimal)), indent=2))
    else:
        p.error('provide --self-test or --plan, --plan-sha256 and --results')
