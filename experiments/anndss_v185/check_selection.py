"""Independent exhaustive check of ANNDSS's two-axis selection rule.
No MATLAB, trained model, or image inference executed. Boolean predicates
represent the directional threshold AND gradient guards in ANNDSS.m.
"""
import itertools
import json
from pathlib import Path


def published_rule(x, y):
    ix = next((i for i, ok in enumerate(x) if ok), None)
    iy = next((i for i, ok in enumerate(y) if ok), None)
    return len(x)-1 if ix is None or iy is None else max(ix, iy)


def joint_first(x, y):
    return next((i for i, (a, b) in enumerate(zip(x, y)) if a and b), None)


def monotone(x):
    return all(not a or b for a,b in zip(x,x[1:]))


def main():
    report = []
    for n in range(1,7):
        counts = dict(n=n,total=0,joint_exists=0,joint_exists_wrong=0,no_joint=0,monotone_both=0,monotone_joint_wrong=0)
        for values in itertools.product((False,True),repeat=2*n):
            x,y=values[:n],values[n:]
            p,j=published_rule(x,y),joint_first(x,y)
            counts['total']+=1
            assert 0<=p<n
            if j is None:
                counts['no_joint']+=1
                assert not(x[p] and y[p])
            else:
                counts['joint_exists']+=1
                assert p<=j
                assert (p==j)==(x[p] and y[p])
                counts['joint_exists_wrong']+=p!=j
            if monotone(x) and monotone(y):
                counts['monotone_both']+=1
                counts['monotone_joint_wrong']+=j is not None and p!=j
                assert j is None or p==j
        report.append(counts)
    # widths 11,13,15; directional predicted errors (illustrative, not ANN outputs)
    sx=[.009,.013,.008]; sy=[.015,.009,.007]; threshold=.01
    x=[v<threshold for v in sx]; y=[v<threshold for v in sy]
    assert published_rule(x,y)==1 and joint_first(x,y)==2
    # If one axis never qualifies, fallback is still a width, not a certificate.
    assert published_rule([False]*3,[True]*3)==2 and joint_first([False]*3,[True]*3) is None
    result=dict(scope=__doc__,per_length=report,totals={k:sum(r[k] for r in report) for k in report[0] if k!='n'},example=dict(widths=[11,13,15],x=sx,y=sy,threshold=threshold,public=13,joint=15))
    out=Path(__file__).with_name('check_selection.json')
    with out.open('x') as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
