"""Finite Gaussian arithmetic checks, not a physical image experiment."""
import json
from pathlib import Path
import numpy as np


def risks(vx, vb, n1, n2, n3):
    post_b = vb * n3 / (vb + n3)
    compressed = 1 / (1 / vx + 1 / (vb + n1) + 1 / n2)
    joint = 1 / (1 / vx + 1 / (post_b + n1) + 1 / n2)
    return compressed, joint


def check_case(vx, vb, n1, n2, n3):
    # Y1=r=X+B+e1; Y2=(s=X+e2,q=B+e3).
    K = np.diag([vx, vb])
    H = np.array([[1., 1.], [1., 0.], [0., 1.]])
    N = np.diag([n1, n2, n3])
    S = H @ K @ H.T + N
    cross = K @ H.T
    full = K - cross @ np.linalg.solve(S, cross.T)
    comp = K - cross[:, :2] @ np.linalg.solve(S[:2, :2], cross[:, :2].T)
    # Marginal X posterior messages invertibly encode r,s but not q.
    W = np.array([[vx / S[0, 0], 0., 0.], [0., vx / S[1, 1], 0.]])
    msg = K - cross @ W.T @ np.linalg.solve(W @ S @ W.T, W @ cross.T)
    # Joint-state posterior message precision: remove duplicate prior.
    P0 = np.linalg.inv(K)
    P1 = P0 + H[:1].T @ np.linalg.solve(N[:1, :1], H[:1])
    P2 = P0 + H[1:].T @ np.linalg.solve(N[1:, 1:], H[1:])
    restored = np.linalg.inv(P1 + P2 - P0)
    c, j = risks(vx, vb, n1, n2, n3)
    errors = [abs(c-comp[0,0]), abs(j-full[0,0]), abs(c-msg[0,0]),
              np.max(np.abs(restored-full))]
    assert np.allclose([c,j,c], [comp[0,0],full[0,0],msg[0,0]], rtol=1e-9, atol=1e-10)
    assert np.allclose(restored,full,rtol=1e-9,atol=1e-10)
    assert j < c
    assert abs(cross[0,2]) == 0
    return float(max(errors))


def main():
    rng = np.random.default_rng(174)
    errors = [check_case(*np.exp(rng.uniform(-3,3,5))) for _ in range(200)]
    c,j = risks(1,1,.25,.25,.25)
    assert np.isclose(c,5/29) and np.isclose(j,9/65)
    report = dict(seed=174, numpy=np.__version__, cases=200, assertion_statements=801,
                  max_absolute_difference=max(errors), example=dict(compressed=c,joint=j,
                  relative_mse_reduction=1-j/c), sweep=[dict(nuisance_variance=b, compressed=risks(1,b,.25,.25,.25)[0],joint=risks(1,b,.25,.25,.25)[1]) for b in [0,.1,.5,1,2,5]])
    path=Path(__file__).with_suffix('.json')
    with path.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
