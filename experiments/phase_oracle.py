"""Non-neural Fourier correction for unwrapped scalar coordinates (NumPy)."""
import numpy as np


def features(u, order, pitch=1.0):
    if order < 1 or pitch <= 0:
        raise ValueError("positive order and pitch required")
    phase = 2 * np.pi * np.asarray(u, dtype=float)[..., None] * np.arange(1, order + 1) / pitch
    return np.stack((np.cos(phase), np.sin(phase)), axis=-1).reshape(phase.shape[:-1] + (2 * order,))


def fit(u, v, delta, order, pitch=1.0, ridge=0.0, prior=None, anchor=None):
    """Return coefficients, offset (None if unanchored), rank, singular values."""
    u, v, delta = (np.asarray(z, dtype=float) for z in (u, v, delta))
    if u.ndim != 1 or u.shape != v.shape or u.shape != delta.shape or not u.size or ridge < 0 or not all(np.all(np.isfinite(z)) for z in (u, v, delta)):
        raise ValueError("finite matched nonempty 1D arrays and nonnegative ridge required")
    H = features(v, order, pitch) - features(u, order, pitch)
    r = delta - (v - u)
    sv = np.linalg.svd(H, compute_uv=False)
    tol = max(H.shape) * np.finfo(float).eps * max(1.0, sv[0])
    rank = int(np.count_nonzero(sv > tol))
    if ridge == 0:
        if rank < 2 * order:
            raise ValueError("unidentifiable coefficients: rank deficient support")
        a = np.linalg.lstsq(H, r, rcond=None)[0]
    else:
        a0 = np.zeros(2 * order) if prior is None else np.asarray(prior, dtype=float)
        if a0.shape != (2 * order,):
            raise ValueError("invalid prior shape")
        a = np.linalg.lstsq(np.vstack((H, np.sqrt(ridge) * np.eye(2 * order))), np.r_[r, np.sqrt(ridge) * a0], rcond=None)[0]
    offset = None if anchor is None else float(anchor[1] - anchor[0] - features(anchor[0], order, pitch) @ a)
    return a, offset, rank, sv


def correct(u, a, offset=None, pitch=1.0):
    if offset is None:
        raise ValueError("absolute correction requires an anchor")
    return np.asarray(u) + features(u, len(a) // 2, pitch) @ a + offset


def relative(u, v, a, pitch=1.0):
    return correct(v, a, 0., pitch) - correct(u, a, 0., pitch)


def derivative_budget(a, pitch=1.0):
    return float((2 * np.pi / pitch) * np.arange(1, len(a) // 2 + 1) @ np.linalg.norm(np.reshape(a, (-1, 2)), axis=1))


def self_test():
    # Synthetic inverse response only: x=u+c(u), not optical image simulation.
    p, M = 1., 3
    a = np.array([.018, -.012, .007, .004, -.003, .002])
    offset = .037
    u = np.linspace(-.4, .9, 64, endpoint=False)
    delta = np.full_like(u, .25)
    assert derivative_budget(a) < 1
    x = correct(u, a, offset)
    lo, hi = x + delta - .2, x + delta + .2
    for _ in range(60):
        mid = (lo + hi) / 2
        smaller = correct(mid, a, offset) < x + delta
        lo, hi = np.where(smaller, mid, lo), np.where(smaller, hi, mid)
    v = (lo + hi) / 2
    est, dc, rank, sv = fit(u, v, delta, M, anchor=(u[0], x[0]))
    err = float(np.max(np.abs(correct(u, est, dc) - x)))
    assert rank == 6 and err < 1e-12
    _, dc_none, _, _ = fit(u, v, delta, M)
    assert dc_none is None
    try:
        correct(u, est)
    except ValueError:
        pass
    else:
        raise AssertionError("unanchored output accepted")
    try:
        fit(u, u+.5, np.full_like(u,.5), M)
    except ValueError:
        pass
    else:
        raise AssertionError("blind harmonic accepted")
    _, _, blind_rank, _ = fit(u, u+.5, np.full_like(u,.5), M, ridge=.01)
    assert blind_rank == 4
    # Parseval on uniformly sampled true phase; exact quadrature for this polynomial.
    t = np.arange(4096)/4096
    e = lambda t: .1 + .03*np.sin(2*np.pi*t) + .02*np.cos(4*np.pi*t)
    loss = float(np.mean((e(t+.5)-e(t))**2))
    assert abs(loss - 2*.03**2) < 1e-14
    assert np.max(np.abs(.02*np.cos(4*np.pi*(t+.5))-.02*np.cos(4*np.pi*t))) < 1e-14
    for m in range(1, 9):
        ds = np.linspace(0, 1, 20001)
        opt = 4*np.sin(np.pi/(m+1))**2
        actual = np.min(4*np.sin(np.pi*ds[:,None]*np.arange(1,m+1))**2, axis=1)
        assert actual.max() <= opt + 1e-10
        assert abs(np.min(4*np.sin(np.pi*np.arange(1,m+1)/(m+1))**2)-opt)<1e-12
    # Bounded errors in BOTH regressors and labels; no unbiased LS claim.
    rng = np.random.default_rng(17)
    eps_u, eps_d = .001, .0005
    un, vn = u+rng.uniform(-eps_u,eps_u,u.size), v+rng.uniform(-eps_u,eps_u,v.size)
    dn = delta+rng.uniform(-eps_d,eps_d,u.size)
    an, _, nrank, ns = fit(un,vn,dn,M)
    bound = np.sqrt(u.size)*(eps_d+2*(1+derivative_budget(a))*eps_u)/ns[-1]
    ae = float(np.linalg.norm(an-a))
    assert nrank == 6 and ae <= bound
    print(f"PASS: exact recovery, anchor guard, rank deficiency, Parseval/null mode, max-min M=1..8, bounded errors")
    print(f"exact max error={err:.3e}; rank={rank}; sigma_min={sv[-1]:.6f}; blind rank={blind_rank}")
    print(f"noisy coefficient error={ae:.6f}; bound={bound:.6f}; seed=17")


if __name__ == '__main__':
    self_test()
