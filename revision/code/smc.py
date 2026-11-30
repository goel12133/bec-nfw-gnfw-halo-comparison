"""Adaptive tempered sequential Monte Carlo (SMC) for evidence + posterior.

Particles live in the unit hypercube (the prior is uniform there); the target
at inverse temperature beta is L(theta(u))^beta.  The temperature ladder is
chosen so that the effective sample size after each reweighting step is a
fixed fraction of N; particles are resampled and moved with random-walk
Metropolis steps tuned to the current particle covariance.
ln Z = sum over stages of ln mean exp[(beta_new - beta_old) ln L].
"""
import numpy as np
from scipy.special import logsumexp


def _ess(lw):
    lw = lw - lw.max()
    w = np.exp(lw)
    return w.sum() ** 2 / np.sum(w * w)


def smc(loglike_u, ndim, rng, n=2000, ess_frac=0.5, min_moves=4.0, max_steps=60,
        gauss=None, lo=None, hi=None):
    """loglike_u: function (N, ndim) coordinate array -> (N,) log-likelihoods.

    Coordinates are uniform on [0,1] by default.  Dimensions flagged in the
    boolean array `gauss` instead carry a standard-normal prior (optionally
    truncated to [lo, hi]); their prior density enters the Metropolis ratio.
    """
    if gauss is None:
        gauss = np.zeros(ndim, bool)
    lo = np.where(gauss, -np.inf, 0.0) if lo is None else np.asarray(lo, float)
    hi = np.where(gauss, np.inf, 1.0) if hi is None else np.asarray(hi, float)
    U = rng.random((n, ndim))
    for j in np.where(gauss)[0]:
        from scipy.special import ndtr, ndtri
        a, b = ndtr(lo[j]), ndtr(hi[j])
        U[:, j] = ndtri(a + U[:, j] * (b - a))
    lpr = lambda Y: -0.5 * np.sum(Y[:, gauss] ** 2, axis=1)
    ll = loglike_u(U)
    lp = lpr(U)
    beta, lnz, nstage, ncall = 0.0, 0.0, 0, n
    scale = 2.38 / np.sqrt(ndim)
    while beta < 1.0:
        # next temperature by bisection on the ESS
        if _ess((1.0 - beta) * ll) >= ess_frac * n:
            new = 1.0
        else:
            b0, b1 = beta, 1.0
            for _ in range(60):
                mid = 0.5 * (b0 + b1)
                if _ess((mid - beta) * ll) < ess_frac * n:
                    b1 = mid
                else:
                    b0 = mid
            new = b1
        lw = (new - beta) * ll
        lnz += logsumexp(lw) - np.log(n)
        w = np.exp(lw - lw.max()); w /= w.sum()
        mean = w @ U
        cov = (U - mean).T @ ((U - mean) * w[:, None])
        cov += 1e-12 * np.eye(ndim) * max(np.trace(cov) / ndim, 1e-12)
        # systematic resampling
        pos = (rng.random() + np.arange(n)) / n
        idx = np.minimum(np.searchsorted(np.cumsum(w), pos), n - 1)
        U, ll, lp = U[idx], ll[idx], lp[idx]
        beta = new
        nstage += 1
        # random-walk Metropolis moves
        Lc = np.linalg.cholesky(cov)
        nacc = np.zeros(n)
        for step in range(max_steps):
            prop = U + scale * rng.standard_normal((n, ndim)) @ Lc.T
            inside = np.all((prop > lo) & (prop < hi), axis=1)
            llp = np.full(n, -np.inf)
            lpp = lpr(prop)
            if inside.any():
                llp[inside] = loglike_u(prop[inside])
                ncall += int(inside.sum())
            acc = np.log(rng.random(n)) < beta * (llp - ll) + lpp - lp
            U[acc], ll[acc], lp[acc] = prop[acc], llp[acc], lpp[acc]
            nacc += acc
            rate = acc.mean()
            scale *= np.exp(0.5 * (rate - 0.25))        # aim at ~25% acceptance
            scale = min(max(scale, 1e-4), 3.0)
            if step >= 4 and nacc.mean() >= min_moves:
                break
    return dict(lnz=float(lnz), U=U, ll=ll, nstage=nstage, ncall=ncall)
