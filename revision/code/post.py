"""Post-processing of the nested-sampling runs.

 - robust maximum likelihood (multi-start, nested-model starts) -> chi^2, BIC
 - independent evidence check by importance sampling (mixture-of-t proposal)
 - one CSV row per (galaxy, model)

usage: python post.py TAG [do_is]
"""
import sys, os, json, glob
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
import models as M

DATA = "/home/claude/data"
OUT = os.environ.get("OUT", "/home/claude/results")
TAB = M.load_table1(f"{DATA}/SPARC_Lelli2016c.mrt")
MODELS = ["nfw", "gnfw", "bec", "becrot"]
PARENT = {"gnfw": ("nfw", "alpha", 1.0), "becrot": ("bec", "omega", 0.0)}


def log_prior(p, X):
    """log prior density at parameter rows X (n, ndim)."""
    lp = np.zeros(len(X))
    for i, n in enumerate(p.names):
        x = X[:, i]
        if n in p.pri:
            lo, hi = p.pri[n]
            lp += np.where((x >= lo) & (x <= hi), -np.log(hi - lo), -np.inf)
        elif n in ("logyd", "logyb"):
            s = p.pri["ml_sig"]
            lp += -0.5 * ((x - M.ML_MEAN[n]) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi))
        else:
            from scipy.special import ndtr
            g = p.gal
            mu, sig, a, b = ((g["D"], g["eD"], 0.05 * g["D"], 5.0 * g["D"]) if n == "dist"
                             else (g["inc"], g["einc"], 5.0, 90.0))
            norm = ndtr((b - mu) / sig) - ndtr((a - mu) / sig)
            lp += np.where((x >= a) & (x <= b),
                           -0.5 * ((x - mu) / sig) ** 2 - np.log(sig * np.sqrt(2 * np.pi) * norm),
                           -np.inf)
    return lp


def is_evidence(p, post, rng, K=150, N=30000, h=0.5, nu=3.0):
    d = post.shape[1]
    cov = np.cov(post.T) + 1e-12 * np.eye(d)
    C = h * h * cov
    Lc = np.linalg.cholesky(C)
    Linv = np.linalg.inv(Lc)
    logdet = 2 * np.sum(np.log(np.diag(Lc)))
    cen = post[rng.choice(len(post), K, replace=False)]
    k = rng.integers(0, K, N)
    z = rng.standard_normal((N, d))
    g = rng.chisquare(nu, N) / nu
    X = cen[k] + (z / np.sqrt(g)[:, None]) @ Lc.T
    # mixture density
    const = gammaln((nu + d) / 2) - gammaln(nu / 2) - 0.5 * d * np.log(nu * np.pi) - 0.5 * logdet
    lq = np.empty(N)
    for a in range(0, N, 2000):
        D = (X[a:a + 2000, None, :] - cen[None, :, :]) @ Linv.T
        m2 = np.sum(D * D, axis=2)
        lq[a:a + 2000] = logsumexp(const - 0.5 * (nu + d) * np.log1p(m2 / nu), axis=1) - np.log(K)
    lp = log_prior(p, X)
    ok = np.isfinite(lp)
    ll = np.full(N, -np.inf)
    ll[ok] = p.loglike_batch(X[ok])
    lw = ll + lp - lq
    lnz = logsumexp(lw) - np.log(N)
    w = np.exp(lw - lw.max())
    ess = w.sum() ** 2 / np.sum(w ** 2)
    # standard error of ln Z from the weight variance
    err = np.sqrt(max(1.0 / ess - 1.0 / N, 0.0))
    return float(lnz), float(err), float(ess)


def polish(p, starts):
    def _b(n, j):
        if n in p.pri:
            return p.pri[n][j]
        if n == "dist":
            return (0.05, 5.0)[j] * p.gal["D"]
        if n == "inc":
            return (5.0, 90.0)[j]
        return (-3.0, 3.0)[j]
    lo = np.array([_b(n, 0) for n in p.names])
    hi = np.array([_b(n, 1) for n in p.names])

    def nll(x):
        if np.any(x < lo) or np.any(x > hi):
            return 1e300
        return -p.loglike(x)
    best_x, best = None, np.inf
    for x0 in starts:
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        o = minimize(nll, x0, method="Nelder-Mead",
                     options=dict(xatol=1e-7, fatol=1e-9, maxiter=6000, maxfev=6000))
        o = minimize(nll, o.x, method="Nelder-Mead",
                     options=dict(xatol=1e-7, fatol=1e-9, maxiter=6000, maxfev=6000))
        if o.fun < best:
            best, best_x = o.fun, o.x
    return best_x, -best


def do_gal(args):
    name, tag, do_is = args
    pset = tag
    gal = M.load_galaxy(name, DATA, TAB)
    rows, xmax = [], {}
    rng = np.random.default_rng(abs(hash(name)) % (2**32))
    for model in MODELS:
        fj = f"{OUT}/{tag}/{name}__{model}.json"
        if not os.path.exists(fj):
            continue
        o = json.load(open(fj))
        z = np.load(fj[:-5] + ".npz")
        post, ll = z["post"].astype(float), z["ll"]
        p = M.Problem(gal, model, pset)
        top = post[np.argsort(ll)[-4:]]
        starts = [np.array(o["x_max"])] + list(top)
        if model in PARENT and PARENT[model][0] in xmax:
            par, pname, val = PARENT[model]
            xp = list(xmax[par])
            xp.insert(p.names.index(pname), val)
            starts.append(np.array(xp))
        xb, lb = polish(p, starts)
        xmax[model] = xb
        n, k = o["ndata"], o["ndim"]
        row = dict(name=name, model=model, ndata=n, k=k, lnz=o["lnz"], lnzerr=o["lnzerr"],
                   lnz_hm=o["lnz_hm"], info=o["info"], ncall=o["ncall"], nstage=o["nstage"],
                   rhat_max=o["rhat_max"], lnz_rep_sd=float(np.std(o["lnz_reps"], ddof=1)),
                   lnl_max=lb, chi2=p.chi2(xb), bic=k * np.log(n) - 2 * lb,
                   has_bulge=int(o["has_bulge"]))
        for i, nm in enumerate(o["names"]):
            row[f"{nm}_ml"] = float(xb[i])
            for j, lab in enumerate(["q025", "q16", "q50", "q84", "q975"]):
                row[f"{nm}_{lab}"] = o["q"][j][i]
        if do_is:
            try:
                row["lnz_is"], row["lnz_is_err"], row["ess_is"] = is_evidence(p, post, rng)
            except Exception as e:
                row["lnz_is"], row["lnz_is_err"], row["ess_is"] = np.nan, np.nan, 0.0
        rows.append(row)
    return rows


if __name__ == "__main__":
    tag = sys.argv[1]
    do_is = len(sys.argv) > 2 and sys.argv[2] == "1"
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    names = sorted({os.path.basename(f).split("__")[0] for f in glob.glob(f"{OUT}/{tag}/*.json")})
    with Pool(nproc) as pool:
        allrows = [r for rows in pool.imap(do_gal, [(n, tag, do_is) for n in names], chunksize=2)
                   for r in rows]
    keys = []
    for r in allrows:
        for k in r:
            if k not in keys:
                keys.append(k)
    import csv
    with open(f"{OUT}/{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(allrows)
    print("wrote", f"{OUT}/{tag}.csv", len(allrows))
