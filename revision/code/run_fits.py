"""Nested-sampling fits of all SPARC galaxies for all halo models.

usage: python run_fits.py PRIOR_SET [nproc] [seed_offset] [subset_file]
Results are written per (galaxy, model) and existing files are skipped.
"""
import sys, os, json, glob, time, warnings
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
import dynesty
from dynesty.utils import resample_equal
import models as M

warnings.filterwarnings("ignore")
DATA = "/home/claude/data"
OUT = os.environ.get("OUT", "/home/claude/results")
NLIVE = int(os.environ.get("NLIVE", 400))
NPOST = 3000
MODELS = ["nfw", "gnfw", "bec", "becrot"]
TAB = M.load_table1(f"{DATA}/SPARC_Lelli2016c.mrt")


def harmonic_lnz(ll):
    b = -ll
    return float(-(b.max() + np.log(np.mean(np.exp(b - b.max())))))


def fit_one(args):
    name, model, pset, seed = args
    tag = f"{pset}" if seed == 0 else f"{pset}_s{seed}"
    odir = f"{OUT}/{tag}"
    os.makedirs(odir, exist_ok=True)
    fjson = f"{odir}/{name}__{model}.json"
    if os.path.exists(fjson):
        return name, model, None
    t0 = time.time()
    gal = M.load_galaxy(name, DATA, TAB)
    p = M.Problem(gal, model, pset)
    rng = np.random.default_rng(abs(hash((name, model, pset))) % (2**32) + seed)
    s = dynesty.NestedSampler(p.loglike, p.ptform, p.ndim, nlive=NLIVE,
                              bound="multi", sample="unif", rstate=rng)
    s.run_nested(dlogz=0.05, print_progress=False)
    res = s.results
    w = np.exp(res.logwt - res.logz[-1])
    w /= w.sum()
    ess = 1.0 / np.sum(w ** 2)
    post = resample_equal(res.samples, w, rstate=rng)
    sel = rng.choice(len(post), size=min(NPOST, len(post)), replace=False)
    post = post[sel]
    ll_post = np.array([p.loglike(x) for x in post])
    # maximum likelihood inside the prior support (for chi^2 / BIC)
    ib = int(np.argmax(res.logl))
    xb, lb = res.samples[ib].copy(), float(res.logl[ib])
    lo = np.array([p.pri[n][0] if n in p.pri else -np.inf for n in p.names])
    hi = np.array([p.pri[n][1] if n in p.pri else np.inf for n in p.names])

    def nll(x):
        if np.any(x < lo) or np.any(x > hi):
            return 1e300
        return -p.loglike(x)
    try:
        o = minimize(nll, xb, method="Nelder-Mead",
                     options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000))
        if -o.fun > lb:
            xb, lb = o.x, float(-o.fun)
    except Exception:
        pass
    n = len(gal["r"])
    k = p.ndim
    q = np.percentile(post, [2.5, 16, 50, 84, 97.5], axis=0)
    out = dict(name=name, model=model, pset=pset, seed=seed, names=p.names, ndim=k,
               ndata=n, lnz=float(res.logz[-1]), lnzerr=float(res.logzerr[-1]),
               ncall=int(np.sum(res.ncall)), niter=int(res.niter), ess=float(ess),
               info=float(res.information[-1]),
               lnl_max=lb, x_max=[float(v) for v in xb], chi2_min=p.chi2(xb),
               bic=float(k * np.log(n) - 2.0 * lb),
               lnz_hm=harmonic_lnz(ll_post), lnl_post_mean=float(ll_post.mean()),
               q=q.tolist(), mean=post.mean(0).tolist(), std=post.std(0).tolist(),
               has_bulge=p.has_bulge, time=time.time() - t0)
    np.savez_compressed(f"{odir}/{name}__{model}.npz", post=post.astype(np.float32),
                        ll=ll_post.astype(np.float64))
    with open(fjson, "w") as f:
        json.dump(out, f)
    return name, model, out["time"]


if __name__ == "__main__":
    pset = sys.argv[1]
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    names = sorted(os.path.basename(f)[:-11] for f in glob.glob(f"{DATA}/Rotmod_LTG/*_rotmod.dat"))
    if len(sys.argv) > 4:
        keep = set(open(sys.argv[4]).read().split())
        names = [n for n in names if n in keep]
    models = MODELS if len(sys.argv) <= 5 else sys.argv[5].split(",")
    jobs = [(n, m, pset, seed) for n in names for m in models]
    t0 = time.time()
    done = 0
    with Pool(nproc) as pool:
        for name, model, t in pool.imap_unordered(fit_one, jobs, chunksize=1):
            done += 1
            if t is not None and done % 20 == 0:
                print(f"{done}/{len(jobs)} {name} {model} {t:.1f}s  elapsed {time.time()-t0:.0f}s", flush=True)
    print("DONE", pset, seed, time.time() - t0, flush=True)
