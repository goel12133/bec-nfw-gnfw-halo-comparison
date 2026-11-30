"""Tempered-SMC fits of all SPARC galaxies for all halo models.

usage: python run_smc.py PRIOR_SET [nproc] [models]
One JSON + NPZ per (galaxy, model); existing files are skipped.
"""
import sys, os, json, glob, time, zlib, warnings
import numpy as np
from multiprocessing import Pool
from scipy.special import logsumexp
import models as M
import smc

warnings.filterwarnings("ignore")
DATA = "/home/claude/data"
OUT = os.environ.get("OUT", "/home/claude/results")
NPART = int(os.environ.get("NPART", 2000))
NREP = int(os.environ.get("NREP", 4))
NPOST = 4000
MINMOVES = float(os.environ.get("MINMOVES", 4))
MAXSTEPS = int(os.environ.get("MAXSTEPS", 60))
MODELS = ["nfw", "gnfw", "bec", "becrot"]
TAB = M.load_table1(f"{DATA}/SPARC_Lelli2016c.mrt")


def rhat(chains):
    """Gelman-Rubin statistic across independent replicates (m, n, d)."""
    m, n, d = chains.shape
    means = chains.mean(1)
    W = chains.var(1, ddof=1).mean(0)
    B = n * means.var(0, ddof=1)
    return np.sqrt(((n - 1) / n * W + B / n) / np.maximum(W, 1e-300))


def fit_one(args):
    name, model, pset = args
    odir = f"{OUT}/{pset}"
    os.makedirs(odir, exist_ok=True)
    fjson = f"{odir}/{name}__{model}.json"
    if os.path.exists(fjson) and not os.environ.get("FORCE"):
        return name, model, None
    t0 = time.time()
    gal = M.load_galaxy(name, DATA, TAB)
    p = M.Problem(gal, model, pset)
    gauss, lo, hi = p.coords()
    f = lambda Y: p.loglike_batch(p.from_coords(Y))
    seed0 = zlib.crc32(f"{name}|{model}|{pset}".encode())
    reps = [smc.smc(f, p.ndim, np.random.default_rng(seed0 + k), n=NPART,
                    gauss=gauss, lo=lo, hi=hi, min_moves=MINMOVES, max_steps=MAXSTEPS) for k in range(NREP)]
    z = np.array([r["lnz"] for r in reps])
    lnz = float(logsumexp(z) - np.log(NREP))
    lnzerr = float(z.std(ddof=1) / np.sqrt(NREP))
    chains = np.stack([p.from_coords(r["U"]) for r in reps])       # (rep, N, d)
    ll_all = np.concatenate([r["ll"] for r in reps])
    post = chains.reshape(-1, p.ndim)
    rng = np.random.default_rng(seed0 + 99)
    sel = rng.choice(len(post), size=min(NPOST, len(post)), replace=False)
    post_s, ll_s = post[sel], ll_all[sel]
    ib = int(np.argmax(ll_all))
    b = -ll_s
    lnz_hm = float(-(b.max() + np.log(np.mean(np.exp(b - b.max())))))
    q = np.percentile(post, [2.5, 16, 50, 84, 97.5], axis=0)
    out = dict(name=name, model=model, pset=pset, names=p.names, ndim=p.ndim,
               ndata=len(gal["r"]), lnz=lnz, lnzerr=lnzerr, lnz_reps=z.tolist(),
               nstage=int(np.mean([r["nstage"] for r in reps])),
               ncall=int(np.sum([r["ncall"] for r in reps])),
               info=float(ll_all.mean() - lnz), rhat_max=float(rhat(chains).max()),
               lnl_max=float(ll_all[ib]), x_max=[float(v) for v in post[ib]],
               lnz_hm=lnz_hm, q=q.tolist(), mean=post.mean(0).tolist(),
               std=post.std(0).tolist(), has_bulge=p.has_bulge, time=time.time() - t0)
    np.savez_compressed(f"{odir}/{name}__{model}.npz", post=post_s.astype(np.float64), ll=ll_s)
    with open(fjson, "w") as fh:
        json.dump(out, fh)
    return name, model, out["time"]


if __name__ == "__main__":
    pset = sys.argv[1]
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    models = MODELS if len(sys.argv) <= 3 else sys.argv[3].split(",")
    names = sorted(os.path.basename(f)[:-11] for f in glob.glob(f"{DATA}/Rotmod_LTG/*_rotmod.dat"))
    jobs = [(n, m, pset) for n in names for m in models]
    t0 = time.time(); done = 0
    with Pool(nproc) as pool:
        for name, model, t in pool.imap_unordered(fit_one, jobs, chunksize=4):
            done += 1
            if done % 100 == 0:
                print(f"{done}/{len(jobs)} elapsed {time.time()-t0:.0f}s", flush=True)
    print("DONE", pset, time.time() - t0, flush=True)
