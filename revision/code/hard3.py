"""Re-run the three fits still flagged, with a finer temperature ladder."""
import json, zlib, numpy as np
from multiprocessing import Pool
from scipy.special import logsumexp
import models as M, smc
DATA="/home/claude/data"; TAB=M.load_table1(f"{DATA}/SPARC_Lelli2016c.mrt")
def run(job):
    name, model = job
    p = M.Problem(M.load_galaxy(name, DATA, TAB), model, "base")
    g, lo, hi = p.coords(); f = lambda Y: p.loglike_batch(p.from_coords(Y))
    s0 = zlib.crc32(f"{name}|{model}|hard".encode())
    reps = [smc.smc(f, p.ndim, np.random.default_rng(s0 + k), n=20000, ess_frac=0.9,
                    min_moves=12, max_steps=200, gauss=g, lo=lo, hi=hi) for k in range(4)]
    z = np.array([r["lnz"] for r in reps]); w = np.exp(z - z.max())
    out = dict(name=name, model=model, lnz=float(logsumexp(z) - np.log(4)),
               lnzerr=float(w.std(ddof=1) / w.mean() / 2), reps=z.tolist(),
               nstage=int(reps[0]["nstage"]))
    json.dump(out, open(f"/home/claude/results/hard_{name}__{model}.json", "w"))
    return out
if __name__ == "__main__":
    with Pool(2) as pool:
        for o in pool.imap_unordered(run, [("UGC08286","bec"),("UGC02259","becrot"),("NGC5985","becrot")], chunksize=1):
            print(o, flush=True)
