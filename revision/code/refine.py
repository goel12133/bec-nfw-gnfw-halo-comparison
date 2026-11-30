"""Re-run fits flagged by the convergence diagnostics with 10x more particles."""
import sys, os
_quick = sys.argv[1] in ("legacy",)
os.environ.update(NPART="8000" if _quick else "20000", MINMOVES="6" if _quick else "8", MAXSTEPS="120", FORCE="1")
import pandas as pd
from multiprocessing import Pool
import run_smc

tag = sys.argv[1]
d = pd.read_csv(f"{run_smc.OUT}/{tag}.csv")
flag = (d.lnz_rep_sd > 0.3) | (d.rhat_max > 1.05)
if "lnz_is" in d:
    flag |= (d.ess_is > 300) & ((d.lnz_is - d.lnz).abs() > 0.5)
jobs = [(r["name"], r["model"], tag) for _, r in d[flag].iterrows()]
print(tag, "refining", len(jobs), flush=True)
with Pool(2) as pool:
    for name, model, t in pool.imap_unordered(run_smc.fit_one, jobs, chunksize=1):
        print(name, model, f"{t:.0f}s", flush=True)
d[flag][["name", "model"]].to_csv(f"{run_smc.OUT}/{tag}_refined.csv", index=False)
