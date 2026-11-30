# SPARC halo-model comparison: revised analysis code

Code for the revised version of "Bayesian Comparison of BEC, NFW, and gNFW Halo
Models Using Galaxy Rotation Curves" (NEWAST-D-26-00398).

## Files

| File | Purpose |
|---|---|
| `models.py` | Halo models (NFW, gNFW, static and slowly rotating Thomas-Fermi BEC), priors, likelihood, SPARC readers |
| `smc.py` | Adaptive tempered sequential Monte Carlo sampler (posterior + evidence) |
| `run_smc.py` | Fits every galaxy and model for one prior set; 4 replicates of 2000 particles |
| `post.py` | Maximum likelihood / chi^2 / BIC and the importance-sampling evidence check |
| `refine.py` | Re-runs fits flagged by the convergence criteria with more particles |
| `run_fits.py` | Nested-sampling (dynesty) runs used for validation |
| `analyze.py`, `make_paper.py` | Figures, tables and `numbers.tex` for the manuscript |

## Reproducing the results

1. Download `Rotmod_LTG.zip` and `SPARC_Lelli2016c.mrt` from
   http://astroweb.cwru.edu/SPARC/ and place them as `data/Rotmod_LTG/*.dat`
   and `data/SPARC_Lelli2016c.mrt`. Set `DATA` at the top of the scripts.
2. `pip install numpy scipy pandas matplotlib corner dynesty`
3. For each prior set (`base`, `orig`, `ml02`, `di`):
   `python run_smc.py base && python post.py base 1 && python refine.py base && python post.py base 1`
4. Validation: `NLIVE=500 OUT=results_dyn python run_fits.py base 2 0 valid_subset.txt`
5. `python make_paper.py`

The `legacy` prior set reproduces the modelling choices of the first submitted
version (unbounded rotation parameter, no truncation of the BEC halo, narrow
priors) and is used only to explain how the results changed.

Prior sets are defined in `models.PRIOR_SETS`. Seeds are deterministic.
