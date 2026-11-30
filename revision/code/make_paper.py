"""Produce all figures, tables and numbers.tex for the manuscript."""
import os, json, glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import analyze as A
import models as M

PAPER, FIG, RES = A.PAPER, A.FIG, A.RES
PRI = M.PRIOR_SETS
d, props = A.load("base")
names = sorted(d.name.unique())
z = A.wide(d, "lnz"); e = A.wide(d, "lnzerr"); nd = A.wide(d, "ndata")["gnfw"]; k = A.wide(d, "k")
qual = [n for n in names if props.loc[n, "Q"] <= 2 and props.loc[n, "inc"] >= 30]
N = {}


def put(name, val, fmt="{:.1f}"):
    if isinstance(val, str):
        N[name] = val
    elif isinstance(val, (int, np.integer)):
        N[name] = f"{int(val)}"
    else:
        s = fmt.format(val)
        if float(s) == 0:
            s = s.replace("-", "")
        N[name] = s


# ---------------------------------------------------------------- sample
put("Ngal", len(names)); put("Npts", int(nd.sum())); put("Nmin", int(nd.min()))
put("Nmax", int(nd.max())); put("Nmed", int(nd.median())); put("Nqual", len(qual))
put("Nbulge", int(A.wide(d, "has_bulge")["gnfw"].sum()))
put("OmegaMax", M.OMEGA_MAX, "{:.2f}")
put("rmaxmax", props.rmax.max(), "{:.0f}"); put("Nrgtthirty", int((props.rmax > 30).sum()))
put("Nfits", len(d))
put("Nsmall", int((nd <= k.max(axis=1)).sum()))
put("Nneggas", int(sum(np.any(np.genfromtxt(f"{A.DATA}/Rotmod_LTG/{n}_rotmod.dat")[:, 3] < 0) for n in names)))

# ---------------------------------------------------------------- numerics
ref = pd.read_csv(f"{RES}/base_refined.csv") if os.path.exists(f"{RES}/base_refined.csv") else pd.DataFrame()
put("Nrefined", len(ref))
put("medlnzerr", d.lnzerr.median(), "{:.2f}"); put("plnzerr", d.lnzerr.quantile(0.95), "{:.2f}")
put("maxlnzerr", d.lnzerr.max(), "{:.2f}")
put("Nrhatbad", int((d.rhat_max > 1.05).sum()))
put("Nflag", int(d.flag.sum())); put("Nfallis", int((d.method == "IS").sum()))
put("Nfallns", int((d.method == "NS").sum())); put("Nfallnone", int((d.flag & (d.method == "SMC")).sum()))
ok = d.ess_is > 300
dis = (d.lnz_is - d.lnz_smc)[ok]
put("isokfrac", 100 * ok.mean(), "{:.0f}"); put("ismed", dis.median(), "{:+.2f}")
put("isrms", np.sqrt(np.mean(dis ** 2)), "{:.2f}"); put("isbig", int((dis.abs() > 0.5).sum()))
put("isninetyfive", dis.abs().quantile(0.95), "{:.2f}")
hm = d.lnz_hm - d.lnz
put("hmbias", hm.median(), "{:.1f}")
for m in A.MODELS:
    put("hmbias" + m, hm[d.model == m].median(), "{:.1f}")
hmw = A.wide(d, "lnz_hm")
for m, lab in [("nfw", "nfw"), ("bec", "bec"), ("becrot", "rbec")]:
    x = hmw[m] - hmw["gnfw"]
    put(f"hm{lab}med", x.median()); put(f"hm{lab}qlo", x.quantile(.25)); put(f"hm{lab}qhi", x.quantile(.75))

dyn = None
fs = glob.glob("/home/claude/results_dyn/base/*.json")
if fs:
    rows = []
    for f in fs:
        o = json.load(open(f))
        rows.append(dict(name=o["name"], model=o["model"], lnz_dyn=o["lnz"], lnzerr_dyn=o["lnzerr"]))
    rand = set(open("valid_random.txt").read().split())
    dsm = d[["name", "model", "lnz_smc", "lnzerr_smc"]].rename(columns=dict(lnz_smc="lnz", lnzerr_smc="lnzerr"))
    dyn = pd.DataFrame(rows).merge(dsm, on=["name", "model"])
    dyn = dyn[dyn.name.isin(rand)]
    dyn = dyn.sort_values(["name", "model"]).reset_index(drop=True)
    dd = dyn.lnz_dyn - dyn.lnz
    put("Ndyngal", dyn.name.nunique()); put("Ndynfits", len(dyn))
    put("dynmed", dd.median(), "{:+.2f}"); put("dynrms", np.sqrt(np.mean(dd ** 2)), "{:.2f}")
    put("dynpull", np.sqrt(np.mean((dd / np.hypot(dyn.lnzerr_dyn, dyn.lnzerr)) ** 2)), "{:.2f}")
    put("dynmaxabs", dd.abs().max(), "{:.2f}")
    dyn.to_csv(f"{RES}/validation_dynesty.csv", index=False)
else:
    for kk in ["Ndyngal", "Ndynfits", "dynmed", "dynrms", "dynpull", "dynmaxabs"]:
        put(kk, "??")

# ---------------------------------------------------------------- evidences
S = A.evidence_summaries("base"); SQ = A.evidence_summaries("base", qual)
json.dump(dict(full=S, quality=SQ), open(f"{RES}/summary_base.json", "w"), indent=1)
for m, lab in [("nfw", "nfw"), ("bec", "bec"), ("becrot", "rbec"), ("rot_static", "rot"),
               ("gnfw_nfw", "gn")]:
    s = S[m]
    put(lab + "med", s["median"]); put(lab + "qlo", s["q25"]); put(lab + "qhi", s["q75"])
    put(lab + "incon", s["incon"])
    put(lab + "for", s["pos_for"] + s["strong_for"] + s["very_strong_for"])
    put(lab + "against", s["pos_against"] + s["strong_against"] + s["very_strong_against"])
    put(lab + "sfor", s["strong_for"] + s["very_strong_for"])
    put(lab + "sagainst", s["strong_against"] + s["very_strong_against"])
    put(lab + "vsfor", s["very_strong_for"]); put(lab + "vsagainst", s["very_strong_against"])
    put(lab + "total", s["total"], "{:.0f}")
put("becvsagainst", S["bec"]["very_strong_against"])
put("nfwmax", (z["nfw"] - z["gnfw"]).max(), "{:.1f}")
for mm, lab in [("nfw", "nfw"), ("bec", "bec"), ("becrot", "rbec"), ("rot_static", "rot")]:
    sb = S[mm + "_bic"]
    put(lab + "bicmed", sb["median"]); put(lab + "bicqlo", sb["q25"]); put(lab + "bicqhi", sb["q75"])
    put(lab + "bicfor", sb["pos_for"] + sb["strong_for"] + sb["very_strong_for"])
    put(lab + "bicagainst", sb["pos_against"] + sb["strong_against"] + sb["very_strong_against"])
    put(lab + "bicincon", sb["incon"]); put(lab + "bicvsagainst", sb["very_strong_against"])
put("Nbic", S["nfw_bic"]["n"])
for mm in A.MODELS:
    put("occam" + mm, S["occam"][mm])
for mm, lab in [("nfw", "nfw"), ("bec", "bec"), ("becrot", "rbec")]:
    pp = S[mm + "_parts"]
    put(lab + "dlmax", pp["dlmax"][1]); put(lab + "dlmaxlo", pp["dlmax"][0]); put(lab + "dlmaxhi", pp["dlmax"][2])
    put(lab + "docc", pp["docc"][1]); put(lab + "docclo", pp["docc"][0]); put(lab + "docchi", pp["docc"][2])
    put(lab + "chibad", pp["n_dchi2_gt10"]); put(lab + "chisame", pp["n_dchi2_lt2"])
    put(lab + "vsandchi", pp["n_vs_and_chi"])
put("becoccdiff", S["occam"]["bec"] - S["occam"]["gnfw"])
put("Rwidth", 100 * ((d[d.model == "bec"].R_q84 - d[d.model == "bec"].R_q16) / d[d.model == "bec"].R_q50).median(), "{:.0f}")
_g = d[d.model == "gnfw"].set_index("name"); _nf = d[d.model == "nfw"].set_index("name")
put("cpileg", int((_g.logc_q84 > 1.6).sum())); put("cpilen", int((_nf.logc_q84 > 1.6).sum()))
_bz = z["bec"] - z["gnfw"]; _fav = _bz[_bz > 1].index; _bad = _bz[_bz < -5].index
put("becfavalpha", _g.alpha_q50[_fav].median(), "{:.2f}"); put("becbadalpha", _g.alpha_q50[_bad].median(), "{:.2f}")
_ext = props.rmax / props.Rdisk
put("becfavext", _ext[_fav].median(), "{:.1f}"); put("becbadext", _ext[_bad].median(), "{:.1f}"); put("allext", _ext.median(), "{:.1f}")
put("rhoext", spearmanr(_ext[_bz.index], _bz)[0], "{:+.2f}")
put("becbadrmaxmed", props.rmax[_bad].median(), "{:.1f}")
for m in A.MODELS:
    put("best" + m, S["best_counts"][m]); put("clear" + m, S["clear_counts"][m])
put("Nclear", S["n_clear"])
dz_err = np.hypot(e["nfw"], e["gnfw"]); put("meddzerr", dz_err.median(), "{:.2f}")
# galaxies preferring BEC over gNFW: properties
bz = z["bec"] - z["gnfw"]
fav = bz > 1
put("becfavNmed", int(nd[fav].median())); put("becfavrmaxmed", props.rmax[fav[fav].index].median(), "{:.1f}")
put("allrmaxmed", props.rmax.median(), "{:.1f}")
put("becfavLmed", props.L36[fav[fav].index].median(), "{:.2f}"); put("allLmed", props.L36.median(), "{:.2f}")
bestbec = z[["bec", "becrot"]].max(axis=1) - z[["nfw", "gnfw"]].max(axis=1)
put("becfamfor", int((bestbec > 1).sum())); put("becfamagainst", int((bestbec < -1).sum()))
put("becfamsfor", int((bestbec > 3).sum()))

# rotation
dr = z["becrot"] - z["bec"]
r = d[d.model == "becrot"].set_index("name")
put("rotmax", dr.max(), "{:.0f}"); put("rotmaxname", dr.idxmax().replace("_", r"\_"))
put("rotmin", dr.min(), "{:.1f}")
put("rotupper", int((r.omega_q16 > 0.5 * M.OMEGA_MAX).sum()))
put("rotlow", int((r.omega_q84 < 0.5 * M.OMEGA_MAX).sum()))
rotfav = dr[dr > 3].index
# of the galaxies that favour rotation strongly, how many still disfavour BEC vs gNFW
put("rotsfor", int((dr > 3).sum()))
put("rotsforbad", int(((z["becrot"] - z["gnfw"])[rotfav] < -1).sum()))
put("rotsforgood", int(((z["becrot"] - z["gnfw"])[rotfav] > 1).sum()))
c2 = A.wide(d, "chi2")
dof = nd.values[:, None] - k
red = (c2 / dof.where(dof > 0))
for m in A.MODELS:
    put("chired" + m, red[m].median(), "{:.2f}")
    put("chiok" + m, int((red[m] < 2).sum()))
put("Ndof", int((dof.min(axis=1) > 0).sum()))
_bad5 = [int((red[mm] > 5).sum()) for mm in A.MODELS]
put("chibadlo", min(_bad5)); put("chibadhi", max(_bad5))

# BEC radii
b = d[d.model == "bec"].set_index("name")
put("Rmed", b.R_q50.median(), "{:.1f}"); put("Rlo", b.R_q50.quantile(0.16), "{:.1f}")
put("Rhi", b.R_q50.quantile(0.84), "{:.1f}")
rho, pv = spearmanr(b.R_q50, props.rmax.loc[b.index])
put("Rrmaxrho", rho, "{:.2f}")
put("Rratio", (b.R_q50 / props.rmax.loc[b.index]).median(), "{:.2f}")
# is a common R acceptable?  product of per-galaxy marginal posteriors of R (flat prior)
grid = np.linspace(0, 100, 401)
logp = np.zeros(len(grid) - 1)
for n in names:
    Rs = np.load(f"{RES}/base/{n}__bec.npz")["post"][:, 1]
    h, _ = np.histogram(Rs, bins=grid)
    logp += np.log((h + 0.5) / (len(Rs) + 0.5 * len(h)))
# evidence penalty of forcing a common R: ln[ int prod_g p_g(R) dR * 100^(Ng-1) ]
cen = 0.5 * (grid[1:] + grid[:-1]); wdt = np.diff(grid)
dens = logp - len(names) * np.log(wdt[0])                      # log prod of densities
lncommon = np.log(np.sum(np.exp(dens - dens.max()) * wdt)) + dens.max() + (len(names) - 1) * np.log(100.0)
put("commonR", lncommon, "{:.0f}"); put("commonRabs", int(abs(lncommon) // 50 * 50)); put("commonRbest", cen[np.argmax(logp)], "{:.0f}")

# ---------------------------------------------------------------- alpha
g = d[d.model == "gnfw"].set_index("name")
put("alphamedmed", g.alpha_q50.median(), "{:.2f}")
put("alphaexclone", int(((g.alpha_q975 < 1) | (g.alpha_q025 > 1)).sum()))
put("alphabelowone", int((g.alpha_q975 < 1).sum())); put("alphaaboveone", int((g.alpha_q025 > 1).sum()))
put("alphalowhalf", int((g.alpha_q975 < 0.5).sum()))
put("alphaexclzero", int((g.alpha_q025 > 0.1).sum()))
put("alphawide", int(((g.alpha_q975 - g.alpha_q025) > 1.0).sum()))
hier = A.fig_alpha(d, f"{FIG}/alpha.pdf")
hq, _ = A.hier_alpha("base", qual)
for pre, h in (("pop", hier), ("popq", hq)):
    put(pre + "mean", h["pmean"][2], "{:.2f}"); put(pre + "meanlo", h["pmean"][1], "{:.2f}"); put(pre + "meanhi", h["pmean"][3], "{:.2f}")
    put(pre + "sd", h["psd"][2], "{:.2f}"); put(pre + "sdlo", h["psd"][1], "{:.2f}"); put(pre + "sdhi", h["psd"][3], "{:.2f}")
    put(pre + "sdninelo", h["psd"][0], "{:.2f}"); put(pre + "meanninehi", h["pmean"][4], "{:.2f}")
    put(pre + "fhalf", 100 * h["f05"][2], "{:.0f}"); put(pre + "fhalflo", 100 * h["f05"][1], "{:.0f}"); put(pre + "fhalfhi", 100 * h["f05"][3], "{:.0f}")
    put(pre + "fnfw", 100 * h["fnfw"][2], "{:.0f}"); put(pre + "fnfwlo", 100 * h["fnfw"][1], "{:.0f}"); put(pre + "fnfwhi", 100 * h["fnfw"][3], "{:.0f}")
json.dump(dict(full=hier, quality=hq), open(f"{RES}/hier_alpha.json", "w"), indent=1)

# ---------------------------------------------------------------- figures
A.fig_rotcurves(A.EXAMPLES, f"{FIG}/rotcurves.pdf", d=d)
A.fig_evidence(d, f"{FIG}/evidence.pdf")
A.fig_validation(d, f"{FIG}/validation.pdf", dyn)
A.fig_rotation(d, f"{FIG}/rotation.pdf")
tr = A.fig_trends(d, props, f"{FIG}/trends.pdf")
put("rhoL", tr["L36"][0], "{:+.2f}"); put("rhoextfig", tr["ext"][0], "{:+.2f}"); put("rhoalpha", tr["alpha"][0], "{:+.2f}")
A.fig_corner(["DDO154", "NGC0891"], ("gnfw", "nfw", "alpha", 1.0), f"{FIG}/corner_gnfw.pdf")
A.fig_corner(["DDO154", "NGC0891"], ("becrot", "bec", "omega", 0.0), f"{FIG}/corner_bec.pdf")
A.fig_allcurves("base", d, f"{PAPER}/supplementary_rotation_curves.pdf")
T = A.per_galaxy_table(d, props, f"{PAPER}/table_pergal.tex", f"{PAPER}/supplementary_table.csv")

# ---------------------------------------------------------------- tables
def _sg(v):
    s = f"{v:+.1f}"
    return "0.0" if s in ("+0.0", "-0.0") else s


def cell(s):
    return f"${_sg(s['median'])}$ $[{_sg(s['q25'])},\\,{_sg(s['q75'])}]$"


def counts(s):
    f = s["pos_for"] + s["strong_for"] + s["very_strong_for"]
    a = s["pos_against"] + s["strong_against"] + s["very_strong_against"]
    return f"{f} & {s['incon']} & {a} & {s['very_strong_against']}"


with open(f"{PAPER}/table_evidence.tex", "w") as f:
    for lab, key in [("NFW $-$ gNFW", "nfw"), ("BEC (static) $-$ gNFW", "bec"),
                     ("BEC (rotating) $-$ gNFW", "becrot"),
                     ("BEC (rotating) $-$ BEC (static)", "rot_static")]:
        f.write(f"{lab} & {cell(S[key])} & {counts(S[key])} & {cell(S[key + '_bic'])} & {counts(S[key + '_bic'])} \\\\\n")
    f.write("\\midrule\n\\multicolumn{11}{l}{\\textit{Quality subsample} ($Q\\le2$, $i\\ge30^\\circ$; "
            f"{len(qual)} galaxies)}} \\\\\n")
    for lab, key in [("NFW $-$ gNFW", "nfw"), ("BEC (static) $-$ gNFW", "bec"),
                     ("BEC (rotating) $-$ gNFW", "becrot"),
                     ("BEC (rotating) $-$ BEC (static)", "rot_static")]:
        f.write(f"{lab} & {cell(SQ[key])} & {counts(SQ[key])} & {cell(SQ[key + '_bic'])} & {counts(SQ[key + '_bic'])} \\\\\n")

rob = {}
with open(f"{PAPER}/table_robust.tex", "w") as f:
    for tag, lab in [("base", "Baseline"), ("orig", r"Narrow ranges ($c=2$--10, $R<30$ kpc)"),
                     ("ml02", r"$\Yd,\Yb$ scatter 0.2 dex"), ("di", r"$D$ and $i$ marginalized")]:
        if not os.path.exists(f"{RES}/{tag}.csv"):
            continue
        s = A.evidence_summaries(tag); rob[tag] = s
        f.write(f"{lab} & {cell(s['nfw'])} & {cell(s['bec'])} & {cell(s['becrot'])} & {cell(s['rot_static'])} \\\\\n")
json.dump(rob, open(f"{RES}/summary_robust.json", "w"), indent=1)
if "orig" in rob:
    put("becmedorig", rob["orig"]["bec"]["median"]); put("becmedorigabs", abs(rob["orig"]["bec"]["median"]))
    put("nfwmedorig", rob["orig"]["nfw"]["median"])
TAGLAB = {"orig": "orig", "ml02": "ml", "di": "di"}
for tag0 in rob:
    if tag0 == "base":
        continue
    tag = TAGLAB[tag0]
    dt, _ = A.load(tag0); zt = A.wide(dt, "lnz")
    for m, lab in [("nfw", "nfw"), ("bec", "bec"), ("becrot", "rbec")]:
        a = (z[m] - z["gnfw"]); bb = (zt[m] - zt["gnfw"]).loc[a.index]
        # fraction of galaxies whose Kass-Raftery category (for / inconclusive / against) is unchanged
        cat = lambda x: np.sign(x) * (np.abs(x) > 1)
        put(f"same{tag}{lab}", 100 * np.mean(cat(a) == cat(bb)), "{:.0f}")
    put(f"rhat{tag}", int((dt.rhat_max > 1.05).sum()))
    gt = dt[dt.model == "gnfw"]; nt = dt[dt.model == "nfw"]
    hi_c = PRI[tag0]["logc"][1] - 0.1
    put(f"refined{tag}", len(pd.read_csv(f"{RES}/{tag0}_refined.csv")) if os.path.exists(f"{RES}/{tag0}_refined.csv") else 0)
    put(f"maxerr{tag}", dt.lnzerr.quantile(0.95), "{:.2f}")
    put(f"cpileg{tag}", int((gt.logc_q84 > hi_c).sum())); put(f"cpilen{tag}", int((nt.logc_q84 > hi_c).sum()))
    put(f"alphamed{tag}", gt.alpha_q50.median(), "{:.2f}")
    hh, _ = A.hier_alpha(tag0)
    put(f"popmean{tag}", hh["pmean"][2], "{:.2f}"); put(f"popsd{tag}", hh["psd"][2], "{:.2f}")

PP = A.ppc().pivot(index="name", columns="model", values="ppp")
PP.to_csv(f"{RES}/ppc_base.csv")
with open(f"{PAPER}/table_chi2.tex", "w") as f:
    for m in A.MODELS:
        x = red[m].dropna()
        f.write(f"{A.LAB[m]} & {x.median():.2f} & {x.quantile(.25):.2f}--{x.quantile(.75):.2f} & "
                f"{int((x < 2).sum())} & {int((x > 5).sum())} & {PP[m].median():.2f} & "
                f"{int((PP[m] < 0.01).sum())} & {int((PP[m] > 0.99).sum())} \\\\\n")
for mm in A.MODELS:
    put("ppbad" + mm, int((PP[mm] < 0.01).sum())); put("pphigh" + mm, int((PP[mm] > 0.99).sum()))
put("ppallbad", int((PP < 0.01).all(axis=1).sum()))
put("ppbeconly", int(((PP["gnfw"] >= 0.01) & (PP["bec"] < 0.01)).sum()))
put("ppgnfwonly", int(((PP["gnfw"] < 0.01) & (PP["bec"] >= 0.01)).sum()))
_st, _nc, _mx = A.sampler_stats("base")
put("medstages", int(_st)); put("maxstages", _mx)
put("medcalls", f"{_nc / 1e5:.0f}\\times10^{{5}}")
_bc = A.bound_counts(d)
put("massupnfw", _bc[("logm", "nfw")][1]); put("massupgnfw", _bc[("logm", "gnfw")][1])
put("masslownfw", _bc[("logm", "nfw")][0]); put("rholow", _bc[("logrho", "bec")][0]); put("rhoup", _bc[("logrho", "bec")][1])
put("Rlowb", _bc[("R", "bec")][0]); put("Rupb", _bc[("R", "bec")][1])
put("rmaxmed", props.rmax.median(), "{:.1f}"); put("rmaxmin", props.rmax.min(), "{:.1f}")
put("Nfallsmc", int((d.method == "SMC2").sum()))
if os.path.exists(f"{RES}/om03.csv"):
    do_, _ = A.load("om03")
    zo = do_.set_index("name")["lnz"]
    xr = (zo - z["bec"]).dropna(); xg = (zo - z["gnfw"]).dropna()
    put("omtmed", xr.median()); put("omtfor", int((xr > 1).sum())); put("omtsfor", int((xr > 3).sum()))
    put("omtmax", xr.max(), "{:.1f}"); put("omtrbecmed", xg.median()); put("omtn", len(xr))
    put("omtlimit", float(np.sqrt(0.03)), "{:.2f}")

# legacy configuration (for the response letter)
if os.path.exists(f"{RES}/legacy.csv"):
    sl = A.evidence_summaries("legacy")
    dl, _ = A.load("legacy")
    hl = A.wide(dl, "lnz_hm")
    leg = dict(smc=sl, hm={m: A.summ(hl[m] - hl["gnfw"]) for m in ["nfw", "bec", "becrot"]})
    rl = dl[dl.model == "becrot"].set_index("name")
    leg["omega_gt_033"] = int((rl.omega_q50 > M.OMEGA_MAX).sum())
    leg["rot_static"] = A.summ(A.wide(dl, "lnz")["becrot"] - A.wide(dl, "lnz")["bec"])
    json.dump(leg, open(f"{RES}/summary_legacy.json", "w"), indent=1)
    for mm, lab in [("nfw", "nfw"), ("bec", "bec"), ("becrot", "rbec")]:
        put("leg" + lab + "med", sl[mm]["median"], "{:+.1f}"); put("leghm" + lab + "med", leg["hm"][mm]["median"], "{:+.1f}")
        put("leg" + lab + "qlo", sl[mm]["q25"], "{:+.1f}"); put("leg" + lab + "qhi", sl[mm]["q75"], "{:+.1f}")
        put("leghm" + lab + "qlo", leg["hm"][mm]["q25"], "{:+.1f}"); put("leghm" + lab + "qhi", leg["hm"][mm]["q75"], "{:+.1f}")
    put("legrotmed", leg["rot_static"]["median"], "{:+.1f}"); put("legomegahigh", leg["omega_gt_033"])
    put("legrotfor", leg["rot_static"]["pos_for"] + leg["rot_static"]["strong_for"] + leg["rot_static"]["very_strong_for"])

_res, _mx = 0, 0.0
for _t in ("orig", "ml02", "di"):
    _d, _ = A.load(_t)
    _r = _d.flag & (_d.method == "SMC")
    _res += int(_r.sum()); _mx = max(_mx, float(_d.lnzerr[_r].max()) if _r.any() else 0.0)
put("sensresid", _res); put("sensmaxerr", _mx, "{:.1f}")
with open(f"{PAPER}/numbers.tex", "w") as f:
    for kk, v in sorted(N.items()):
        f.write(f"\\newcommand{{\\{kk}}}{{\\ensuremath{{{v}}}}}\n" if not any(c.isalpha() for c in v.replace("e", ""))
                else f"\\newcommand{{\\{kk}}}{{{v}}}\n")
json.dump(N, open(f"{RES}/numbers.json", "w"), indent=1)
print(json.dumps(N, indent=0))
