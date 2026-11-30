"""Tables, figures and numbers for the revised manuscript."""
import os, json, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import spearmanr, truncnorm
from scipy.special import logsumexp
import models as M

DATA = "/home/claude/data"
RES = "/home/claude/results"
PAPER = "/home/claude/paper"
FIG = f"{PAPER}/figs"
os.makedirs(FIG, exist_ok=True)
TAB = M.load_table1(f"{DATA}/SPARC_Lelli2016c.mrt")
MODELS = ["nfw", "gnfw", "bec", "becrot"]
LAB = {"nfw": "NFW", "gnfw": "gNFW", "bec": "BEC (static)", "becrot": "BEC (rotating)"}
COL = {"nfw": "#1f77b4", "gnfw": "#d62728", "bec": "#ff7f0e", "becrot": "#2ca02c"}
EXAMPLES = ["DDO064", "DDO154", "ESO444-G084", "NGC0891"]
plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "legend.fontsize": 8.5,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "figure.dpi": 150,
                     "savefig.bbox": "tight", "font.family": "serif", "mathtext.fontset": "cm"})
NUM = {}


def load(tag):
    """Load the per-fit table.  The numerical error of ln Z is recomputed from the
    replicate evidences (delta method on the mean of Z).  For the baseline set,
    fits that remain flagged after refinement take their evidence from importance
    sampling (if its effective sample size > 1000) or from nested sampling."""
    d = pd.read_csv(f"{RES}/{tag}.csv")
    errs = []
    for nm, m in zip(d["name"], d["model"]):
        zr = np.array(json.load(open(f"{RES}/{tag}/{nm}__{m}.json"))["lnz_reps"])
        w = np.exp(zr - zr.max())
        errs.append(w.std(ddof=1) / w.mean() / np.sqrt(len(w)))
    d["lnzerr"] = errs
    d["lnz_smc"] = d["lnz"]
    d["lnzerr_smc"] = d["lnzerr"]
    d["method"] = "SMC"
    if "lnz_is" in d:
        flag = (d.lnz_rep_sd > 0.3) | (d.rhat_max > 1.05) | \
               ((d.ess_is > 300) & ((d.lnz_is - d.lnz).abs() > 0.5))
        d["flag"] = flag
        use_is = flag & (d.ess_is > 1000)
        d.loc[use_is, "lnz"] = d.loc[use_is, "lnz_is"]
        d.loc[use_is, "lnzerr"] = d.loc[use_is, "lnz_is_err"]
        d.loc[use_is, "method"] = "IS"
        for i in d.index[flag & ~use_is]:
            fh = f"{RES}/hard_{d.name[i]}__{d.model[i]}.json"
            if tag == "base" and os.path.exists(fh):
                o = json.load(open(fh))
                if o["lnzerr"] < 0.3:
                    d.loc[i, ["lnz", "lnzerr"]] = [o["lnz"], o["lnzerr"]]
                    d.loc[i, "method"] = "SMC2"
                    continue
            fj = f"/home/claude/results_dyn/{tag}/{d.name[i]}__{d.model[i]}.json"
            if os.path.exists(fj):
                o = json.load(open(fj))
                d.loc[i, ["lnz", "lnzerr"]] = [o["lnz"], o["lnzerr"]]
                d.loc[i, "method"] = "NS"
    props = pd.DataFrame(TAB).T
    props.index.name = "name"
    rmax = {n: np.genfromtxt(f"{DATA}/Rotmod_LTG/{n}_rotmod.dat")[:, 0].max() for n in props.index}
    props["rmax"] = pd.Series(rmax)
    return d, props.astype(float)


def wide(d, col):
    return d.pivot(index="name", columns="model", values=col)


def summ(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), median=float(np.median(x)), q25=float(np.percentile(x, 25)),
                q75=float(np.percentile(x, 75)), mean=float(np.mean(x)), total=float(np.sum(x)),
                very_strong_for=int(np.sum(x > 5)), strong_for=int(np.sum((x > 3) & (x <= 5))),
                pos_for=int(np.sum((x > 1) & (x <= 3))), incon=int(np.sum(np.abs(x) <= 1)),
                pos_against=int(np.sum((x < -1) & (x >= -3))),
                strong_against=int(np.sum((x < -3) & (x >= -5))),
                very_strong_against=int(np.sum(x < -5)))


def evidence_summaries(tag, quality=None):
    d, props = load(tag)
    z = wide(d, "lnz")
    b = -0.5 * wide(d, "bic")
    n = wide(d, "ndata")["gnfw"]
    k = wide(d, "k")
    if quality is not None:
        z, b, n, k = z.loc[quality], b.loc[quality], n.loc[quality], k.loc[quality]
    out = {}
    for m in ["nfw", "bec", "becrot"]:
        out[m] = summ(z[m] - z["gnfw"])
        okb = n > k.max(axis=1)
        out[m + "_bic"] = summ((b[m] - b["gnfw"])[okb])
    L = wide(d, "lnl_max"); c2 = wide(d, "chi2")
    if quality is not None:
        L, c2 = L.loc[quality], c2.loc[quality]
    occ = z - L
    out["occam"] = {m: float(occ[m].median()) for m in MODELS}
    for m in ["nfw", "bec", "becrot"]:
        dl = L[m] - L["gnfw"]; do = occ[m] - occ["gnfw"]; dc = c2[m] - c2["gnfw"]
        dz = z[m] - z["gnfw"]
        out[m + "_parts"] = dict(dlmax=[float(dl.quantile(q)) for q in (.25, .5, .75)],
                                 docc=[float(do.quantile(q)) for q in (.25, .5, .75)],
                                 dchi2_med=float(dc.median()), n_dchi2_gt10=int((dc > 10).sum()),
                                 n_dchi2_lt2=int((dc < 2).sum()),
                                 n_vs_and_chi=int(((dz < -5) & (dc > 10)).sum()))
    out["rot_static"] = summ(z["becrot"] - z["bec"])
    out["rot_static_bic"] = summ((b["becrot"] - b["bec"])[n > k.max(axis=1)])
    out["gnfw_nfw"] = summ(z["gnfw"] - z["nfw"])
    best = z.idxmax(axis=1)
    out["best_counts"] = {m: int((best == m).sum()) for m in MODELS}
    # "clear winner": best model beats every other by > 1 in ln Z
    srt = np.sort(z.values, axis=1)
    clear = (srt[:, -1] - srt[:, -2]) > 1
    out["clear_counts"] = {m: int(((best == m) & clear).sum()) for m in MODELS}
    out["n_clear"] = int(clear.sum())
    return out


def macro(name, val, fmt="{:.1f}"):
    NUM[name] = fmt.format(val) if not isinstance(val, str) else val


# ------------------------------------------------------------------ figures
def post_curves(name, model, tag="base", nsamp=400, rgrid=None):
    gal = M.load_galaxy(name, DATA, TAB)
    p = M.Problem(gal, model, tag)
    z = np.load(f"{RES}/{tag}/{name}__{model}.npz")
    post = z["post"][:nsamp]
    r = gal["r"] if rgrid is None else rgrid
    g2 = dict(gal)
    g2.update(r=r, v=np.interp(r, gal["r"], gal["v"]), e=np.interp(r, gal["r"], gal["e"]),
              vg=np.interp(r, gal["r"], gal["vg"]), vd=np.interp(r, gal["r"], gal["vd"]),
              vb=np.interp(r, gal["r"], gal["vb"]))
    p2 = M.Problem(g2, model, tag)
    p2.has_bulge, p2.names, p2.ndim = p.has_bulge, p.names, p.ndim
    _, _, _, vm = p2.vmodel_batch(post)
    return np.percentile(vm, [16, 50, 84], axis=0)


def fig_rotcurves(names, fname, tag="base", d=None):
    fig = plt.figure(figsize=(7.4, 3.6 * len(names) / 2))
    gs = fig.add_gridspec(2 * (len(names) // 2), 2, height_ratios=[3, 1.25] * (len(names) // 2),
                          hspace=0.0, wspace=0.22)
    z = wide(d, "lnz") if d is not None else None
    handles = {}
    for i, name in enumerate(names):
        row, colm = 2 * (i // 2), i % 2
        ax = fig.add_subplot(gs[row, colm]); ar = fig.add_subplot(gs[row + 1, colm], sharex=ax)
        gal = M.load_galaxy(name, DATA, TAB)
        r = gal["r"]
        rg = np.linspace(r.min(), r.max(), 200)
        ax.errorbar(r, gal["v"], gal["e"], fmt="o", ms=3, color="k", lw=0.8, zorder=5, label="data")
        ax.plot(r, gal["vg"], ":", color="0.45", lw=1, label="gas")
        ax.plot(r, np.sqrt(0.5) * gal["vd"], "--", color="0.45", lw=1, label=r"disk ($\Upsilon_d=0.5$)")
        if np.any(gal["vb"] != 0):
            ax.plot(r, np.sqrt(0.7) * gal["vb"], "-.", color="0.45", lw=1, label=r"bulge ($\Upsilon_b=0.7$)")
        for m in MODELS:
            lo, med, hi = post_curves(name, m, tag, rgrid=rg)
            ax.fill_between(rg, lo, hi, color=COL[m], alpha=0.18, lw=0)
            ax.plot(rg, med, color=COL[m], lw=1.3, label=LAB[m])
            _, medd, _ = post_curves(name, m, tag)
            ar.plot(r, (gal["v"] - medd) / gal["e"], "o-", ms=2.5, lw=0.7, color=COL[m])
        ar.axhline(0, color="k", lw=0.6)
        ar.set_ylim(-4.5, 4.5)
        ax.set_ylim(0, None)
        ax.text(0.04, 0.93, name, transform=ax.transAxes, va="top", fontsize=10, weight="bold")
        if colm == 0:
            ax.set_ylabel(r"$V$ (km s$^{-1}$)"); ar.set_ylabel(r"resid./$\sigma$")
        plt.setp(ax.get_xticklabels(), visible=False)
        if row + 2 >= 2 * (len(names) // 2):
            ar.set_xlabel(r"$r$ (kpc)")
        if np.any(gal["vb"] != 0) or i == 0:
            hh, ll = ax.get_legend_handles_labels()
            for h_, l_ in zip(hh, ll):
                handles.setdefault(l_, h_)
    order = ["data", "gas", r"disk ($\Upsilon_d=0.5$)", r"bulge ($\Upsilon_b=0.7$)"] + [LAB[m] for m in MODELS]
    order = [o for o in order if o in handles]
    fig.legend([handles[o] for o in order], order, loc="lower center", ncol=4, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.savefig(fname)
    plt.close(fig)


def fig_allcurves(tag, d, fname):
    names = sorted(TAB)
    z = wide(d, "lnz")
    with PdfPages(fname) as pdf:
        for a in range(0, len(names), 12):
            fig, axes = plt.subplots(4, 3, figsize=(8.0, 10.2))
            for ax, name in zip(axes.ravel(), names[a:a + 12]):
                gal = M.load_galaxy(name, DATA, TAB)
                r = gal["r"]
                ax.errorbar(r, gal["v"], gal["e"], fmt="o", ms=2.2, color="k", lw=0.6, zorder=5)
                rg = np.linspace(r.min(), r.max(), 120)
                for m in MODELS:
                    lo, med, hi = post_curves(name, m, tag, nsamp=200, rgrid=rg)
                    ax.plot(rg, med, color=COL[m], lw=1.0, label=LAB[m])
                dz = z.loc[name] - z.loc[name, "gnfw"]
                ax.set_title(f"{name}  $\\Delta\\ln Z$: N {dz['nfw']:+.1f}, B {dz['bec']:+.1f}, "
                             f"rB {dz['becrot']:+.1f}", fontsize=6.5)
                ax.set_ylim(0, None)
                ax.tick_params(labelsize=6)
            for ax in axes.ravel()[len(names[a:a + 12]):]:
                ax.axis("off")
            axes[0, 0].legend(fontsize=5.5, frameon=False, loc="lower right")
            fig.supxlabel(r"$r$ (kpc)", fontsize=8); fig.supylabel(r"$V$ (km s$^{-1}$)", fontsize=8)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def symlog_hist(ax, arrays, labels, colors, lin=1.0, lim=1200):
    edges_pos = np.concatenate([np.linspace(0, lin, 5), np.logspace(np.log10(lin), np.log10(lim), 16)[1:]])
    edges = np.concatenate([-edges_pos[::-1][:-1], edges_pos])
    for x, lab, c in zip(arrays, labels, colors):
        ax.hist(np.clip(x, -lim * 0.999, lim * 0.999), bins=edges, histtype="stepfilled",
                alpha=0.25, color=c)
        ax.hist(np.clip(x, -lim * 0.999, lim * 0.999), bins=edges, histtype="step", color=c,
                lw=1.4, label=lab)
        ax.axvline(np.median(x), color=c, lw=1.0, ls="--")
    ax.set_xscale("symlog", linthresh=lin, linscale=0.6)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xticks([-1000, -100, -10, -1, 0, 1, 10, 100, 1000])
    ax.set_xticklabels(["$-10^3$", "$-10^2$", "$-10$", "$-1$", "0", "1", "10", "$10^2$", "$10^3$"])
    ax.set_ylabel("Number of galaxies")


def fig_evidence(d, fname):
    z = wide(d, "lnz"); b = -0.5 * wide(d, "bic")
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)
    ms = ["nfw", "bec", "becrot"]
    symlog_hist(axs[0], [(z[m] - z["gnfw"]).values for m in ms],
                [LAB[m] + r" $-$ gNFW" for m in ms], [COL[m] for m in ms])
    axs[0].set_xlabel(r"$\Delta\ln Z$  (model $-$ gNFW)")
    hh, ll = axs[0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="upper center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.07))
    axs[0].set_title("(a) Bayesian evidence", fontsize=10)
    symlog_hist(axs[1], [(b[m] - b["gnfw"]).values for m in ms],
                [LAB[m] for m in ms], [COL[m] for m in ms])
    axs[1].set_xlabel(r"$-\frac{1}{2}\Delta{\rm BIC}$  (model $-$ gNFW)")
    axs[1].set_ylabel("")
    axs[1].set_title("(b) BIC approximation", fontsize=10)
    fig.tight_layout()
    fig.savefig(fname); plt.close(fig)


def fig_validation(d, fname, dyn=None):
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.7))
    ok = d.ess_is > 300
    x = (d.lnz_is - d.lnz)[ok]
    axs[0].hist(np.clip(x, -1.5, 1.5), bins=np.linspace(-1.5, 1.5, 49), color="0.35")
    axs[0].set_xlabel(r"$\ln Z_{\rm IS}-\ln Z_{\rm SMC}$"); axs[0].set_ylabel("Number of fits")
    axs[0].set_yscale("log")
    axs[0].set_title("(a) importance sampling", fontsize=9.5)
    if dyn is not None and len(dyn):
        t = (dyn.lnz_dyn - dyn.lnz) / np.sqrt(dyn.lnzerr_dyn ** 2 + dyn.lnzerr ** 2)
        axs[1].errorbar(np.arange(len(dyn)), dyn.lnz_dyn - dyn.lnz,
                        np.sqrt(dyn.lnzerr_dyn ** 2 + dyn.lnzerr ** 2), fmt="o", ms=2.5, lw=0.7,
                        color="0.25")
        axs[1].axhline(0, color="k", lw=0.7)
        axs[1].set_xlabel("fit index"); axs[1].set_ylabel(r"$\ln Z_{\rm nested}-\ln Z_{\rm SMC}$")
    axs[1].set_title("(b) nested sampling", fontsize=9.5)
    for m in MODELS:
        s = d[d.model == m]
        axs[2].scatter(s["info"], s.lnz_hm - s.lnz, s=5, color=COL[m], label=LAB[m], alpha=0.7)
    axs[2].set_xlabel(r"information $\mathcal{H}$ (nats)")
    axs[2].set_ylabel(r"$\ln Z_{\rm HM}-\ln Z_{\rm SMC}$")
    axs[2].set_xscale("log"); axs[2].set_yscale("log")
    xx = np.logspace(0, 1.8, 20); axs[2].plot(xx, xx, "k:", lw=0.8)
    axs[2].legend(frameon=False, fontsize=6.5, loc="upper left")
    axs[2].set_title("(c) harmonic-mean bias", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(fname); plt.close(fig)


def hier_alpha(tag="base", names=None):
    """Truncated-normal population model for alpha via posterior reweighting."""
    names = sorted(TAB) if names is None else names
    A = []
    for n in names:
        z = np.load(f"{RES}/{tag}/{n}__gnfw.npz")
        A.append(z["post"][:2000, 2])
    A = np.array(A)                                     # (ngal, S)
    edges = np.linspace(0.0, 1.5, 76)
    cen = 0.5 * (edges[1:] + edges[:-1])
    H = np.array([np.histogram(a, bins=edges)[0] for a in A]) / A.shape[1]   # (ngal, nbin)
    mus = np.linspace(0.0, 1.5, 151)
    sigs = np.linspace(0.02, 1.2, 119)
    L = np.zeros((len(mus), len(sigs)))
    from scipy.special import ndtr
    for i, mu in enumerate(mus):
        for j, s_ in enumerate(sigs):
            norm = ndtr((1.5 - mu) / s_) - ndtr((0.0 - mu) / s_)
            pdf = np.exp(-0.5 * ((cen - mu) / s_) ** 2) / (s_ * np.sqrt(2 * np.pi) * norm)
            L[i, j] = np.sum(np.log(H @ pdf * 1.5 + 1e-300))
    P = np.exp(L - L.max()); P /= P.sum()
    pm, ps = P.sum(1), P.sum(0)

    def q(x, p, qq):
        return float(np.interp(qq, np.cumsum(p), x))

    # derived population moments of the truncated normal, and fractions
    from scipy.stats import truncnorm as _tn
    MU, SG = np.meshgrid(mus, sigs, indexing="ij")
    a_, b_ = (0 - MU) / SG, (1.5 - MU) / SG
    pmean = _tn.mean(a_, b_, loc=MU, scale=SG)
    psd = _tn.std(a_, b_, loc=MU, scale=SG)
    f05 = _tn.cdf(0.5, a_, b_, loc=MU, scale=SG)
    fnfw = _tn.cdf(1.2, a_, b_, loc=MU, scale=SG) - _tn.cdf(0.8, a_, b_, loc=MU, scale=SG)

    def wq(v, qq):
        o = np.argsort(v.ravel()); c = np.cumsum(P.ravel()[o])
        return [float(np.interp(x, c, v.ravel()[o])) for x in qq]
    qs = (0.025, 0.16, 0.5, 0.84, 0.975)
    res = dict(mu=[q(mus, pm, v) for v in (0.16, 0.5, 0.84)],
               sig=[q(sigs, ps, v) for v in (0.16, 0.5, 0.84)],
               mu95=[q(mus, pm, 0.025), q(mus, pm, 0.975)],
               sig95=[q(sigs, ps, 0.025), q(sigs, ps, 0.975)],
               p_mu_lt1=float(pm[mus < 1.0].sum()),
               pmean=wq(pmean, qs), psd=wq(psd, qs), f05=wq(f05, qs), fnfw=wq(fnfw, qs),
               best=[float(mus[np.unravel_index(P.argmax(), P.shape)[0]]),
                     float(sigs[np.unravel_index(P.argmax(), P.shape)[1]])])
    return res, (mus, sigs, P)


def fig_alpha(d, fname, tag="base"):
    g = d[d.model == "gnfw"].set_index("name").sort_values("alpha_q50")
    res, (mus, sigs, P) = hier_alpha(tag)
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw=dict(width_ratios=[1.7, 1]))
    x = np.arange(len(g))
    axs[0].vlines(x, g.alpha_q025, g.alpha_q975, color="0.75", lw=0.6)
    axs[0].vlines(x, g.alpha_q16, g.alpha_q84, color="#d62728", lw=1.0)
    axs[0].plot(x, g.alpha_q50, ".", ms=2.5, color="k")
    axs[0].axhline(1, color="#1f77b4", ls="--", lw=1, label=r"NFW ($\alpha=1$)")
    axs[0].axhline(0, color="k", ls=":", lw=0.8, label=r"core ($\alpha=0$)")
    axs[0].set_xlabel("galaxy (sorted by posterior median)"); axs[0].set_ylabel(r"$\alpha$")
    axs[0].set_ylim(-0.05, 1.55); axs[0].legend(frameon=False, loc="upper left")
    axs[0].set_title("(a) per-galaxy posteriors", fontsize=10)
    from scipy.stats import truncnorm as _tn
    rng = np.random.default_rng(1)
    flat = rng.choice(P.size, size=400, p=P.ravel())
    ii, jj = np.unravel_index(flat, P.shape)
    xs = np.linspace(0, 1.5, 200)
    dens = np.array([_tn.pdf(xs, (0 - mus[i]) / sigs[j], (1.5 - mus[i]) / sigs[j], loc=mus[i], scale=sigs[j])
                     for i, j in zip(ii, jj)])
    lo, med, hi = np.percentile(dens, [16, 50, 84], axis=0)
    axs[1].fill_between(xs, lo, hi, color="#d62728", alpha=0.3, lw=0)
    axs[1].plot(xs, med, color="#d62728", lw=1.5, label="population model")
    axs[1].hist(g.alpha_q50, bins=np.linspace(0, 1.5, 16), density=True, histtype="step", color="0.4",
                lw=1, label="posterior medians")
    axs[1].axvline(1, color="#1f77b4", ls="--", lw=1)
    axs[1].set_xlabel(r"$\alpha$"); axs[1].set_ylabel("probability density")
    axs[1].set_xlim(0, 1.5); axs[1].legend(frameon=False, fontsize=7.5)
    axs[1].set_title("(b) population distribution", fontsize=10)
    fig.tight_layout()
    fig.savefig(fname); plt.close(fig)
    return res


def fig_rotation(d, fname):
    z = wide(d, "lnz")
    r = d[d.model == "becrot"].set_index("name")
    dz = z["becrot"] - z["bec"]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
    symlog_hist(axs[0], [dz.values], ["rotating $-$ static"], [COL["becrot"]], lim=200)
    axs[0].set_xticks([-100, -10, -1, 0, 1, 10, 100])
    axs[0].set_xticklabels(["$-10^2$", "$-10$", "$-1$", "0", "1", "10", "$10^2$"])
    axs[0].set_xlabel(r"$\ln Z_{\rm rot}-\ln Z_{\rm static}$")
    axs[0].set_title("(a) paired evidence difference", fontsize=10)
    s = r.loc[dz.sort_values().index]
    x = np.arange(len(s))
    axs[1].vlines(x, s.omega_q025, s.omega_q975, color="0.75", lw=0.6)
    axs[1].vlines(x, s.omega_q16, s.omega_q84, color=COL["becrot"], lw=1.0)
    axs[1].plot(x, s.omega_q50, ".", ms=2.5, color="k")
    axs[1].axhline(M.OMEGA_MAX, color="k", ls=":", lw=0.8)
    axs[1].axhline(M.OMEGA_MAX / 2, color="0.5", ls="--", lw=0.8)
    axs[1].set_xlabel(r"galaxy (sorted by $\ln Z_{\rm rot}-\ln Z_{\rm static}$)")
    axs[1].set_ylabel(r"$\Omega$"); axs[1].set_ylim(0, 0.36)
    axs[1].set_title(r"(b) posterior of $\Omega$", fontsize=10)
    fig.tight_layout()
    fig.savefig(fname); plt.close(fig)


def fig_trends(d, props, fname):
    z = wide(d, "lnz")
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.8), sharey=True)
    y = z["bec"] - z["gnfw"]
    g = d[d.model == "gnfw"].set_index("name")
    xs = {"ext": props.rmax / props.Rdisk, "alpha": g.alpha_q50, "L36": props.L36}
    labs = {"ext": r"$r_{\rm max}/R_{\rm d}$", "alpha": r"gNFW slope $\alpha$ (posterior median)",
            "L36": r"$L_{[3.6]}$ ($10^9\,L_\odot$)"}
    out = {}
    for ax, col in zip(axs, ["ext", "alpha", "L36"]):
        xv = xs[col].loc[y.index]
        ax.scatter(xv, y, s=6, color=COL["bec"], alpha=0.8)
        if col != "alpha":
            ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1.0, linscale=0.6)
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xlabel(labs[col])
        rho, pv = spearmanr(xv, y)
        out[col] = (float(rho), float(pv))
        ax.text(0.04, 0.05, rf"$\rho_s={rho:+.2f}$", transform=ax.transAxes, fontsize=9)
    axs[0].set_ylabel(r"$\ln Z_{\rm BEC}-\ln Z_{\rm gNFW}$")
    axs[0].set_yticks([-1000, -100, -10, -1, 0, 1, 10])
    axs[0].set_yticklabels(["$-10^3$", "$-10^2$", "$-10$", "$-1$", "0", "1", "10"])
    fig.tight_layout()
    fig.savefig(fname); plt.close(fig)
    return out


def fig_corner(names, pair, fname, tag="base"):
    import corner
    m_free, m_fix, extra, val = pair
    fig_all = []
    lab = {"logm": r"$\log M_{200}$", "logc": r"$\log c$", "alpha": r"$\alpha$",
           "logrho": r"$\log\rho_c$", "R": r"$R$ (kpc)", "omega": r"$\Omega$",
           "logyd": r"$\log\Upsilon_d$", "logyb": r"$\log\Upsilon_b$"}
    fig, big = plt.subplots(1, len(names), figsize=(7.6, 3.9))
    plt.close(fig)
    figs = []
    for name in names:
        gal = M.load_galaxy(name, DATA, TAB)
        pf = M.Problem(gal, m_free, tag); px = M.Problem(gal, m_fix, tag)
        A = np.load(f"{RES}/{tag}/{name}__{m_free}.npz")["post"]
        B = np.load(f"{RES}/{tag}/{name}__{m_fix}.npz")["post"]
        cols = [n for n in pf.names if n != extra] + [extra]
        Xa = np.column_stack([A[:, pf.names.index(n)] for n in cols])
        Xb = np.column_stack([B[:, px.names.index(n)] for n in cols[:-1]])
        rng = []
        for i in range(Xa.shape[1]):
            both = np.concatenate([Xa[:, i], Xb[:, i]]) if i < Xb.shape[1] else Xa[:, i]
            lo, hi = np.percentile(both, [0.3, 99.7]); pad = 0.06 * (hi - lo)
            rng.append((lo - pad, hi + pad))
        f = corner.corner(Xa, labels=[lab[n] for n in cols], color="#d62728", bins=30, smooth=1.0,
                          range=rng, plot_datapoints=False, fill_contours=True,
                          levels=(0.393, 0.865), label_kwargs=dict(fontsize=12),
                          hist_kwargs=dict(density=True), max_n_ticks=3)
        nd = Xa.shape[1]
        axes = np.array(f.axes).reshape(nd, nd)
        from scipy.ndimage import gaussian_filter
        for i in range(nd - 1):
            axes[i, i].hist(Xb[:, i], bins=30, range=rng[i], histtype="step", color="#1f77b4",
                            ls="--", density=True)
            for j in range(i):
                corner.hist2d(Xb[:, j], Xb[:, i], ax=axes[i, j], color="#1f77b4", bins=30, smooth=1.0,
                              range=[rng[j], rng[i]], plot_datapoints=False, plot_density=False,
                              fill_contours=False, levels=(0.393, 0.865),
                              contour_kwargs=dict(linestyles="--", linewidths=1.1))
        for j in range(nd - 1):
            axes[nd - 1, j].axhline(val, color="#1f77b4", ls="--", lw=1.1)
        axes[nd - 1, nd - 1].axvline(val, color="#1f77b4", ls="--", lw=1.1)
        for ax in f.axes:
            ax.tick_params(labelsize=9)
        for i in range(nd):
            for j in range(nd):
                if j > 0 or i == 0:
                    axes[i, j].set_yticklabels([])
                if i < nd - 1:
                    axes[i, j].set_xticklabels([])
        f.suptitle(name, fontsize=13, y=1.0)
        fn = fname.replace(".pdf", f"_{name}.pdf")
        f.savefig(fn); plt.close(f)
        figs.append(fn)
    return figs


def per_galaxy_table(d, props, fname_tex, fname_csv):
    z = wide(d, "lnz"); e = wide(d, "lnzerr"); c2 = wide(d, "chi2"); n = wide(d, "ndata")["gnfw"]
    k = wide(d, "k")
    g = d[d.model == "gnfw"].set_index("name"); r = d[d.model == "becrot"].set_index("name")
    rows = []
    for name in sorted(z.index):
        row = dict(Galaxy=name, Q=int(props.loc[name, "Q"]), N=int(n[name]), rmax_kpc=float(props.loc[name, "rmax"]),
                   lnZ_gNFW=z.loc[name, "gnfw"], err_gNFW=e.loc[name, "gnfw"])
        for m in ["nfw", "bec", "becrot"]:
            row[f"dlnZ_{m}"] = z.loc[name, m] - z.loc[name, "gnfw"]
            row[f"err_{m}"] = np.hypot(e.loc[name, m], e.loc[name, "gnfw"])
        row["dlnZ_rot_static"] = z.loc[name, "becrot"] - z.loc[name, "bec"]
        for m in MODELS:
            row[f"chi2_{m}"] = c2.loc[name, m]; row[f"k_{m}"] = int(k.loc[name, m])
        row["alpha_med"] = g.loc[name, "alpha_q50"]; row["alpha_lo"] = g.loc[name, "alpha_q16"]
        row["alpha_hi"] = g.loc[name, "alpha_q84"]
        row["Omega_med"] = r.loc[name, "omega_q50"]
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(fname_csv, index=False, float_format="%.3f")
    with open(fname_tex, "w") as f:
        for _, t in T.iterrows():
            nm = t.Galaxy.replace("_", r"\_")
            f.write(f"{nm} & {t.Q} & {t.N} & {t.rmax_kpc:.1f} & {t.lnZ_gNFW:.1f} & {t.dlnZ_nfw:+.1f} & {t.dlnZ_bec:+.1f} & "
                    f"{t.dlnZ_becrot:+.1f} & {t.dlnZ_rot_static:+.1f} & "
                    f"{t.chi2_gnfw:.1f} & ${t.alpha_med:.2f}_{{-{t.alpha_med - t.alpha_lo:.2f}}}^{{+{t.alpha_hi - t.alpha_med:.2f}}}$ \\\\\n")
    return T


def ppc(tag="base", nsamp=1000):
    """Posterior predictive p-value of chi^2 for every fit.  For Gaussian errors the
    replicated chi^2 at fixed parameters follows a chi^2_N distribution, so
    p = < P(chi^2_N > chi^2_obs(theta)) >_posterior."""
    from scipy.stats import chi2 as _c2
    rows = []
    for name in sorted(TAB):
        gal = M.load_galaxy(name, DATA, TAB)
        for m in MODELS:
            p = M.Problem(gal, m, tag)
            post = np.load(f"{RES}/{tag}/{name}__{m}.npz")["post"][:nsamp]
            r, v, e, vm = p.vmodel_batch(post)
            c = np.sum(((v - vm) / e) ** 2, axis=1)
            rows.append(dict(name=name, model=m, ppp=float(np.mean(_c2.sf(c, len(gal["r"]))))))
    return pd.DataFrame(rows)


def sampler_stats(tag="base"):
    st, nc = [], []
    for f in glob.glob(f"{RES}/{tag}/*.json"):
        o = json.load(open(f)); st.append(o["nstage"]); nc.append(o["ncall"])
    return float(np.median(st)), float(np.median(nc)), int(np.max(st))


def bound_counts(d, tag="base"):
    pri = M.PRIOR_SETS[tag]; out = {}
    for par, models in [("logm", ["nfw", "gnfw"]), ("logc", ["nfw", "gnfw"]), ("logrho", ["bec", "becrot"]),
                        ("R", ["bec", "becrot"])]:
        lo, hi = pri[par]; w = 0.03 * (hi - lo)
        for m in models:
            x = d[d.model == m]
            out[(par, m)] = (int((x[f"{par}_q16"] < lo + w).sum()), int((x[f"{par}_q84"] > hi - w).sum()))
    return out
