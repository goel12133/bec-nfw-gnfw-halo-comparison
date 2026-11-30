"""Halo models, priors and likelihood for the SPARC halo-comparison reanalysis.

Units: kpc, km/s, Msun.  Densities for the BEC models are quoted in g/cm^3.
"""
import numpy as np
from scipy.special import hyp2f1, ndtri
from scipy.optimize import brentq

G = 4.30091e-6            # kpc km^2 s^-2 Msun^-1
H0 = 73.0                 # km/s/Mpc (SPARC Hubble-flow distances assume 73)
DELTA = 200.0
RHO_CRIT = 3.0 * (H0 / 1000.0) ** 2 / (8.0 * np.pi * G)     # Msun / kpc^3
GCM3_TO_MSUN_KPC3 = 1.0 / (1.98847e33 / (3.0856775814913673e21) ** 3)
OMEGA2_MAX = 0.109        # slow-rotation limit adopted by Craciun & Harko (2020)
OMEGA_MAX = float(np.sqrt(OMEGA2_MAX))


def r200_of(m200):
    return (m200 / (4.0 / 3.0 * np.pi * DELTA * RHO_CRIT)) ** (1.0 / 3.0)


# ---------------------------------------------------------------- NFW / gNFW
def _mu_nfw(x):
    return np.log1p(x) - x / (1.0 + x)


def _mu_gnfw(x, alpha):
    """int_0^x t^(2-alpha) (1+t)^(alpha-3) dt  (closed form)."""
    a = 3.0 - alpha
    return x ** a / a * hyp2f1(a, a, a + 1.0, -x)


def v2_nfw(r, logm, logc):
    m = 10.0 ** logm
    c = 10.0 ** logc
    r200 = r200_of(m)
    x = c * r / r200
    return G * m / r * _mu_nfw(x) / _mu_nfw(c)


def v2_gnfw(r, logm, logc, alpha):
    m = 10.0 ** logm
    c = 10.0 ** logc            # c = r200 / r_s
    r200 = r200_of(m)
    x = c * r / r200
    return G * m / r * _mu_gnfw(x, alpha) / _mu_gnfw(c, alpha)


# ---------------------------------------------------------------- BEC
def _bec_bracket(xi, om2):
    """(1-Om^2)(sin xi/xi - cos xi) + Om^2 xi^2/3 ; M(r) = 4 rho_c R^3/pi^2 * xi * bracket."""
    return (1.0 - om2) * (np.sin(xi) / xi - np.cos(xi)) + om2 * xi * xi / 3.0


def xi_boundary(om2):
    """Radius (in units of R/pi) where the angle-averaged density
    (1-Om^2) sin(xi)/xi + Om^2 first vanishes.  xi = pi for Om = 0."""
    if om2 <= 0.0:
        return np.pi
    f = lambda xi: (1.0 - om2) * np.sin(xi) + om2 * xi
    return brentq(f, np.pi, 4.4934094579)      # f changes sign for Om^2 < 0.178


_OM2_GRID = np.linspace(0.0, OMEGA2_MAX * 1.0001, 400)
_XIH_GRID = np.array([xi_boundary(o) for o in _OM2_GRID])


def v2_bec(r, logrho, R, omega=0.0):
    """Circular velocity^2 of the (slowly rotating) Thomas-Fermi BEC halo.

    Inside the boundary xi_h the Craciun & Harko (2020) Eq. (40) expression is
    used; outside, the density is zero and the curve is Keplerian.
    """
    rho = 10.0 ** logrho * GCM3_TO_MSUN_KPC3
    om2 = omega * omega
    R = max(R, 1e-6)
    xi_h = np.interp(om2, _OM2_GRID, _XIH_GRID)
    xi = np.pi * r / R
    pref = 4.0 * G * rho * R * R / np.pi
    inside = pref * _bec_bracket(np.minimum(xi, xi_h), om2)
    return np.where(xi <= xi_h, inside, inside * xi_h / xi)


def bec_mass(logrho, R, omega=0.0):
    rho = 10.0 ** logrho * GCM3_TO_MSUN_KPC3
    om2 = omega * omega
    xi_h = np.interp(om2, _OM2_GRID, _XIH_GRID)
    return 4.0 * rho * R ** 3 / np.pi ** 2 * xi_h * _bec_bracket(xi_h, om2)


# ---------------------------------------------------------------- priors
PRIOR_SETS = {
    # baseline for the revised paper
    "base": dict(logm=(8.0, 13.0), logc=(0.0, 1.7), alpha=(0.0, 1.5),
                 logrho=(-26.0, -22.0), R=(0.0, 100.0), omega=(0.0, OMEGA_MAX),
                 ml_sig=0.1, free_di=False),
    # priors of the original submission (except the slow-rotation limit)
    "orig": dict(logm=(8.0, 13.0), logc=(0.3, 1.0), alpha=(0.0, 1.5),
                 logrho=(-26.0, -22.0), R=(0.0, 30.0), omega=(0.0, OMEGA_MAX),
                 ml_sig=0.1, free_di=False),
    # broader stellar mass-to-light priors
    "ml02": dict(logm=(8.0, 13.0), logc=(0.0, 1.7), alpha=(0.0, 1.5),
                 logrho=(-26.0, -22.0), R=(0.0, 100.0), omega=(0.0, OMEGA_MAX),
                 ml_sig=0.2, free_di=False),
    # distance and inclination marginalised with Gaussian priors
    "di": dict(logm=(8.0, 13.0), logc=(0.0, 1.7), alpha=(0.0, 1.5),
               logrho=(-26.0, -22.0), R=(0.0, 100.0), omega=(0.0, OMEGA_MAX),
               ml_sig=0.1, free_di=True),
}
PRIOR_SETS["om03"] = dict(PRIOR_SETS["base"], omega=(0.0, float(np.sqrt(0.03))))
PRIOR_SETS["legacy"] = dict(logm=(8.0, 13.0), logc=(0.3, 1.0), alpha=(0.0, 1.5),
                            logrho=(-26.0, -22.0), R=(0.0, 30.0), omega=(0.0, 1.0),
                            ml_sig=0.1, free_di=False, legacy=True)
HALO_PARAMS = {
    "nfw": ["logm", "logc"],
    "gnfw": ["logm", "logc", "alpha"],
    "bec": ["logrho", "R"],
    "becrot": ["logrho", "R", "omega"],
}
ML_MEAN = {"logyd": -0.3, "logyb": -0.15}     # Upsilon_d = 0.5, Upsilon_b = 0.7


class Problem:
    """One galaxy + one halo model + one prior set."""

    def __init__(self, gal, model, prior_set="base"):
        self.gal, self.model, self.pset = gal, model, prior_set
        self.pri = PRIOR_SETS[prior_set]
        self.halo = HALO_PARAMS[model]
        self.names = list(self.halo) + ["logyd"]
        self.has_bulge = bool(np.any(gal["vb"] != 0.0))
        if self.has_bulge:
            self.names.append("logyb")
        self.free_di = self.pri["free_di"]
        if self.free_di:
            self.names += ["dist", "inc"]
        self.ndim = len(self.names)
        g = gal
        self.r, self.v, self.e = g["r"], g["v"], g["e"]
        self.legacy = bool(self.pri.get("legacy", False))
        self.sg = np.sign(g["vg"]) * g["vg"] ** 2
        if self.legacy and model != "gnfw":
            self.sg = g["vg"] ** 2          # unsigned gas, as in the submitted code
        self.sd = np.sign(g["vd"]) * g["vd"] ** 2
        self.sb = np.sign(g["vb"]) * g["vb"] ** 2
        self.lognorm = -np.sum(np.log(self.e)) - 0.5 * len(self.r) * np.log(2 * np.pi)

    # unit cube -> parameters
    def ptform(self, u):
        x = np.empty(self.ndim)
        i = 0
        for n in self.halo:
            lo, hi = self.pri[n]
            x[i] = lo + (hi - lo) * u[i]
            i += 1
        x[i] = ML_MEAN["logyd"] + self.pri["ml_sig"] * ndtri(u[i]); i += 1
        if self.has_bulge:
            x[i] = ML_MEAN["logyb"] + self.pri["ml_sig"] * ndtri(u[i]); i += 1
        if self.free_di:
            g = self.gal
            # truncated Gaussians: D > 0, 5 < inc < 90 deg
            x[i] = _trunc_norm(u[i], g["D"], g["eD"], 0.05 * g["D"], 5.0 * g["D"]); i += 1
            x[i] = _trunc_norm(u[i], g["inc"], g["einc"], 5.0, 90.0); i += 1
        return x

    def halo_v2(self, r, x):
        h = x[: len(self.halo)]
        if self.model == "nfw":
            return v2_nfw(r, *h)
        if self.model == "gnfw":
            return v2_gnfw(r, *h)
        if self.model == "bec":
            return v2_bec(r, h[0], h[1], 0.0)
        return v2_bec(r, *h)

    def components(self, x):
        """Return r, vobs, err, v2_bar, v2_halo after distance/inclination scaling."""
        i = len(self.halo)
        yd = 10.0 ** x[i]; i += 1
        yb = 1.0
        if self.has_bulge:
            yb = 10.0 ** x[i]; i += 1
        r, v, e = self.r, self.v, self.e
        fd = 1.0
        if self.free_di:
            g = self.gal
            fd = x[i] / g["D"]
            fi = np.sin(np.radians(g["inc"])) / np.sin(np.radians(x[i + 1]))
            r = r * fd
            v = v * fi
            e = e * fi
        bar = fd * (self.sg + yd * self.sd + yb * self.sb)
        return r, v, e, bar, self.halo_v2(r, x)

    def vmodel(self, x):
        if self.legacy:
            r, v, e, vm = self.vmodel_batch(np.atleast_2d(np.asarray(x, float)))
            return r[0], v[0], e[0], vm[0]
        r, v, e, bar, halo = self.components(x)
        return r, v, e, np.sqrt(np.clip(bar + halo, 0.0, None))

    def loglike(self, x):
        r, v, e, vm = self.vmodel(x)
        if not np.all(np.isfinite(vm)):
            return -1e300
        if self.free_di:
            return -0.5 * np.sum(((v - vm) / e) ** 2) - np.sum(np.log(e)) \
                - 0.5 * len(r) * np.log(2 * np.pi)
        return -0.5 * np.sum(((v - vm) / e) ** 2) + self.lognorm

    def chi2(self, x):
        r, v, e, vm = self.vmodel(x)
        return float(np.sum(((v - vm) / e) ** 2))


def _trunc_norm(u, mu, sig, lo, hi):
    from scipy.special import ndtr
    a, b = ndtr((lo - mu) / sig), ndtr((hi - mu) / sig)
    return mu + sig * ndtri(a + u * (b - a))


# ---------------------------------------------------------------- data
def load_table1(path):
    out = {}
    with open(path) as f:
        lines = f.read().splitlines()
    start = max(i for i, l in enumerate(lines) if l.startswith("-----")) + 1
    for l in lines[start:]:
        if not l.strip():
            continue
        t = l.split()
        if len(t) < 18:
            continue
        out[t[0]] = dict(T=int(t[1]), D=float(t[2]), eD=float(t[3]), fD=int(t[4]),
                         inc=float(t[5]), einc=float(t[6]), L36=float(t[7]),
                         Reff=float(t[9]), SBeff=float(t[10]), Rdisk=float(t[11]),
                         SBdisk=float(t[12]), MHI=float(t[13]), Vflat=float(t[15]),
                         Q=int(t[17]))
    return out


def load_galaxy(name, datadir, table1=None):
    d = np.genfromtxt(f"{datadir}/Rotmod_LTG/{name}_rotmod.dat")
    g = dict(name=name, r=d[:, 0], v=d[:, 1], e=d[:, 2], vg=d[:, 3], vd=d[:, 4], vb=d[:, 5])
    if table1 is not None:
        g.update(table1[name])
    return g


# ======================================================================
# Vectorised (batched) versions used by the SMC sampler
# ======================================================================
_LX0, _LX1, _DLX = -14.0, 12.0, 0.005
_A0, _A1, _DA = 0.0, 1.5, 0.0025
_lx = np.arange(_LX0, _LX1 + 0.5 * _DLX, _DLX)
_al = np.arange(_A0, _A1 + 0.5 * _DA, _DA)
_aa = 3.0 - _al[None, :]
_F = np.log(hyp2f1(_aa, _aa, _aa + 1.0, -np.exp(_lx)[:, None]))   # ln 2F1, (nlx, nalpha)


def _ln_mu_gnfw(lnx, alpha):
    """ln of int_0^x t^(2-a)(1+t)^(a-3) dt by bilinear interpolation of a table."""
    fx = np.clip((lnx - _LX0) / _DLX, 0.0, len(_lx) - 1.000001)
    fa = np.clip((alpha - _A0) / _DA, 0.0, len(_al) - 1.000001)
    ix = fx.astype(np.int64); tx = fx - ix
    ia = fa.astype(np.int64); ta = fa - ia
    f = ((1 - tx) * (1 - ta) * _F[ix, ia] + tx * (1 - ta) * _F[ix + 1, ia]
         + (1 - tx) * ta * _F[ix, ia + 1] + tx * ta * _F[ix + 1, ia + 1])
    a = 3.0 - alpha
    return f + a * lnx - np.log(a)


def _batch_halo_v2(model, r, H, legacy=False):
    """r: (N, n) radii; H: (N, nh) halo parameters -> v^2 (N, n)."""
    if model in ("nfw", "gnfw"):
        m = 10.0 ** H[:, 0:1]
        c = 10.0 ** H[:, 1:2]
        r200 = r200_of(m)
        x = c * r / r200
        if model == "nfw":
            return G * m / r * _mu_nfw(x) / _mu_nfw(c)
        al = H[:, 2:3]
        lnratio = _ln_mu_gnfw(np.log(x), al + 0.0 * x) - _ln_mu_gnfw(np.log(c), al)
        return G * m / r * np.exp(lnratio)
    rho = 10.0 ** H[:, 0:1] * GCM3_TO_MSUN_KPC3
    R = np.maximum(H[:, 1:2], 1e-6)
    om2 = H[:, 2:3] ** 2 if model == "becrot" else np.zeros_like(R)
    xi = np.pi * r / R
    if legacy:      # submitted code: formula applied at all radii, no boundary
        return np.clip(4.0 * G * rho * R * R / np.pi * _bec_bracket(xi, om2), 0.0, None)
    xi_h = np.interp(om2, _OM2_GRID, _XIH_GRID)
    xin = np.minimum(xi, xi_h)
    inside = 4.0 * G * rho * R * R / np.pi * _bec_bracket(xin, om2)
    return inside * xin / xi          # = inside for xi<=xi_h, Keplerian beyond


def _problem_ptform_batch(self, U):
    X = np.empty_like(U)
    i = 0
    for n in self.halo:
        lo, hi = self.pri[n]
        X[:, i] = lo + (hi - lo) * U[:, i]; i += 1
    X[:, i] = ML_MEAN["logyd"] + self.pri["ml_sig"] * ndtri(U[:, i]); i += 1
    if self.has_bulge:
        X[:, i] = ML_MEAN["logyb"] + self.pri["ml_sig"] * ndtri(U[:, i]); i += 1
    if self.free_di:
        from scipy.special import ndtr
        g = self.gal
        for mu, sig, lo, hi in ((g["D"], g["eD"], 0.05 * g["D"], 5.0 * g["D"]),
                                (g["inc"], g["einc"], 5.0, 90.0)):
            a, b = ndtr((lo - mu) / sig), ndtr((hi - mu) / sig)
            X[:, i] = mu + sig * ndtri(a + U[:, i] * (b - a)); i += 1
    return X


def _problem_vmodel_batch(self, X):
    nh = len(self.halo)
    i = nh
    yd = 10.0 ** X[:, i:i + 1]; i += 1
    yb = 1.0
    if self.has_bulge:
        yb = 10.0 ** X[:, i:i + 1]; i += 1
    r = np.broadcast_to(self.r[None, :], (len(X), len(self.r)))
    v, e = self.v[None, :], self.e[None, :]
    fd = 1.0
    if self.free_di:
        g = self.gal
        fd = X[:, i:i + 1] / g["D"]
        fi = np.sin(np.radians(g["inc"])) / np.sin(np.radians(X[:, i + 1:i + 2]))
        r = r * fd
        v = v * fi
        e = e * fi
    bar = fd * (self.sg[None, :] + yd * self.sd[None, :] + yb * self.sb[None, :])
    halo = _batch_halo_v2(self.model, r, X[:, :nh], self.legacy)
    vm = np.sqrt(np.clip(bar + halo, 0.0, None))
    return r, v, e, vm


def _problem_loglike_batch(self, X):
    r, v, e, vm = self.vmodel_batch(X)
    ll = -0.5 * np.sum(((v - vm) / e) ** 2, axis=1)
    if self.free_di:
        ll = ll - np.sum(np.log(e), axis=1) - 0.5 * len(self.r) * np.log(2 * np.pi)
    else:
        ll = ll + self.lognorm
    return np.where(np.isfinite(ll), ll, -1e300)


Problem.ptform_batch = _problem_ptform_batch
Problem.vmodel_batch = _problem_vmodel_batch
Problem.loglike_batch = _problem_loglike_batch


def _problem_coords(self):
    """Sampler coordinates: unit interval for uniform priors, standard-normal
    deviate for Gaussian priors.  Returns (gauss mask, lo, hi)."""
    gauss, lo, hi = [], [], []
    for n in self.names:
        if n in self.pri:
            gauss.append(False); lo.append(0.0); hi.append(1.0)
        elif n in ("logyd", "logyb"):
            gauss.append(True); lo.append(-np.inf); hi.append(np.inf)
        else:
            g = self.gal
            mu, sig, a, b = ((g["D"], g["eD"], 0.05 * g["D"], 5.0 * g["D"]) if n == "dist"
                             else (g["inc"], g["einc"], 5.0, 90.0))
            gauss.append(True); lo.append((a - mu) / sig); hi.append((b - mu) / sig)
    return np.array(gauss), np.array(lo), np.array(hi)


def _problem_from_coords(self, Y):
    X = np.empty_like(Y)
    for i, n in enumerate(self.names):
        if n in self.pri:
            lo, hi = self.pri[n]
            X[:, i] = lo + (hi - lo) * Y[:, i]
        elif n in ("logyd", "logyb"):
            X[:, i] = ML_MEAN[n] + self.pri["ml_sig"] * Y[:, i]
        elif n == "dist":
            X[:, i] = self.gal["D"] + self.gal["eD"] * Y[:, i]
        else:
            X[:, i] = self.gal["inc"] + self.gal["einc"] * Y[:, i]
    return X


Problem.coords = _problem_coords
Problem.from_coords = _problem_from_coords
