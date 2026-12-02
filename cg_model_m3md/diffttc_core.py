"""
DiffTTC core for the CG water trainer (plan sections 6-7): phase free-energy reweighting, BAR offset
updates and the coexistence residual.

Conventions (plan section 6): Delta mu = mu_liq - mu_ice (per bead, kJ/mol); ice is more stable when it is
positive; it vanishes at coexistence. Each phase alpha is sampled in a FIXED cell (NVT) at T*; for a
temperature-independent potential the Helmholtz change of that phase between potentials is
    Delta F_alpha(theta_0 -> theta) = C_alpha + delta F_alpha(eta -> theta)
    delta F_alpha(eta -> theta)     = -kT log < exp(-beta (U_theta - U_eta)) >_eta          (reweighting)
    C_alpha = F_alpha(eta) - F_alpha(theta_0)        (cumulative offset, updated by BAR at each resampling;
                                                      never reset when the sampling reference changes)
    r_theta = Delta mu_theta0(T*) + Delta F_L / N_L - Delta F_I / N_I                   (per bead)
Loss term: lambda_mu * (r_theta / s_mu)^2. Gradients flow through U_theta on the stored snapshots only.
"""
import numpy as onp
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

import jax.numpy as jnp
from jax.scipy.special import logsumexp as jlogsumexp


def delta_f_reweight(u_theta, u_eta, kT):
    """-kT log mean exp(-(U_theta - U_eta)/kT), total kJ/mol (jax, differentiable)."""
    x = -(u_theta - u_eta) / kT
    return -kT * (jlogsumexp(x) - jnp.log(x.shape[0]))


def exp_estimates(du_f, du_r, kT):
    """Zwanzig estimates of F1 - F0: forward from samples of 0 (du_f = U1 - U0), reverse from samples of 1
    (du_r = U0 - U1)."""
    n_f, n_r = len(du_f), len(du_r)
    fwd = -kT * (logsumexp(-onp.asarray(du_f) / kT) - onp.log(n_f))
    rev = kT * (logsumexp(-onp.asarray(du_r) / kT) - onp.log(n_r))
    return float(fwd), float(rev)


def _bar_solve(du_f, du_r, kT):
    b = 1.0 / kT
    m = onp.log(len(du_f) / len(du_r))

    def g(df):
        # Bennett: sum_F fermi(b(du_f - dF) + M) = sum_R fermi(b(du_r + dF) - M), fermi(x) = 1/(1+e^x)
        return onp.sum(expit(-(b * (du_f - df) + m))) - onp.sum(expit(-(b * (du_r + df) - m)))

    fwd, rev = exp_estimates(du_f, du_r, kT)
    lo, hi = min(fwd, rev) - 5 * kT, max(fwd, rev) + 5 * kT
    for _ in range(60):
        if g(lo) < 0 < g(hi):
            break
        lo -= 10 * kT
        hi += 10 * kT
    return float(brentq(g, lo, hi, xtol=1e-10 * kT))


def bar(du_f, du_r, kT, n_boot=200, block=10, seed=0):
    """BAR estimate of F1 - F0 (kJ/mol) with a moving-block bootstrap standard error (consecutive MD frames
    are correlated; blocks of `block` frames). Returns (dF, se, exp_forward, exp_reverse)."""
    du_f, du_r = onp.asarray(du_f, float), onp.asarray(du_r, float)
    df = _bar_solve(du_f, du_r, kT)
    rng = onp.random.default_rng(seed)

    def resample(x):
        nb = max(1, len(x) // block)
        starts = rng.integers(0, len(x) - block + 1, nb)
        return onp.concatenate([x[s:s + block] for s in starts])

    boots = [_bar_solve(resample(du_f), resample(du_r), kT) for _ in range(n_boot)]
    fwd, rev = exp_estimates(du_f, du_r, kT)
    return df, float(onp.std(boots, ddof=1)), fwd, rev


class PhaseOffset:
    """Cumulative free-energy offset C = F(eta) - F(theta_0) of one phase (total kJ/mol) and its variance."""

    def __init__(self, n_beads):
        self.n = n_beads
        self.c = 0.0
        self.var = 0.0
        self.history = []          # (epoch, dF, se, exp_fwd, exp_rev)

    def update(self, epoch, df, se, fwd, rev):
        self.c += df
        self.var += se ** 2
        self.history.append((epoch, df, se, fwd, rev))

    def state(self):
        return {'n_beads': self.n, 'c_total': self.c, 'c_se': float(onp.sqrt(self.var)),
                'history': self.history}

    @classmethod
    def from_state(cls, st):
        o = cls(st['n_beads'])
        o.c, o.var, o.history = st['c_total'], st['c_se'] ** 2, [tuple(h) for h in st['history']]
        return o


def residual(anchor_dmu, off_l, df_l, off_i, df_i):
    """r_theta per bead (kJ/mol): anchor + (C_L + dF_L)/N_L - (C_I + dF_I)/N_I."""
    return anchor_dmu + (off_l.c + df_l) / off_l.n - (off_i.c + df_i) / off_i.n


class UncertaintyWeights:
    """Homoscedastic uncertainty weighting of the objectives (Kendall, Gal & Cipolla 2018; GradCG
    uncertaintyweightedloss):  L_tot = sum_i exp(-s_i) L_i + s_i,  s_i = log sigma_i^2.
    The potential receives sum_i exp(-s_i) grad L_i; the s_i follow dL_tot/ds_i = 1 - exp(-s_i) L_i with their own
    Adam (the potential's lr would leave them frozen), so exp(-s_i) L_i -> 1 at equilibrium. A floor f_i > 0 bounds
    s_i >= log f_i (sigma_i^2 no smaller than the objective's noise level), which caps the weight of an objective
    that reaches its noise floor; f_i = 0 leaves s_i unbounded (plain GradCG form). A ceiling c_i > 0 bounds
    s_i <= log c_i (sigma_i^2 no larger than a tolerance): an objective far from its target then keeps weight
    >= 1/c_i instead of being down-weighted to 1/L_i (the data initialisation alone makes each tolerance equal to
    the starting error)."""

    def __init__(self, names, lr, b1=0.9, b2=0.99, eps=1e-8):
        self.names = list(names)
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        n = len(self.names)
        self.s, self.m, self.v, self.t = onp.zeros(n), onp.zeros(n), onp.zeros(n), 0

    def _vec(self, d):
        return onp.array([float(d[k]) for k in self.names])

    def _bounds(self, floors, ceilings=None):
        f = self._vec(floors)
        c = onp.array([float((ceilings or {}).get(k, 0.0)) for k in self.names])
        lo = onp.where(f > 0, onp.log(onp.where(f > 0, f, 1.0)), -onp.inf)
        hi = onp.where(c > 0, onp.log(onp.where(c > 0, c, 1.0)), onp.inf)
        return lo, hi

    def _clip(self, floors, ceilings=None):
        lo, hi = self._bounds(floors, ceilings)
        self.s = onp.minimum(onp.maximum(self.s, lo), hi)

    def init_from(self, losses, floors, ceilings=None):
        """s_i = log max(L_i, f_i) (<= log c_i): every objective starts at exp(-s_i) L_i = 1 (balanced from the
        first update), except those above their ceiling, which start at L_i / c_i."""
        self.s = onp.log(onp.maximum(self._vec(losses), onp.maximum(self._vec(floors), 1e-30)))
        self._clip(floors, ceilings)

    def weights(self):
        return dict(zip(self.names, onp.exp(-self.s).tolist()))

    def objective(self, losses):
        return float(onp.sum(onp.exp(-self.s) * self._vec(losses) + self.s))

    def step(self, losses, floors, ceilings=None):
        g = 1.0 - onp.exp(-self.s) * self._vec(losses)
        lo, hi = self._bounds(floors, ceilings)
        # projected gradient: a component pushing an s_i that sits on its bound further out is dropped, so the
        # Adam moments do not fill up with it (otherwise s_i stays stuck long after the objective has moved)
        g = onp.where(((self.s <= lo) & (g > 0)) | ((self.s >= hi) & (g < 0)), 0.0, g)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g ** 2
        mh, vh = self.m / (1 - self.b1 ** self.t), self.v / (1 - self.b2 ** self.t)
        self.s = self.s - self.lr * mh / (onp.sqrt(vh) + self.eps)
        self._clip(floors, ceilings)

    def state(self):
        return {'names': self.names, 's': self.s.tolist(), 'm': self.m.tolist(), 'v': self.v.tolist(), 't': self.t,
                'lr': self.lr}

    @classmethod
    def from_state(cls, st, lr, b1=0.9, b2=0.99):
        o = cls(st['names'], lr, b1, b2)
        o.s, o.m, o.v = (onp.asarray(st[k], float) for k in ('s', 'm', 'v'))
        o.t = int(st['t'])
        return o
