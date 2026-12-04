"""Risk model convex in the levers (the RESS G5 idea for the drone).

logit P(y | c, a) = g(c) + b(c)ᵀa + Σ_k α_k(c) · relu(w_k(c)ᵀa − t_k(c)) + Σ_j q_j(c) · a_j²

- c: context, fixed at the decision time (health, mass, wind, mission, discrete choices such as the allocation
  mode and the saturation strategy, which are enumerated in an outer loop).
- a: continuous levers the optimiser chooses.
- All coefficients come from a free MLP on c (a hypernetwork). α ≥ 0 and q ≥ 0 (softplus), so for a fixed c the
  logit is convex in a. The chance constraint logit(c, a) ≤ logit(δ) is then a convex constraint: hinge terms
  become linear constraints with one auxiliary variable each, the quadratic terms a convex QP.

`free=True` gives the unconstrained reference: one MLP on [c, a], to measure what the convexity costs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

CONTEXT = ["log_d_end", "log_d_start", "mass_kg", "wind_speed_ms", "wind_sin", "wind_cos", "altitude_m",
           "route_length_m", "speed_max", "sat1", "sat2"]
LQR = [f"lqr{i}" for i in range(10)]
LEVERS_BASE = ["s14", "s25", "om1max_rel", "speed_mean"]


def split_features(lqr_is_lever: bool):
    """(context, levers). With lqr_is_lever=False the LQR factors are context (free), otherwise levers (convex)."""
    return (CONTEXT, LEVERS_BASE + LQR) if lqr_is_lever else (CONTEXT + LQR, LEVERS_BASE)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(om1max_rel=df["om1max"] / 840.0)


class ConvexInLevers(nn.Module):
    def __init__(self, n_c, n_a, hidden=32, n_hinge=8, free=False):
        super().__init__()
        self.free, self.n_a, self.k = free, n_a, n_hinge
        n_in = n_c + n_a if free else n_c
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        n_out = 1 if free else 1 + n_a + n_hinge * (n_a + 2) + n_a
        self.head = nn.Linear(hidden, n_out)

    def forward(self, c, a):
        if self.free:
            return self.head(self.body(torch.cat([c, a], 1))).squeeze(1)
        h = self.head(self.body(c))
        n_a, k = self.n_a, self.k
        i = 0
        g = h[:, i]; i += 1
        b = h[:, i:i + n_a]; i += n_a
        w = h[:, i:i + k * n_a].reshape(-1, k, n_a); i += k * n_a
        t = h[:, i:i + k]; i += k
        alpha = nn.functional.softplus(h[:, i:i + k]); i += k
        q = nn.functional.softplus(h[:, i:i + n_a])
        hinge = torch.relu(torch.einsum("bkn,bn->bk", w, a) - t)
        return g + (b * a).sum(1) + (alpha * hinge).sum(1) + (q * a * a).sum(1)

    def coefficients(self, c):
        """Coefficients (g, b, w, t, alpha, q) of the convex function in a for each context row (for the optimiser)."""
        h = self.head(self.body(c))
        n_a, k = self.n_a, self.k
        g, b = h[:, 0], h[:, 1:1 + n_a]
        i = 1 + n_a
        w = h[:, i:i + k * n_a].reshape(-1, k, n_a); i += k * n_a
        t = h[:, i:i + k]; i += k
        alpha = nn.functional.softplus(h[:, i:i + k]); i += k
        q = nn.functional.softplus(h[:, i:i + n_a])
        return g, b, w, t, alpha, q


@dataclass
class RiskModel:
    """A trained ensemble with its feature scaling. predict_proba works on the outcome tables of bk.outcome."""
    context: list
    levers: list
    free: bool
    nets: list = field(default_factory=list)
    mu: dict = field(default_factory=dict)
    sd: dict = field(default_factory=dict)

    def _tensors(self, df):
        df = add_derived(df)
        c = (df[self.context] - self.mu["c"]) / self.sd["c"]
        a = (df[self.levers] - self.mu["a"]) / self.sd["a"]
        return (torch.tensor(c.values, dtype=torch.float32), torch.tensor(a.values, dtype=torch.float32))

    def logit(self, df):
        c, a = self._tensors(df)
        with torch.no_grad():
            return np.mean([n(c, a).numpy() for n in self.nets], axis=0)

    def predict_proba(self, df):
        return 1.0 / (1.0 + np.exp(-self.logit(df)))


def fit(train, val, label, lqr_is_lever=False, free=False, n_models=5, epochs=400, lr=3e-3, wd=1e-3,
        hidden=32, n_hinge=8, seed=0, verbose=False) -> RiskModel:
    """Ensemble of n_models nets, each with early stopping on the validation log-loss."""
    context, levers = split_features(lqr_is_lever)
    tr, va = add_derived(train), add_derived(val)
    m = RiskModel(context, levers, free)
    m.mu = {"c": tr[context].mean(), "a": tr[levers].mean()}
    m.sd = {"c": tr[context].std().replace(0, 1), "a": tr[levers].std().replace(0, 1)}
    ct, at = m._tensors(train); yt = torch.tensor(train[label].values, dtype=torch.float32)
    cv, av = m._tensors(val); yv = torch.tensor(val[label].values, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss()
    for s in range(n_models):
        torch.manual_seed(seed + s)
        net = ConvexInLevers(len(context), len(levers), hidden, n_hinge, free)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        best, best_state, wait = np.inf, None, 0
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(yt))
            for idx in perm.split(128):
                opt.zero_grad()
                loss_fn(net(ct[idx], at[idx]), yt[idx]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = loss_fn(net(cv, av), yv).item()
            if v < best - 1e-4:
                best, best_state, wait = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                wait += 1
                if wait > 40:
                    break
        net.load_state_dict(best_state)
        if verbose:
            print(f"  net {s}: best val log-loss {best:.4f} at epoch {ep - wait}")
        m.nets.append(net.eval())
    return m
