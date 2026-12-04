"""Step 3, item 2: choose the allocation at t_d by optimisation.

    min_s   log d1_end(s)                         (M1 damage at landing, white-box wear law)
    s.t.    P(fail | c, s) <= delta               (learned chance constraint, convex risk model)
            M1..M6 inside [200, 840] rad/s        (white-box trim at t_d and at landing)

s = (s14, s25, s36): thrust pair shares, set in flight with mode-0 weights (w_i = w_j = 1 / (2 s_pair) for each
pair), the only allocation the data shows switched in flight. Saturation strategy S0 and the 840 ceiling are fixed
by that choice. With two free shares the problem is solved exactly on a grid; the convex model matters when more
levers join (speed, LQR gains) and for the on-board cost.

The friction at landing is no longer read off the flown branch (the oracle of bk_03/bk_04). It is predicted from
what is known at t_d: the friction then (here from the fault design; on board from the encoder), the wear rate
λ (here the design value; on board λ̂), the planned remaining time, and the wear ODE
    d log d1 / dt = λ (ω1(d1, s) / ω_ref)²
with ω1 from the white-box trim. M1 slows down as its friction grows, so the ODE is integrated, not extrapolated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hexakit import io, pilot
from hexakit.whitebox.allocation import AllocConfig

from . import outcome as oc


def weights_for_shares(s) -> np.ndarray:
    """Mode-0 weights that give the pair shares s (both motors of a pair get the same weight)."""
    s = np.asarray(s, float)
    w_pair = 1.0 / (2.0 * s)
    w = w_pair[[0, 1, 2, 0, 1, 2]]
    return w / w.min()


def share_grid(s14=np.round(np.arange(0.04, 0.42, 0.02), 2), split=(0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65)):
    """s14 on a line, and the rest split between the pairs (M2,M5) and (M3,M6): s25 = (1 - s14) * split."""
    return np.array([(a, (1 - a) * f, (1 - a) * (1 - f)) for a in s14 for f in split])


def _trim(mass, v, d1, s):
    return pilot.trim(mass, d1, AllocConfig.legacy(weights_for_shares(s)), v_h=v)


def wear_rate(mass, v, d1, s) -> float:
    """(ω1 / ω_ref)²: d log d1 / dt divided by λ."""
    return float((_trim(mass, v, d1, s)["omega"][0] / pilot.OMEGA_REF) ** 2)


def integrate_log_d(mass, v, lam, log_d0, t0, t1, s, n_steps=2) -> float:
    """log d1 at t1 from log d0 at t0 under shares s (midpoint rule on the wear ODE)."""
    x, h = log_d0, (t1 - t0) / n_steps
    for _ in range(n_steps):
        k1 = lam * wear_rate(mass, v, np.exp(x), s)
        x = x + h * lam * wear_rate(mass, v, np.exp(x + 0.5 * h * k1), s)
    return x


def family_states(cf_all: pd.DataFrame | None = None) -> pd.DataFrame:
    """The state at t_d of each counterfactual family (shared by its branches), from the manifest:
    mass, mean speed, λ, t_d, planned landing time, log d1 at t_d (no-action wear from the fault onset)."""
    d = io.all_flights("evalfault_cf")
    d = d[d.cf_branch == "none"].copy()
    d["speeds"] = d["speeds"].map(io._parse)
    rows = []
    for _, r in d.iterrows():
        mass, v, lam = float(r.mass_kg), float(np.mean(r.speeds)), float(np.log(2) / r.fault_doubling_s)
        log_d_td = integrate_log_d(mass, v, lam, 0.0, r.fault_onset_s, r.cf_t_dec_s, np.full(3, 1 / 3))
        rows.append(dict(family_id=r.family_id, mass_kg=mass, v=v, lam=lam, t_d=float(r.cf_t_dec_s),
                         t_end=float(r.nominal_duration_s), log_d_td=log_d_td))
    return pd.DataFrame(rows).set_index("family_id")


def candidates(state: pd.Series, grid: np.ndarray, n_steps=2) -> pd.DataFrame:
    """White-box figures of every share vector for one family: predicted log d1 at landing, the M1 wear rate at
    t_d, and the motor headroom at t_d and at landing (worst of the two)."""
    rows = []
    for s in grid:
        log_d_end = integrate_log_d(state.mass_kg, state.v, state.lam, state.log_d_td, state.t_d, state.t_end, s,
                                    n_steps)
        t0, t1 = (_trim(state.mass_kg, state.v, np.exp(x), s) for x in (state.log_d_td, log_d_end))
        rows.append(dict(s14=s[0], s25=s[1], s36=s[2], log_d_end_pred=log_d_end,
                         headroom_lo=min(t0["headroom_lo"], t1["headroom_lo"]),
                         headroom_hi=min(t0["headroom_hi"], t1["headroom_hi"]),
                         wb_ok=bool(t0["ok"] and t1["ok"] and min(t0["headroom_lo"], t1["headroom_lo"]) > 0
                                    and min(t0["headroom_hi"], t1["headroom_hi"]) > 0)))
    return pd.DataFrame(rows)


def feature_rows(base: pd.Series, cand: pd.DataFrame) -> pd.DataFrame:
    """Outcome-table rows (bk.outcome.build format) for each candidate: the family's context from `base` (any branch
    row), shares and predicted friction at landing from the candidate, mode 0 (S0, 840 ceiling)."""
    X = pd.DataFrame([base] * len(cand)).reset_index(drop=True)
    X[["s14", "s25", "s36"]] = cand[["s14", "s25", "s36"]].values
    X["log_d_end"] = cand["log_d_end_pred"].values
    X["sat1"], X["sat2"], X["om1max"], X["mode0"] = 0, 0, 840.0, 1
    for col in ("family_id", "log_d_end_pred", "wb_ok", "headroom_lo", "headroom_hi"):
        if col in cand:
            X[col] = cand[col].values
    return X


S14_TRUST = 0.12   # below this, DB_dev has few flights per bin, high fail rates and under-predicted risk (bk_05 §3)


def solve(cand: pd.DataFrame, p_fail: np.ndarray, delta: float, s14_min: float = 0.0) -> pd.Series | None:
    """Least predicted damage among white-box feasible candidates with P(fail) <= delta and s14 >= s14_min
    (trust region on the data support); None = no candidate, divert."""
    ok = cand.wb_ok.values & (p_fail <= delta) & (cand.s14.values >= s14_min - 1e-9)
    if not ok.any():
        return None
    i = np.flatnonzero(ok)[np.argmin(cand.log_d_end_pred.values[ok])]
    return cand.iloc[i]
