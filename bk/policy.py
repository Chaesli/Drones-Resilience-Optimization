"""Decision at t_d, packaged for use outside the notebooks (handover v1).

Given the state of a flight at the decision time t_d, return what to do:
    continue to B with new mode-0 allocation weights, or divert.

The method is the one of notebooks/bk_05: least M1 damage at landing (white-box wear ODE) subject to the learned
chance constraint P(fail) <= delta (convex risk model), the motor limits (trim) and the trust region s14 >= 0.12.
The trained models are loaded from bk/artifacts (made by `python -m bk.train_policy`); nothing is trained here.

Python:
    from bk.policy import Policy
    pol = Policy.load()
    action = pol.decide(state, delta=0.1)

Command line: see bk/decide.py. Inputs and outputs: see bk/HANDOVER.md.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hexakit.whitebox.degradation import FrictionWear

from . import convex_risk as cr
from . import optimise as op
from . import outcome as oc

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
VERSION = "v1"

REQUIRED = ("t_d_s", "t_end_planned_s", "d1_at_t_d", "mass_kg", "speed_mean_ms", "speed_max_ms", "wind_speed_ms",
            "wind_from_deg", "altitude_m", "route_length_m", "lqr_factors")
OPTIONAL = {"friction_at_takeoff": 1.0, "lam_per_s": None, "history": None, "id": None}


# ---- saving and loading the trained models -------------------------------------------------------------------------
def save_risk_model(m: cr.RiskModel, path: Path, hidden=32, n_hinge=8):
    torch.save({"context": m.context, "levers": m.levers, "free": m.free, "hidden": hidden, "n_hinge": n_hinge,
                "mu": {k: v.to_dict() for k, v in m.mu.items()}, "sd": {k: v.to_dict() for k, v in m.sd.items()},
                "nets": [n.state_dict() for n in m.nets]}, path)


def load_risk_model(path: Path) -> cr.RiskModel:
    d = torch.load(path, weights_only=False)
    m = cr.RiskModel(d["context"], d["levers"], d["free"])
    m.mu = {k: pd.Series(v) for k, v in d["mu"].items()}
    m.sd = {k: pd.Series(v) for k, v in d["sd"].items()}
    for sd in d["nets"]:
        net = cr.ConvexInLevers(len(m.context), len(m.levers), d["hidden"], d["n_hinge"], d["free"])
        net.load_state_dict(sd)
        m.nets.append(net.eval())
    return m


# ---- the state at t_d -------------------------------------------------------------------------------------------------
def lambda_from_history(t, d1, omega1, n=2.0) -> float:
    """λ̂ [1/s] from the M1 friction factor and rotor speed before t_d: slope of log d1 against the exposure."""
    E = FrictionWear(n=n).exposure(np.asarray(t, float), np.asarray(omega1, float))
    A = np.c_[E, np.ones_like(E)]
    return float(np.linalg.lstsq(A, np.log(np.asarray(d1, float)), rcond=None)[0][0])


def check_state(state: dict) -> dict:
    missing = [k for k in REQUIRED if k not in state]
    if missing:
        raise ValueError(f"state is missing {missing}")
    s = {**OPTIONAL, **state}
    if s["lam_per_s"] is None:
        h = s["history"]
        if not h:
            raise ValueError("give lam_per_s, or history = {t, d1, omega1} before t_d to estimate it")
        s["lam_per_s"] = lambda_from_history(h["t"], h["d1"], h["omega1"])
    if len(s["lqr_factors"]) != 10:
        raise ValueError("lqr_factors needs 10 values (order: docs/05_DATA_DICTIONARY.md)")
    if s["t_end_planned_s"] <= s["t_d_s"]:
        raise ValueError("t_end_planned_s must be after t_d_s")
    return s


def _context_row(s: dict) -> pd.Series:
    """One row in the format of bk.outcome.build (the shares and log_d_end are filled per candidate)."""
    th = np.deg2rad(float(s["wind_from_deg"]))
    row = {"log_d_start": np.log(float(s["friction_at_takeoff"])), "mass_kg": float(s["mass_kg"]),
           "wind_speed_ms": float(s["wind_speed_ms"]), "wind_sin": np.sin(th), "wind_cos": np.cos(th),
           "speed_mean": float(s["speed_mean_ms"]), "speed_max": float(s["speed_max_ms"]),
           "altitude_m": float(s["altitude_m"]), "route_length_m": float(s["route_length_m"])}
    row.update({n: np.log10(float(f)) for n, f in zip(oc.LQR_NAMES, s["lqr_factors"])})
    return pd.Series(row)


# ---- the policy -------------------------------------------------------------------------------------------------------
class Policy:
    def __init__(self, risk: dict, trees: dict | None, meta: dict):
        self.risk, self.trees, self.meta = risk, trees, meta

    @classmethod
    def load(cls, path: Path = ARTIFACTS) -> "Policy":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        risk = {y: load_risk_model(path / f"convex_{y}.pt") for y in ("fail", "loss")}
        trees = None
        try:
            import joblib
            trees = {y: joblib.load(path / f"trees_{y}.joblib") for y in ("fail", "loss")}
        except Exception as e:                       # the trees are only a cross-check; the decision does not need them
            meta["trees_unavailable"] = repr(e)
        return cls(risk, trees, meta)

    def decide(self, state: dict, delta: float = 0.1, s14_min: float = op.S14_TRUST, grid: np.ndarray | None = None,
               delta_loss: float | None = None) -> dict:
        """The action for one state at t_d (see bk/HANDOVER.md for the fields). delta bounds P(fail); delta_loss,
        if given, also bounds P(loss) (save the drone first)."""
        t0 = time.time()
        s = check_state(state)
        grid = op.share_grid() if grid is None else grid
        grid = grid[grid[:, 0] >= s14_min - 1e-9]     # candidates outside the trust region are never chosen
        st = pd.Series(dict(mass_kg=float(s["mass_kg"]), v=float(s["speed_mean_ms"]), lam=float(s["lam_per_s"]),
                            t_d=float(s["t_d_s"]), t_end=float(s["t_end_planned_s"]),
                            log_d_td=float(np.log(s["d1_at_t_d"]))))
        refs = {"no_action": np.full(3, 1 / 3), "rule_4to1": np.array([1 / 6, 5 / 12, 5 / 12])}
        cand = op.candidates(st, np.vstack([grid, *refs.values()]))
        X = op.feature_rows(_context_row(s), cand)
        X["p_fail"] = self.risk["fail"].predict_proba(X)
        X["p_loss"] = self.risk["loss"].predict_proba(X)
        if self.trees:
            X["tree_p_fail"] = self.trees["fail"].predict_proba(X[oc.FEATURES])[:, 1]
        n = len(grid)
        p = X.p_fail.values[:n].copy()
        if delta_loss is not None:
            p[X.p_loss.values[:n] > delta_loss] = np.inf
        best = op.solve(X.iloc[:n].reset_index(drop=True), p, delta, s14_min)

        def describe(r):
            out = {"shares": [round(float(r.s14), 4), round(float(r.s25), 4), round(float(r.s36), 4)],
                   "weights_M1_M6": [round(float(w), 3) for w in op.weights_for_shares([r.s14, r.s25, r.s36])],
                   "d1_at_landing_pred": round(float(np.exp(r.log_d_end_pred)), 3),
                   "p_fail": round(float(r.p_fail), 4), "p_loss": round(float(r.p_loss), 4),
                   "motor_limits_ok": bool(r.wb_ok)}
            if "tree_p_fail" in r:
                out["tree_p_fail"] = round(float(r.tree_p_fail), 4)
            return out

        res = {"id": s["id"], "policy": f"bk {VERSION}", "delta": delta, "delta_loss": delta_loss, "s14_min": s14_min,
               "lam_per_s": float(s["lam_per_s"])}
        if best is None:
            res.update(decision="divert",
                       reason="no allocation inside the motor limits and the trust region meets the risk bounds")
        else:
            res.update(decision="continue", action=describe(best),
                       trust_region_binding=bool(best.s14 <= s14_min + 1e-9),
                       trees_disagree=bool(self.trees is not None and best.tree_p_fail > delta))
        res["reference"] = {k: describe(X.iloc[n + i]) for i, k in enumerate(refs)}
        res["compute_s"] = round(time.time() - t0, 2)
        return res


def states_from_cf() -> list[dict]:
    """The 30 counterfactual families as example states (from the manifest; d1 at t_d from the fault design)."""
    from hexakit import io
    S = op.family_states()
    d = io.all_flights("evalfault_cf")
    d = d[d.cf_branch == "none"].set_index("family_id")
    out = []
    for f, st in S.iterrows():
        r = d.loc[f]
        sp = io._parse(r.speeds)
        sp = sp if isinstance(sp, list) else [sp]
        out.append({"id": f, "t_d_s": st.t_d, "t_end_planned_s": st.t_end, "d1_at_t_d": float(np.exp(st.log_d_td)),
                    "lam_per_s": st.lam, "mass_kg": float(r.mass_kg), "speed_mean_ms": float(np.mean(sp)),
                    "speed_max_ms": float(np.max(sp)), "wind_speed_ms": float(r.wind_speed_ms),
                    "wind_from_deg": float(r.wind_from_deg), "altitude_m": float(r.altitude_m),
                    "route_length_m": float(r.route_length_m), "lqr_factors": io._parse(r.lqr_factors),
                    "friction_at_takeoff": float(r.friction_factor)})
    return out
