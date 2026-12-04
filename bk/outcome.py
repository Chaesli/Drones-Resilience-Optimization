"""Outcome model for the decision "can we continue to B?".

One row per flight. Labels from the graded manifests, features that are known (or predicted) at the decision:
mission and context, the motor health, and the configuration flown after the decision.

Labels
    fail : the flight is not a MISSION PASS (any hard requirement violated)
    loss : the drone is lost: divergence/envelope (F1), ground impact (F6b) or obstacle collision (F6a)

Allocation is described by its effective thrust pair shares (s14, s25, s36), so that mode-0 weights and
mode-1 shares live in one space. For mode-0 weights w, the weighted pseudo-inverse in balanced flight gives
s_pair ∝ 1 / (w_i + w_j) (ASSUMPTIONS FC16: (4,1,1,1,1,1) → s14 = 1/6, s25 = s36 = 5/12).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hexakit import io

PAIRS = ((0, 3), (1, 4), (2, 5))
LOSS_CHECKS = ("(F1)", "(F6a)", "(F6b)")
LQR_NAMES = [f"lqr{i}" for i in range(10)]

FEATURES = (
    ["log_d_end", "log_d_start", "mass_kg", "s14", "s25", "sat1", "sat2", "om1max",
     "wind_speed_ms", "wind_sin", "wind_cos", "speed_mean", "speed_max", "altitude_m", "route_length_m"]
    + LQR_NAMES
)

# Physically expected direction of the effect on P(fail): +1 increasing, -1 decreasing, 0 free.
MONOTONE = {"log_d_end": 1, "log_d_start": 1, "mass_kg": 1, "wind_speed_ms": 1}


def pair_shares_from_weights(w) -> np.ndarray:
    w = np.asarray(w, float)
    inv = np.array([1.0 / (w[i] + w[j]) for i, j in PAIRS])
    return inv / inv.sum()


def _shares(row, after_switch: bool) -> np.ndarray:
    if after_switch and isinstance(row.get("cf_weights_b"), list):
        return pair_shares_from_weights(row["cf_weights_b"])
    if row["alloc_mode"] == 1 and isinstance(row["alloc_shares"], list):
        return np.asarray(row["alloc_shares"], float)
    return pair_shares_from_weights(row["weights"])


def _has(checks, tags) -> bool:
    s = str(checks)
    return any(t in s for t in tags)


def build(dataset: str) -> pd.DataFrame:
    """Feature and label table of one full dataset (dbdev_v2, dbdev_v3, evalfault_v2, evalfault_cf)."""
    d = io.all_flights(dataset)
    d = d[d["outcome"].isin(["MISSION PASS", "FAIL"])].copy()
    for c in io._JSON_COLS:
        if c in d:
            d[c] = d[c].map(io._parse)

    d_start = d["friction_factor"].astype(float)
    d_end = d["friction_end_x"].astype(float) if "friction_end_x" in d else d_start
    d_end = d_end.fillna(d_start)

    sh = np.vstack([_shares(r, after_switch=True) for _, r in d.iterrows()])
    sat = d["alloc_sat"].where(d["alloc_mode"] == 1, 0).fillna(0).astype(int)
    om1 = d["alloc_om1max"].where(d["alloc_mode"] == 1, 840.0).fillna(840.0).astype(float)
    speeds = d["speeds"].map(lambda v: np.asarray(v if isinstance(v, list) else [v], float))
    lqr = np.log10(np.vstack(d["lqr_factors"].map(lambda v: np.asarray(v, float))))
    wdir = np.deg2rad(d["wind_from_deg"].astype(float))

    out = pd.DataFrame({
        "dataset": dataset,
        "flight_id": d["flight_id"],
        "family_id": d["family_id"],
        "split": d["split"],
        "cf_branch": d["cf_branch"] if "cf_branch" in d else None,
        "log_d_end": np.log(d_end),
        "log_d_start": np.log(d_start),
        "mass_kg": d["mass_kg"].astype(float) - d.get("cf_drop_kg", 0).fillna(0) if "cf_drop_kg" in d
        else d["mass_kg"].astype(float),
        "s14": sh[:, 0], "s25": sh[:, 1], "s36": sh[:, 2],
        "sat1": (sat == 1).astype(int), "sat2": (sat == 2).astype(int),
        "mode0": (d["alloc_mode"] == 0).astype(int),
        "om1max": om1,
        "wind_speed_ms": d["wind_speed_ms"].astype(float),
        "wind_sin": np.sin(wdir), "wind_cos": np.cos(wdir),
        "speed_mean": speeds.map(np.mean), "speed_max": speeds.map(np.max),
        "altitude_m": d["altitude_m"].astype(float),
        "route_length_m": d["route_length_m"].astype(float),
        "fail": (d["outcome"] == "FAIL").astype(int),
        "loss": d["Failed checks"].map(lambda c: _has(c, LOSS_CHECKS)).astype(int),
        "contact_offset_m": d["contact offset (m)"].astype(float),
        "failed_checks": d["Failed checks"].fillna(""),
    })
    out[LQR_NAMES] = lqr
    return out.reset_index(drop=True)


def fit_model(train: pd.DataFrame, label: str, monotone: bool = False, seed: int = 0):
    """Gradient-boosted trees for P(label | features). monotone=True forces the physical directions in MONOTONE."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    cst = [MONOTONE.get(f, 0) for f in FEATURES] if monotone else None
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                       monotonic_cst=cst, random_state=seed)
    return m.fit(train[FEATURES], train[label])


def decide(p_by_option: dict, delta: float, damage_order=("alloc", "none")) -> str:
    """Decision rule v1: continue with the least-damage option whose P(fail) ≤ delta, else divert.
    damage_order lists the continue options from least to most motor damage."""
    for opt in damage_order:
        if p_by_option[opt] <= delta:
            return opt
    return "divert"


def evaluate_cf(cf: pd.DataFrame, p: np.ndarray, deltas=(0.05, 0.1, 0.2, 0.3, 0.5)) -> pd.DataFrame:
    """Apply the rule per counterfactual family and grade it with the flown branches.
    pass / fail / lost: continued and the flown branch passed / failed with the drone intact / lost the drone.
    divert_needed: diverted and every continue option failed; divert_unneeded: diverted although one passed."""
    w = cf.assign(p=p).pivot_table(index="family_id", columns="cf_branch", values=["p", "fail", "loss"])
    rows = []
    for delta in deltas:
        for fam, r in w.iterrows():
            opt = decide(r["p"], delta)
            if opt == "divert":
                res = "divert_needed" if all(r["fail"][o] == 1 for o in ("alloc", "none")) else "divert_unneeded"
            else:
                res = "lost" if r["loss"][opt] == 1 else ("fail" if r["fail"][opt] == 1 else "pass")
            rows.append({"delta": delta, "family_id": fam, "choice": opt, "result": res})
    return pd.DataFrame(rows)


def training_tables():
    """Train / validation / test from DB_dev v2 + v3 (the project's own splits), and the counterfactual test
    restricted to the branches that keep the cargo (none, alloc)."""
    dev = pd.concat([build("dbdev_v2"), build("dbdev_v3")], ignore_index=True)
    cf = build("evalfault_cf")
    cf_cargo = cf[cf["cf_branch"].isin(["none", "alloc"])].reset_index(drop=True)
    return {
        "train": dev[dev["split"] == "train"].reset_index(drop=True),
        "val": dev[dev["split"] == "val"].reset_index(drop=True),
        "test": dev[dev["split"] == "test"].reset_index(drop=True),
        "cf": cf_cargo,
        "cf_all": cf,
    }
