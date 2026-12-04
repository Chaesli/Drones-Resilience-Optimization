"""Train the models of the decision policy once and save them to bk/artifacts.

    python -m bk.train_policy

Convex risk models (P(fail), P(loss)) and the tree cross-check, trained on the DB_dev train split with early stopping
on the validation split, exactly as in notebooks/bk_05. Takes a few minutes on a CPU.
"""
from __future__ import annotations

import json
import platform
import warnings
from datetime import date

from sklearn.metrics import roc_auc_score

from . import convex_risk as cr
from . import outcome as oc
from .policy import ARTIFACTS, VERSION, save_risk_model


def main():
    warnings.filterwarnings("ignore")
    import joblib, sklearn, torch
    ARTIFACTS.mkdir(exist_ok=True)
    T = oc.training_tables()
    meta = {"version": VERSION, "trained": date.today().isoformat(), "python": platform.python_version(),
            "torch": torch.__version__, "scikit-learn": sklearn.__version__,
            "train_flights": len(T["train"]), "val_flights": len(T["val"]), "test_auc": {}}
    for y in ("fail", "loss"):
        m = cr.fit(T["train"], T["val"], y)
        save_risk_model(m, ARTIFACTS / f"convex_{y}.pt")
        tr = oc.fit_model(T["train"], y)
        joblib.dump(tr, ARTIFACTS / f"trees_{y}.joblib")
        meta["test_auc"][y] = {"convex": round(roc_auc_score(T["test"][y], m.predict_proba(T["test"])), 3),
                               "trees": round(roc_auc_score(T["test"][y], tr.predict_proba(T["test"][oc.FEATURES])[:, 1]), 3)}
        print(y, meta["test_auc"][y], flush=True)
    (ARTIFACTS / "meta.json").write_text(json.dumps(meta, indent=2))
    print("saved to", ARTIFACTS)


if __name__ == "__main__":
    main()
