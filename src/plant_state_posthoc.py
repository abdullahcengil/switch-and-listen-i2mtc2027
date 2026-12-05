"""Post-hoc checks of the plant-state classifier, prompted by an internal audit.

NOT pre-registered: descriptive diagnostics, reported as such in the paper. The pre-registered test
(plant_state_ml.py, rules M1-M9) and its verdict are unchanged. Same data, labels, features, models
and leave-one-day-out split as plant_state_ml.py.

  1. single-phase models (11 band features of one phase)
  2. a fixed template (difference of the training day's class means, midpoint threshold)
  3. unsupervised per-day centring (subtract each day's feature-wise median, no labels)
  4. 95 % interval of the primary result: bootstrap over whole labelled intervals of the test day
     (models fixed, 5000 resamples, stratified by class)

    python src/plant_state_posthoc.py   -> results/plant_state_posthoc.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plant_state_ml as ml  # noqa: E402

OUT = ml.OUT


def interval_ids(df: pd.DataFrame) -> np.ndarray:
    ivs = ml.label_intervals()
    ids = np.full(len(df), -1)
    for k, iv in enumerate(ivs):
        sel = (df.day == iv["day"]).to_numpy() & (df.t0 >= iv["a"]).to_numpy() & (df.t0 < iv["b"]).to_numpy()
        ids[sel] = k
    assert (ids >= 0).all()
    return ids


def lodo(df, cols, make, centre=False):
    X = df[cols].to_numpy().copy()
    if centre:
        for d in df.day.unique():
            s = (df.day == d).to_numpy()
            X[s] -= np.median(X[s], axis=0)
    y = df.y.to_numpy()
    out = []
    for d in sorted(df.day.unique()):
        te = (df.day == d).to_numpy()
        m = make().fit(X[~te], y[~te])
        prob = m.predict_proba(X[te])[:, 1]
        out.append((d, balanced_accuracy_score(y[te], prob >= 0.5), roc_auc_score(y[te], prob), te, prob))
    return out


def template(df, cols):
    X, y = df[cols].to_numpy(), df.y.to_numpy()
    res = []
    for d in sorted(df.day.unique()):
        te = (df.day == d).to_numpy()
        mu1, mu0 = X[~te][y[~te] == 1].mean(0), X[~te][y[~te] == 0].mean(0)
        w = mu1 - mu0
        thr = 0.5 * (mu1 + mu0) @ w
        s = X[te] @ w
        res.append((d, balanced_accuracy_score(y[te], s >= thr), roc_auc_score(y[te], s)))
    return res


def main():
    df = ml.build_dataset()
    sets = ml.feature_sets(list(df.columns))
    band = sets["IH-BANT"]
    LR, GB = ml.models()["LR"], ml.models()["GB"]
    rows = []

    def add(check, model, fset, res):
        for r in res:
            rows.append({"check": check, "model": model, "set": fset, "test_day": r[0], "bal_acc": r[1], "auc": r[2]})

    for ph in "abc":
        add("single_phase", "LR", f"IH-BANT phase {ph}", lodo(df, [c for c in band if c.endswith("_" + ph)], LR))
    add("template", "class-mean difference", "IH-BANT", template(df, band))
    for fset in ("IH-BANT", "TAM", "BANTSIZ"):
        for mname, make in (("LR", LR), ("GB", GB)):
            add("day_median_centring", mname, fset, lodo(df, sets[fset], make, centre=True))

    # interval bootstrap of the primary result (models fixed)
    ids = interval_ids(df)
    y = df.y.to_numpy()
    prim = lodo(df, band, LR)
    pred = np.zeros(len(df), bool)
    for _, _, _, te, prob in prim:
        pred[te] = prob >= 0.5
    rng = np.random.default_rng(0)
    groups = {c: [np.flatnonzero((ids == k)) for k in np.unique(ids[y == c])] for c in (0, 1)}
    bas = []
    for _ in range(5000):
        idx = np.concatenate([np.concatenate([groups[c][j] for j in rng.integers(0, len(groups[c]), len(groups[c]))]) for c in (0, 1)])
        bas.append(balanced_accuracy_score(y[idx], pred[idx]))
    lo, hi = np.percentile(bas, [2.5, 97.5])
    rows.append({"check": "interval_bootstrap_95", "model": "LR", "set": "IH-BANT", "test_day": "both",
                 "bal_acc": float(np.mean([r[1] for r in prim])), "auc": np.nan, "lo": lo, "hi": hi,
                 "n_intervals": int(len(np.unique(ids)))})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "plant_state_posthoc.csv", index=False)
    print(res.groupby(["check", "model", "set"])[["bal_acc", "auc"]].mean().round(3).to_string())
    print(f"primary 95% interval-bootstrap: {lo:.4f}-{hi:.4f}")


if __name__ == "__main__":
    main()
