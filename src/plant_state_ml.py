"""Voltage-only classifier: is the PV plant off or feeding? (ML-lane test, option C)

Pre-registered in preregistrations/INDEX.md (rules M1-M9,
commit efcc377) before any result on real data. Declared reading of one
under-specified point: the S3 BANTSIZ-vs-TAM comparison uses GB, the same
model as the S3 importance analysis.

    python src/plant_state_ml.py --dry   # label and segment counts only
    python src/plant_state_ml.py --run   # full test -> results/plant_state_ml_*.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kit_data import DAYS, INVERTERS, load_power  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results"
SEG_MS, GUARD_MS, N_WIN = 10_000, 30_000, 50


def label_intervals() -> list[dict]:
    """M2: FEED / OFF runs from the 15 s power log, 30 s guards at both ends."""
    power = load_power()
    out = []
    for date in DAYS:
        lo = pd.Timestamp(date + " 07:00:00", tz="UTC")
        hi = pd.Timestamp(date + " 15:00:00", tz="UTC")
        day = power[(power["utc"] >= lo) & (power["utc"] < hi)].reset_index(drop=True)
        r = day[INVERTERS].to_numpy()
        state = np.where((r >= 100).all(1), "FEED", np.where((r < 100).all(1), "OFF", "PART"))
        t = day["Time"].to_numpy()
        start = 0
        for i in range(1, len(state) + 1):
            if i == len(state) or state[i] != state[start]:
                if state[start] != "PART":
                    a, b = t[start] + GUARD_MS, t[i - 1] - GUARD_MS
                    if b - a >= SEG_MS:
                        out.append({"day": date, "state": state[start], "a": int(a), "b": int(b)})
                start = i
    return out


def hour_files() -> list[Path]:
    return sorted(PROC.glob("*_phasors.npz"))


def features_for_segment(Xv: np.ndarray, f: np.ndarray) -> dict[str, float]:
    """M3: log10 rms per IH group (50k+10..50k+40 Hz) and harmonic (50k Hz), per phase."""
    p = (np.abs(Xv) ** 2).mean(axis=0)            # (3, n_bins) mean square over windows
    feats = {}
    for ph, name in enumerate("abc"):
        for k in range(2, 40):
            idx = np.flatnonzero((f >= 50 * k + 10) & (f <= 50 * k + 40))
            feats[f"ih{50 * k + 25}_{name}"] = 0.5 * np.log10(p[ph, idx].sum())
        for k in range(2, 41):
            feats[f"h{50 * k}_{name}"] = 0.5 * np.log10(p[ph, int(np.flatnonzero(f == 50 * k)[0])])
    h = np.array([p[0, int(np.flatnonzero(f == 50 * k)[0])] for k in range(2, 41)])
    feats["thd_a"] = float(np.sqrt(h.sum() / p[0, int(np.flatnonzero(f == 50)[0])]))
    return feats


def build_dataset() -> pd.DataFrame:
    ivs = label_intervals()
    rows = []
    for path in hour_files():
        d = np.load(path)
        t, f, X = d["t_ms"], d["f"], d["X"]
        hour = path.stem.split("_T")[1][:13]           # e.g. 20240920-0700
        for iv in ivs:
            if iv["b"] < t[0] or iv["a"] > t[-1]:
                continue
            s = iv["a"]
            while s + SEG_MS <= iv["b"]:
                sel = np.flatnonzero((t >= s) & (t < s + SEG_MS))
                if len(sel) == N_WIN:
                    row = {"day": iv["day"], "hour": hour, "t0": s, "y": int(iv["state"] == "FEED")}
                    row.update(features_for_segment(X[sel, :3, :], f))
                    rows.append(row)
                s += SEG_MS
    return pd.DataFrame(rows)


def feature_sets(cols: list[str]) -> dict[str, list[str]]:
    def freq(c: str) -> int:
        return int(c.split("_")[0].lstrip("ih"))
    spec = [c for c in cols if c.startswith(("ih", "h")) and "_" in c]
    ih_band = [c for c in spec if c.startswith("ih") and 725 <= freq(c) <= 1225]
    full = spec
    noband = [c for c in spec if not (700 <= freq(c) <= 1250)]
    return {"IH-BANT": ih_band, "TAM": full, "BANTSIZ": noband}


def band_mask(cols: list[str]) -> np.ndarray:
    return np.array([700 <= int(c.split("_")[0].lstrip("ih")) <= 1250 for c in cols])


def threshold_baseline(x_tr, y_tr, x_te, y_te) -> tuple[float, float]:
    """M5: one threshold and direction chosen on the training data (max balanced acc)."""
    v = np.unique(x_tr)
    cands = np.concatenate([[v[0] - 1], (v[:-1] + v[1:]) / 2, [v[-1] + 1]])
    best = (-1.0, 0.0, 1)
    for thr in cands:
        for sgn in (1, -1):
            ba = balanced_accuracy_score(y_tr, (sgn * (x_tr - thr) > 0).astype(int))
            if ba > best[0]:
                best = (ba, thr, sgn)
    _, thr, sgn = best
    pred = (sgn * (x_te - thr) > 0).astype(int)
    return balanced_accuracy_score(y_te, pred), roc_auc_score(y_te, sgn * x_te)


def models():
    return {"LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
            "GB": lambda: HistGradientBoostingClassifier(random_state=0)}


def run(df: pd.DataFrame) -> None:
    sets = feature_sets(list(df.columns))
    t1 = df[[f"ih{50 * k + 25}_a" for k in range(14, 25)]].mean(axis=1).to_numpy()
    thd = df["thd_a"].to_numpy()
    y = df["y"].to_numpy()
    rows, imp_rows = [], []
    for scheme, key in (("LODO", "day"), ("LOHO", "hour")):
        for g in sorted(df[key].unique()):
            te = (df[key] == g).to_numpy()
            tr = ~te
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            for bname, x in (("T1", t1), ("T2-THD", thd)):
                ba, auc = threshold_baseline(x[tr], y[tr], x[te], y[te])
                rows.append({"scheme": scheme, "fold": g, "model": bname, "set": "-", "bal_acc": ba, "auc": auc, "n_test": int(te.sum())})
            for sname, cols in sets.items():
                X = df[cols].to_numpy()
                for mname, make in models().items():
                    m = make().fit(X[tr], y[tr])
                    prob = m.predict_proba(X[te])[:, 1]
                    rows.append({"scheme": scheme, "fold": g, "model": mname, "set": sname,
                                 "bal_acc": balanced_accuracy_score(y[te], (prob >= 0.5).astype(int)),
                                 "auc": roc_auc_score(y[te], prob), "n_test": int(te.sum())})
                    if scheme == "LODO" and mname == "GB" and sname == "TAM":
                        pi = permutation_importance(m, X[te], y[te], scoring="balanced_accuracy",
                                                    n_repeats=10, random_state=0)
                        bm = band_mask(cols)
                        imp_rows.append({"fold": g, "band_share": pi.importances_mean[bm].sum() / pi.importances_mean.sum(),
                                         "feature_share": bm.mean(), "total_importance": pi.importances_mean.sum()})
                        top = np.argsort(pi.importances_mean)[::-1][:10]
                        for r_, j in enumerate(top):
                            imp_rows.append({"fold": g, "rank": r_ + 1, "feature": cols[j], "importance": pi.importances_mean[j]})
    res = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "plant_state_ml_folds.csv", index=False)
    pd.DataFrame(imp_rows).to_csv(OUT / "plant_state_ml_importance.csv", index=False)
    summ = res.groupby(["scheme", "model", "set"])[["bal_acc", "auc"]].mean().reset_index()
    summ.to_csv(OUT / "plant_state_ml_summary.csv", index=False)
    print(summ.to_string(index=False))

    lodo = summ[summ.scheme == "LODO"].set_index(["model", "set"])
    primary = lodo.loc[("LR", "IH-BANT"), "bal_acc"]
    t1_ba = lodo.loc[("T1", "-"), "bal_acc"]
    imp = pd.DataFrame([r for r in imp_rows if "band_share" in r])
    s1 = primary >= 0.90
    s2 = primary - t1_ba >= 0.05
    s3a = (imp["band_share"] > imp["feature_share"]).all()
    s3b = lodo.loc[("GB", "TAM"), "bal_acc"] - lodo.loc[("GB", "BANTSIZ"), "bal_acc"] >= 0.03
    verdict = pd.DataFrame([{
        "primary_LR_IHBANT_LODO_bal_acc": primary, "T1_LODO_bal_acc": t1_ba,
        "S1": s1, "S2": s2, "S3_importance": s3a, "S3_ablation": s3b,
        "band_share_by_fold": ";".join(f"{v:.2f}" for v in imp["band_share"]),
        "feature_share": imp["feature_share"].iloc[0],
        "decision": "GO C" if (s1 and s2) else "NO-GO (this candidate)"}])
    verdict.to_csv(OUT / "plant_state_ml_verdict.csv", index=False)
    print(verdict.T.to_string(header=False))


if __name__ == "__main__":
    df = build_dataset()
    counts = df.groupby(["day", "y"]).size().unstack(fill_value=0)
    print(f"{len(df)} segments; counts by day (y=1 FEED):\n{counts}")
    if "--run" in sys.argv:
        run(df)
