"""What does the voltage say about the plant beyond on/off? Plant power (S2) and inverter count (S3).

Pre-registered in preregistrations/INDEX.md (physics predictions F1-F3, rules G0-G6,
decision rules K1-K4; commit 3359cc1) before this code was written and before any result.

    python src/plant_power_ml.py --dry   # segment counts only
    python src/plant_power_ml.py --run   # -> results/plant_power_ml_{folds,summary,verdict,pred}.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plant_state_ml as ml  # noqa: E402
from kit_data import DAYS, INVERTERS, load_power  # noqa: E402

OUT = ml.OUT
GUARD = {"F4": 30_000, "OFF": 30_000, "F3": 7_500}       # G0
MAX_GAP_MS = 15 * 60_000                                   # G2
MIN_OFF_SEGS = 3                                           # G2


def power_days() -> dict[str, pd.DataFrame]:
    p = load_power()
    out = {}
    for date in DAYS:
        lo = pd.Timestamp(date + " 07:00:00", tz="UTC")
        hi = pd.Timestamp(date + " 15:00:00", tz="UTC")
        d = p[(p["utc"] >= lo) & (p["utc"] < hi)].reset_index(drop=True)
        r = d[INVERTERS].to_numpy()
        out[date] = pd.DataFrame({"t": d["Time"].to_numpy(), "P_kW": r.sum(1) / 1e3, "n": (r >= 100).sum(1)})
    return out


def intervals(pw: dict[str, pd.DataFrame]) -> list[dict]:
    """G0: runs of F4 (all four >= 100 W), OFF (none), F3 (exactly three), with state-specific guards."""
    out = []
    for date, d in pw.items():
        cat = np.where(d.n == 4, "F4", np.where(d.n == 0, "OFF", np.where(d.n == 3, "F3", "X")))
        t = d.t.to_numpy()
        s = 0
        for i in range(1, len(cat) + 1):
            if i == len(cat) or cat[i] != cat[s]:
                if cat[s] != "X":
                    a, b = t[s] + GUARD[cat[s]], t[i - 1] - GUARD[cat[s]]
                    if b - a >= ml.SEG_MS:
                        out.append({"day": date, "state": cat[s], "a": int(a), "b": int(b)})
                s = i
    for k, iv in enumerate(out):
        iv["iv"] = k
    return out


def build(ivs: list[dict]) -> pd.DataFrame:
    rows = []
    for path in ml.hour_files():
        d = np.load(path)
        t, f, X = d["t_ms"], d["f"], d["X"]
        hour = path.stem.split("_T")[1][:13]
        for iv in ivs:
            if iv["b"] < t[0] or iv["a"] > t[-1]:
                continue
            s = iv["a"]
            while s + ml.SEG_MS <= iv["b"]:
                sel = np.flatnonzero((t >= s) & (t < s + ml.SEG_MS))
                if len(sel) == ml.N_WIN:
                    row = {"day": iv["day"], "hour": hour, "t0": s, "state": iv["state"], "iv": iv["iv"]}
                    row.update(ml.features_for_segment(X[sel, :3, :], f))
                    rows.append(row)
                s += ml.SEG_MS
    return pd.DataFrame(rows)


def feature_sets(cols):
    fr = lambda c: int(c.split("_")[0].lstrip("ih"))
    spec = [c for c in cols if c.startswith(("ih", "h")) and "_" in c]
    return {"IH-BANT": [c for c in spec if c.startswith("ih") and 725 <= fr(c) <= 1225],
            "H-DUSUK": [c for c in spec if c.startswith("h") and not c.startswith("ih") and 100 <= fr(c) <= 650],
            "H-BANT": [c for c in spec if c.startswith("h") and not c.startswith("ih") and 700 <= fr(c) <= 1250],
            "TAM": spec}


def add_targets(df: pd.DataFrame, pw, ivs) -> pd.DataFrame:
    df = df.copy()
    df["P_kW"] = np.nan
    for date, d in pw.items():
        m = (df.day == date).to_numpy()
        df.loc[m, "P_kW"] = np.interp(df.t0[m] + ml.SEG_MS / 2, d.t, d.P_kW)          # G0
        # G5 placebo target for OFF segments: interpolate between the last F4 sample before the
        # OFF interval and the first F4 sample after it
        f4t, f4p = d.t[d.n == 4].to_numpy(), d.P_kW[d.n == 4].to_numpy()
        for iv in [v for v in ivs if v["day"] == date and v["state"] == "OFF"]:
            sm = m & (df.iv == iv["iv"]).to_numpy()
            before, after = f4t[f4t < iv["a"]], f4t[f4t > iv["b"]]
            if len(before) and len(after):
                t1, t2 = before[-1], after[0]
                p1, p2 = f4p[f4t == t1][0], f4p[f4t == t2][0]
                df.loc[sm, "P_cf_kW"] = np.interp(df.t0[sm] + ml.SEG_MS / 2, [t1, t2], [p1, p2])
    return df


def deltas(df: pd.DataFrame, cols: list[str], ivs) -> pd.DataFrame:
    """G2: subtract the mean of the immediately preceding OFF interval (same day, >= 3 segments,
    ending <= 15 min before the segment)."""
    off = df[df.state == "OFF"].groupby("iv")[cols].mean()
    nseg = df[df.state == "OFF"].groupby("iv").size()
    offs = sorted([v for v in ivs if v["state"] == "OFF" and nseg.get(v["iv"], 0) >= MIN_OFF_SEGS],
                  key=lambda v: (v["day"], v["b"]))
    rows = []
    for i, r in df[df.state.isin(["F4", "F3"])].iterrows():
        prev = [v for v in offs if v["day"] == r.day and v["b"] <= r.t0]
        if not prev or r.t0 - prev[-1]["b"] > MAX_GAP_MS:
            continue
        rows.append((i, prev[-1]["iv"]))
    idx = [i for i, _ in rows]
    D = df.loc[idx, ["day", "hour", "t0", "state", "iv", "P_kW"]].copy()
    D[cols] = df.loc[idx, cols].to_numpy() - off.loc[[k for _, k in rows], cols].to_numpy()
    return D


def lodo_reg(df, cols, target, make):
    out = []
    for d in sorted(df.day.unique()):
        te = (df.day == d).to_numpy()
        y = df[target].to_numpy()
        m = make().fit(df[cols].to_numpy()[~te], y[~te])
        p = m.predict(df[cols].to_numpy()[te])
        out.append({"test_day": d, "r2": r2_score(y[te], p), "spearman": spearmanr(y[te], p)[0],
                    "r2_mean_baseline": r2_score(y[te], np.full(te.sum(), y[~te].mean())), "n_test": int(te.sum()),
                    "pred": p, "idx": df.index[te]})
    return out


MODELS = {"Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
          "GBR": lambda: HistGradientBoostingRegressor(random_state=0)}


def run(df, ivs, pw):
    df = add_targets(df, pw, ivs)
    sets = feature_sets(list(df.columns))
    rows, preds = [], []
    D = deltas(df, sets["TAM"], ivs)
    D4 = D[D.state == "F4"]
    for sname, cols in sets.items():
        for mname, make in MODELS.items():
            for analysis, data, target in (("G2_delta", D4, "P_kW"),
                                           ("G5_raw_feed", df[df.state == "F4"], "P_kW"),
                                           ("G5_placebo_off", df[(df.state == "OFF") & df.P_cf_kW.notna()], "P_cf_kW")):
                for r in lodo_reg(data, cols, target, make):
                    rows.append({"analysis": analysis, "set": sname, "model": mname,
                                 **{k: v for k, v in r.items() if k not in ("pred", "idx")}})
                    if sname in ("IH-BANT", "H-DUSUK") and mname == "Ridge":
                        preds.append(pd.DataFrame({"analysis": analysis, "set": sname, "day": r["test_day"],
                                                   "true": data.loc[r["idx"], target].to_numpy(), "pred": r["pred"]}))
    # G6: F3 vs F4 from IH-BANT deltas
    band = sets["IH-BANT"]
    for d in sorted(D.day.unique()):
        te = (D.day == d).to_numpy()
        y = (D.state == "F3").to_numpy().astype(int)
        n3 = int(y[te].sum())
        if n3 < 10 or y[~te].sum() < 10:
            rows.append({"analysis": "G6_count", "set": "IH-BANT", "model": "LR", "test_day": d, "bal_acc": np.nan,
                         "n_test": int(te.sum()), "n_f3_test": n3, "note": "not testable (<10 F3 segments)"})
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
        m.fit(D[band].to_numpy()[~te], y[~te])
        rows.append({"analysis": "G6_count", "set": "IH-BANT", "model": "LR", "test_day": d,
                     "bal_acc": balanced_accuracy_score(y[te], m.predict(D[band].to_numpy()[te])),
                     "n_test": int(te.sum()), "n_f3_test": n3})
    res = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "plant_power_ml_folds.csv", index=False)
    pd.concat(preds).to_csv(OUT / "plant_power_ml_pred.csv", index=False)
    summ = res.groupby(["analysis", "set", "model"])[["r2", "spearman", "r2_mean_baseline", "bal_acc"]].mean().reset_index()
    summ.to_csv(OUT / "plant_power_ml_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))

    g = summ.set_index(["analysis", "set", "model"])
    r2 = lambda a, s: g.loc[(a, s, "Ridge"), "r2"]
    attrib = r2("G5_raw_feed", "IH-BANT") - r2("G5_placebo_off", "IH-BANT")
    g6 = res[res.analysis == "G6_count"]
    ba = g6.bal_acc.mean() if g6.bal_acc.notna().all() else np.nan
    verdict = {"K1_band_no_power": r2("G2_delta", "IH-BANT") < 0.20,
               "K2_power_in_emission": (r2("G2_delta", "H-DUSUK") >= 0.30) and
                                       (r2("G2_delta", "H-DUSUK") - r2("G2_delta", "IH-BANT") >= 0.20),
               "K3_band_attributable_r2": attrib, "K3_pass": attrib < 0.20,
               "K4_count_bal_acc": ba, "K4_count_not_reliable": (ba < 0.80) if np.isfinite(ba) else "not testable",
               "G2_r2_IHBANT": r2("G2_delta", "IH-BANT"), "G2_r2_HDUSUK": r2("G2_delta", "H-DUSUK"),
               "G2_r2_HBANT": r2("G2_delta", "H-BANT"), "G2_r2_TAM": r2("G2_delta", "TAM"),
               "n_G2_F4": len(D4), "n_F3": int((D.state == "F3").sum())}
    pd.DataFrame([verdict]).to_csv(OUT / "plant_power_ml_verdict.csv", index=False)
    print(pd.Series(verdict).to_string())


if __name__ == "__main__":
    pw = power_days()
    ivs = intervals(pw)
    df = build(ivs)
    print(df.groupby(["day", "state"]).size().unstack(fill_value=0))
    if "--run" in sys.argv:
        run(df, ivs, pw)
