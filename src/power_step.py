"""Grid impedance from a pure power step (relay already closed), no connection change.

Pre-registered in preregistrations/INDEX.md (rules P1-P7) before any result.
In every whole-plant ON event the relays close ~2 s before the power ramp. Between the zero-power
window (relay closed, P~0) and the feeding window 10-20 s after the ramp start only the power
changes, so dV = Z N dI_3 tests whether a power change alone measures Z (as switching does).
Outputs: results/power_step.csv, results/power_step_summary.csv, results/power_step_prediction.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_notch as an  # noqa: E402
import switching as sw  # noqa: E402

HARM = np.arange(5, 31)
HARM = HARM[HARM % 3 != 0]
FULL0, FULL1 = 50, 100                                   # P2: as analysis_switching.py
RESULTS = sw.ROOT / "results"


def gather():
    ev = pd.read_csv(RESULTS / "switching_on_events.csv")
    whole = ev[ev.cls == "whole"].groupby("hour").t_s.apply(set).to_dict()
    dV, NI = [], []
    for path in sw.hour_files():
        P = np.load(path)
        hr = sw.Hour(sw.hour_label(path), P["t_ms"], P["X"])
        ok = {hr.close_index(t) for t in whole.get(hr.label, set())}
        events = [(i, ip) for i, ip in hr.on if i in ok]
        d = np.zeros((len(events), len(HARM), 3), complex)
        c = np.zeros_like(d)
        for k, h in enumerate(HARM):
            V, I = hr.rotated(10 * h, sw.STEP_Z1)              # source frame, as the switching steps
            for e, (i, ip) in enumerate(events):
                zp, full = slice(i + 1, ip - 1), slice(ip + FULL0, ip + FULL1)
                d[e, k] = V[full].mean(0) - V[zp].mean(0)
                c[e, k] = sw.N_INV * (I[full].mean(0) - I[zp].mean(0))
        dV.append(d); NI.append(c)
        print(f"{hr.label}: {len(events)} whole-plant power steps", flush=True)
        del hr, P
    return np.concatenate(dV), np.concatenate(NI)


def main():
    c = an.compute(verbose=False)
    sel = np.isin(an.HARM, HARM)
    Zsw = c.Zc[sel]
    dV, NI = gather()
    assert len(dV) == 48, len(dV)
    Zp, sd = sw.z_ls(dV, NI), sw.z_ls_sd(dV, NI)
    use = sd / np.abs(Zp) < 0.3
    fz = 50 * HARM
    rows = [dict(f_hz=50 * h, phase=ph, Z_power_ohm=abs(Zp[k, p]), Zang_power_deg=np.degrees(np.angle(Zp[k, p])),
                 sd_rel=sd[k, p] / abs(Zp[k, p]), usable=bool(use[k, p]),
                 Z_switch_ohm=abs(Zsw[k, p]), Zang_switch_deg=np.degrees(np.angle(Zsw[k, p])),
                 rel_diff=abs(Zp[k, p] - Zsw[k, p]) / abs(Zsw[k, p]))
            for k, h in enumerate(HARM) for p, ph in enumerate("abc")]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "power_step.csv", index=False, float_format="%.4g")

    a = df[df.usable]
    med = float(a.rel_diff.median()) if len(a) else np.nan
    k950, k1150 = int(np.flatnonzero(HARM == 19)[0]), int(np.flatnonzero(HARM == 23)[0])
    r950 = abs(Zp[k950, 0]) / abs(Zsw[k950, 0])
    d950 = float(np.degrees(np.angle(Zp[k950, 0] / Zsw[k950, 0])))
    band = np.isin(HARM, [14, 16, 17, 19, 20, 22, 23, 25])
    n_band_a = int(use[band, 0].sum())
    pred_score = {}
    if n_band_a >= 4:
        ua = use[:, 0]
        pred = sw.ratio_prediction(sw.interp_complex(an.F_ALL, fz[ua], Zp[ua, 0]), c.Ym[:, 0], c.Yc[:, 0])
        s = an.score(pred, c.kit, c.ih)
        pred_score = dict(pred_corr=s["corr"], pred_med_err=s["med_abs_err"], pred_r2=s["r2"],
                          pred_notch_hz=int(an.F_ALL[c.ih][np.argmin(pred[c.ih])]),
                          kit_notch_hz=int(an.F_ALL[c.ih][np.nanargmin(c.kit[c.ih])]))
        pd.DataFrame({"f_hz": an.F_ALL, "pred_power_a": pred, "pred_switch_a": c.pred[:, 0], "kit_a": c.kit}).to_csv(
            RESULTS / "power_step_prediction.csv", index=False, float_format="%.4g")
    cond_a = bool(len(a) and med <= 0.30)
    cond_b = bool(use[k950, 0] and abs(r950 - 1) <= 0.30 and abs(d950) <= 20)
    verdict = ("fails" if n_band_a < 4 else "works" if cond_a and cond_b else "partial" if cond_a or cond_b else "fails")
    summ = dict(n_events=len(dV), n_usable=int(use.sum()), n_total=int(use.size), n_band_usable_a=n_band_a,
                median_rel_diff=med, z950a_power_ohm=abs(Zp[k950, 0]),
                z950a_power_deg=float(np.degrees(np.angle(Zp[k950, 0]))), z950a_sd_rel=sd[k950, 0] / abs(Zp[k950, 0]),
                z950a_ratio=r950, z950a_angle_diff_deg=d950,
                resonance_sign_a=bool(np.angle(Zp[k950, 0]) > 0 and np.angle(Zp[k1150, 0]) < 0),
                cond_a=cond_a, cond_b=cond_b, verdict=verdict, **pred_score)
    pd.DataFrame([summ]).to_csv(RESULTS / "power_step_summary.csv", index=False, float_format="%.4g")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    for k, v in summ.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
