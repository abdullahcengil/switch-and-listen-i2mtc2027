"""Baseline: identify the mechanism from the voltage ratio alone (no current measurement).

This is what one can do with voltages only: fit a circuit to the measured ratio
V_on/V_off = 1/(1 + Z_grid Y_plant). Two models, both fixed before looking at the result:

  A  "inverter filter" (the early fit of this project, explore/lcl_fit.py, KIT's first
     hypothesis): textbook grid R_g + jwL_g, plant = series R_f-L_f-C branch (a filter trap).
  B  "grid resonance" (the mechanism found with currents): grid (R_g + jwL_g) || C_g,
     plant = pure conductance G.

Both are fitted to the KIT phase-a ratio (80 events) at the interharmonic groups >= 100 Hz;
harmonics are held out. The ratio depends only on the product Z_grid Y_plant: scaling the
grid impedance by k and the plant admittance by 1/k gives the same ratio, so absolute values
are not identified. Only shapes are. We therefore compare scale-free quantities with the
separately measured Z (switching steps) and Y (natural fluctuations):
  * |Y(950 Hz)| / |Y(250 Hz)| and |Z(950 Hz)| / |Z(250 Hz)| (measured: the regression and step values
    at the two harmonics)
  * the swing of the angle of Y and of Z over 700-1250 Hz; a resonance turns the angle through
    ~180 deg, so the side (grid or inverter) whose angle swings by more than 90 deg holds the
    resonance, and its 0-deg crossing gives the frequency.

Outputs: results/baseline_voltage_fit.csv (per frequency), results/baseline_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_notch as an  # noqa: E402
import switching as sw  # noqa: E402

RESULTS = sw.ROOT / "results"


def model_a(p, w):
    Rg, Lg, Rf, Lf, C = np.exp(p)
    return Rg + 1j * w * Lg, 1 / (Rf + 1j * w * Lf + 1 / (1j * w * C))


def model_b(p, w):
    Rg, Lg, Cg, G = np.exp(p)
    return 1 / (1 / (Rg + 1j * w * Lg) + 1j * w * Cg), G + 0 * w


STARTS = {
    "A": [[0.02, Lg, 0.05, Lf, C] for Lg in (5e-5, 2e-4, 1e-3) for Lf in (2e-4, 1e-3, 5e-3) for C in (5e-6, 2e-5, 1e-4)],
    "B": [[0.02, Lg, Cg, G] for Lg in (5e-5, 2e-4, 1e-3) for Cg in (5e-5, 2e-4, 1e-3) for G in (0.1, 1.0)],
}
MODELS = {"A": model_a, "B": model_b}
NAMES = {"A": "grid R+jwL, inverter series R-L-C (filter trap)",
         "B": "grid (R+jwL)||C, inverter conductance G"}


def ratio(Zg, Yp):
    return np.abs(1 / (1 + Zg * Yp))


def fit(key, f, meas):
    w = 2 * np.pi * f
    res = lambda p: np.log(ratio(*MODELS[key](p, w))) - np.log(meas)
    return min((least_squares(res, np.log(s), max_nfev=5000) for s in STARTS[key]), key=lambda r: r.cost).x


def r2_log(pred, meas):
    lp, lm = np.log(pred), np.log(meas)
    return 1 - np.sum((lm - lp) ** 2) / np.sum((lm - lm.mean()) ** 2)


def zero_cross(f, ang, lo=700, hi=1250):
    """First frequency in [lo, hi] where the angle changes sign from + to - (linear interpolation)."""
    for i in range(len(f) - 1):
        if lo <= f[i] <= hi and ang[i] > 0 >= ang[i + 1]:
            return f[i] + (f[i + 1] - f[i]) * ang[i] / (ang[i] - ang[i + 1])
    return np.nan


def swing(f, ang, lo=700, hi=1250):
    m = (f >= lo) & (f <= hi)
    return ang[m].max() - ang[m].min()


def located(row):
    if row["Z_swing_deg"] > 90 >= row["Y_swing_deg"]:
        return "grid", row["Z_cross_hz"]
    if row["Y_swing_deg"] > 90 >= row["Z_swing_deg"]:
        return "inverter", row["Y_cross_hz"]
    return "unclear", np.nan


def main():
    c = an.compute(verbose=False)
    F, kit = an.F_ALL, c.kit
    w = 2 * np.pi * F
    ih = (F >= 100) & (F % 50 != 0) & np.isfinite(kit)
    hh = (F >= 100) & (F % 50 == 0) & np.isfinite(kit)
    i250, i950 = F == 250, F == 950

    # measured, phase a: Z at reliable harmonics (interpolated as in the paper), Y model
    Zm, Ym = c.Zi[:, 0], c.Ym[:, 0]
    rel = c.rel[:, 0]
    zm_f, zm_ang = c.fz[rel], np.degrees(np.angle(c.Zc[rel, 0]))
    s = an.score(c.pred[:, 0], kit, c.ih)
    rows = [dict(model="measured (Z from steps, Y from fluctuations), no fit",
                 r2_fit_ih=r2_log(c.pred[ih, 0], kit[ih]), r2_heldout_h=r2_log(c.pred[hh, 0], kit[hh]),
                 r2_band_ih=s["r2"], corr_band_ih=s["corr"], med_err_band_ih=s["med_abs_err"],
                 # measured shapes from the measured values at the two harmonics (both robust for Y):
                 # the branch model underestimates Y below 400 Hz, so it is not used here (28 Sep 2026)
                 Y_shape=abs(c.Yols[i950, 0][0]) / abs(c.Yols[i250, 0][0]),
                 Z_shape=abs(Zm[i950][0]) / abs(Zm[i250][0]),
                 Y_cross_hz=zero_cross(F, np.degrees(np.angle(Ym))), Z_cross_hz=zero_cross(zm_f, zm_ang),
                 Y_swing_deg=swing(F, np.degrees(np.angle(Ym))), Z_swing_deg=swing(zm_f, zm_ang),
                 notch_hz=F[c.ih][np.argmin(c.pred[c.ih, 0])])]
    per_f = {"f_hz": F, "kind": np.where(F % 50, "IH", "H"), "kit_a": kit, "zero_fit_pred": c.pred[:, 0],
             "Z_meas_ohm": np.abs(Zm), "Zang_meas_deg": np.degrees(np.angle(Zm)),
             "Y_meas_mS": 1000 * np.abs(Ym), "Yang_meas_deg": np.degrees(np.angle(Ym))}

    for key in ("A", "B"):
        p = fit(key, F[ih], kit[ih])
        Zg, Yp = MODELS[key](p, w)
        pred = ratio(Zg, Yp)
        # scale-free check: the product is all that is identified
        k = 7.3
        Zk, Yk = Zg * k, Yp / k
        assert np.allclose(ratio(Zk, Yk), pred)
        # anchor the scale at the measured |Z(250 Hz)| only for display: Y per inverter = Y_plant / (k N)
        kd = abs(Zm[i250][0]) / abs(Zg[i250][0])
        s = an.score(pred, kit, c.ih)
        rows.append(dict(model=f"{key}: {NAMES[key]}", r2_fit_ih=r2_log(pred[ih], kit[ih]),
                         r2_heldout_h=r2_log(pred[hh], kit[hh]),
                         r2_band_ih=s["r2"], corr_band_ih=s["corr"], med_err_band_ih=s["med_abs_err"],
                         Y_shape=abs(Yp[i950][0]) / abs(Yp[i250][0]), Z_shape=abs(Zg[i950][0]) / abs(Zg[i250][0]),
                         Y_cross_hz=zero_cross(F, np.degrees(np.angle(Yp))),
                         Z_cross_hz=zero_cross(F, np.degrees(np.angle(Zg))),
                         Y_swing_deg=swing(F, np.degrees(np.angle(Yp))), Z_swing_deg=swing(F, np.degrees(np.angle(Zg))),
                         notch_hz=F[c.ih][np.argmin(pred[c.ih])],
                         params=" ".join(f"{v:.4g}" for v in np.exp(p))))
        per_f[f"fit{key}_pred"] = pred
        per_f[f"fit{key}_Z_ohm"] = np.abs(Zg) * kd
        per_f[f"fit{key}_Zang_deg"] = np.degrees(np.angle(Zg))
        per_f[f"fit{key}_Y_mS"] = 1000 * np.abs(Yp) / (kd * sw.N_INV)
        per_f[f"fit{key}_Yang_deg"] = np.degrees(np.angle(Yp))
    RESULTS.mkdir(exist_ok=True)
    for r in rows:
        r["resonance_in"], r["resonance_hz"] = located(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(RESULTS / "baseline_summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(per_f).to_csv(RESULTS / "baseline_voltage_fit.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    print(summ.drop(columns="params").to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nfitted parameters (absolute values are not identified):")
    for r in rows[1:]:
        print(f"  {r['model']}: {r['params']}")


if __name__ == "__main__":
    main()
