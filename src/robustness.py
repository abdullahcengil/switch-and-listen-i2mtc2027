"""Robustness table: every grid-impedance / admittance variant tried, scored the same way
(phase a, KIT 80-event ratio, interharmonics 700-1250 Hz). Output: results/robustness.csv"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_notch as an  # noqa: E402
import switching as sw  # noqa: E402

c = an.compute(verbose=False)
F, fz, w, p = an.F_ALL, c.fz, 2 * np.pi * an.F_ALL, 0
dV, NI = c.D["dV"], c.D["NI"]
nontrip = (an.HARM % 3 != 0)


def rl_low():
    """R + jwL averaged from harmonics 5, 7, 11, 13 (median-of-ratios), extrapolated."""
    Z = sw_cmed(dV / NI)
    k = np.isin(an.HARM, [5, 7, 11, 13])
    R = Z[k, p].real.mean(); L = (Z[k, p].imag / (2 * np.pi * fz[k])).mean()
    return R + 1j * w * L


def sw_cmed(z):
    return np.median(z.real, 0) + 1j * np.median(z.imag, 0)


def rlc_parallel(Zc, sd, mask):
    def zm(q, ww):
        R, L, C = np.exp(q)
        return 1 / (1 / (R + 1j * ww * L) + 1j * ww * C)
    wz = 2 * np.pi * fz[mask]
    res = lambda q: np.concatenate([((zm(q, wz) - Zc[mask]) / sd[mask]).real, ((zm(q, wz) - Zc[mask]) / sd[mask]).imag])
    best = min((least_squares(res, np.log([0.15, 1.2e-4, c0])) for c0 in (5e-5, 1e-4, 2e-4, 4e-4)), key=lambda r: r.cost)
    return zm(best.x, w)


Zmed = sw_cmed(dV / NI)
rng = np.random.default_rng(1)
Zmed_sd = np.sqrt(np.var([sw_cmed((dV / NI)[rng.integers(0, len(dV), len(dV))]).real for _ in range(300)], 0)
                  + np.var([sw_cmed((dV / NI)[rng.integers(0, len(dV), len(dV))]).imag for _ in range(300)], 0))
Zls, Zls_sd = c.Zc, c.Zsd
rel_med = Zmed_sd[:, p] / np.abs(Zmed[:, p]) < 0.3
rel_ls = Zls_sd[:, p] / np.abs(Zls[:, p]) < 0.3
interp = lambda Z, m: sw.interp_complex(F, fz[m], Z[m, p])
Y_model, Y_ols = c.Ym[:, p], c.Yols[:, p]
# ON steps only (off -> connected at zero power: no emission change); added 28 Sep 2026 by the
# pre-registered check in preregistrations/INDEX.md (K1-K3), reported whatever it gives
on0 = c.D["kinds"] == "ON0"
Zon, Zon_sd = sw.z_ls(dV[on0], NI[on0]), sw.z_ls_sd(dV[on0], NI[on0])
rel_on = Zon_sd[:, p] / np.abs(Zon[:, p]) < 0.3

variants = [
    ("Z: R+jwL from 250-650 Hz, extrapolated", rl_low(), Y_model),
    ("Z: (R+jwL)||C fitted to reliable harmonics", rlc_parallel(Zls[:, p], Zls_sd[:, p], rel_ls & nontrip), Y_model),
    ("Z: median of step ratios, reliable harmonics", interp(Zmed, rel_med), Y_model),
    ("Z: least squares, reliable harmonics", interp(Zls, rel_ls), Y_model),
    ("Z: least squares, reliable non-triplen (final)", interp(Zls, rel_ls & nontrip), Y_model),
    ("Z: least squares, ON steps only (no emission), reliable non-triplen", interp(Zon, rel_on & nontrip), Y_model),
    ("final Z, Y: raw OLS at each frequency (no model)", interp(Zls, rel_ls & nontrip), Y_ols),
]
rows = []
for name, Z, Y in variants:
    pred = sw.ratio_prediction(Z, Y, c.Yc[:, p])
    s = an.score(pred, c.kit, c.ih)
    rows.append(dict(variant=name, r2_log=s["r2"], corr=s["corr"], median_abs_err=s["med_abs_err"],
                     pred_950=pred[F == 950][0], notch_min_hz=int(F[c.ih][np.argmin(pred[c.ih])])))
df = pd.DataFrame(rows)
print(f"measured (KIT, phase a): ratio at 950 Hz {c.kit[F == 950][0]:.2f}, notch minimum (IH) "
      f"{int(F[c.ih][np.nanargmin(c.kit[c.ih])])} Hz")
print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
df.to_csv(sw.ROOT / "results" / "robustness.csv", index=False, float_format="%.4f")
