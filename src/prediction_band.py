"""Uncertainty of the zero-fit prediction: bootstrap over hours (Fig. 5 band, paper Sec. III-E).

Fixed before looking at the result (27 Sep 2026), so that nothing is tuned to it:
  * Resampling unit = raw hour. Each of B = 500 resamples draws the 16 hours with replacement
    and repeats the whole chain on them: Z by least squares over the switching steps of the
    drawn hours, Y from the drawn hours' fluctuation sums (OLS + IV agreement rule and branch fit
    exactly as in analysis_notch.compute), the relay-open capacitance from the drawn hours,
    prediction |(1 + Z N Y_c) / (1 + Z N Y)|.
  * The harmonics used for Z stay those of the main analysis (reliable, non-triplen); the rule
    is not re-applied per resample.
  * Reported: the 90 % band (5th-95th percentile) of the predicted phase-a ratio; how many of the
    KIT interharmonic points in 700-1250 Hz fall inside it; the 90 % interval of the correlation
    and the median |error| against KIT; the share of resamples whose notch minimum lies at the
    measured frequency.
Added 28 Sep 2026 (pre-registered in preregistrations/INDEX.md, D5): the measured
ratio has its own uncertainty. Its 90 % interval comes from B = 500 bootstrap resamples of the
80 KIT events (median of the log ratio, as for the measured ratio itself); reported is at how
many interharmonic points this interval and the prediction band overlap.
Outputs: results/prediction_band.csv (per frequency), results/prediction_band_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_notch as an  # noqa: E402
import switching as sw  # noqa: E402

B = 500
LEVEL = (5, 95)


def one_prediction(c, hours: np.ndarray) -> np.ndarray:
    """Phase-a prediction from the drawn hours (indices into c.D['labels'], with repeats)."""
    D = c.D
    steps = np.concatenate([np.flatnonzero(D["step_hour"] == D["labels"][h]) for h in hours])
    Z = sw.z_ls(D["dV"][steps], D["NI"][steps])
    S = D["sums"][hours].sum(0)
    Yols, Yiv = -S[0] / S[1].real, {1: -S[2] / S[3], 2: -S[4] / S[5]}
    q, *_ = sw.fit_y_branch(an.F_ALL, Yols[:, 0], {L: Y[:, 0] for L, Y in Yiv.items()})
    Ym = sw.y_branch(q, c.w)
    Yc = 1j * c.w * an.capacitance(D["caps"][hours].sum(0))[0]
    k = c.rel[:, 0]
    return sw.ratio_prediction(sw.interp_complex(an.F_ALL, c.fz[k], Z[k, 0]), Ym, Yc)


def main():
    c = an.compute(verbose=False)
    rng = np.random.default_rng(7)
    n_h = len(c.D["labels"])
    P = np.array([one_prediction(c, rng.integers(0, n_h, n_h)) for _ in range(B)])      # (B, nf)
    lo, hi = np.percentile(P, LEVEL, axis=0)

    LR, _ = an.kit_event_logratios()                                                   # (80, nf)
    rng_k = np.random.default_rng(11)
    K = np.array([np.exp(np.nanmedian(LR[rng_k.integers(0, len(LR), len(LR))], 0)) for _ in range(B)])
    k_lo, k_hi = np.percentile(K, LEVEL, axis=0)

    F, ih, kit = an.F_ALL, c.ih, c.kit
    pd.DataFrame({"f_hz": F, "pred_a": c.pred[:, 0], "band_lo": lo, "band_hi": hi, "kit_a": kit,
                  "kit_lo": k_lo, "kit_hi": k_hi}).to_csv(
        sw.ROOT / "results" / "prediction_band.csv", index=False, float_format="%.4f")

    inside = (kit[ih] >= lo[ih]) & (kit[ih] <= hi[ih])
    overlap = (k_hi[ih] >= lo[ih]) & (k_lo[ih] <= hi[ih])
    scores = [an.score(p, kit, ih) for p in P]
    corr = np.array([s["corr"] for s in scores])
    err = np.array([s["med_abs_err"] for s in scores])
    meas_notch = F[ih][np.nanargmin(kit[ih])]
    notch = F[ih][np.argmin(P[:, ih], axis=1)]
    width = hi[ih] - lo[ih]
    rows = [("n_resamples", B), ("n_ih_points", int(ih.sum())), ("n_inside", int(inside.sum())),
            ("n_overlap_with_kit_interval", int(overlap.sum())),
            ("corr_lo", np.percentile(corr, LEVEL[0])), ("corr_hi", np.percentile(corr, LEVEL[1])),
            ("err_lo", np.percentile(err, LEVEL[0])), ("err_hi", np.percentile(err, LEVEL[1])),
            ("notch_share_at_measured", float(np.mean(notch == meas_notch))), ("measured_notch_hz", meas_notch),
            ("band_width_median", float(np.median(width))), ("band_width_max", float(width.max())),
            ("kit_width_median", float(np.median(k_hi[ih] - k_lo[ih])))]
    df = pd.DataFrame(rows, columns=["quantity", "value"])
    df.to_csv(sw.ROOT / "results" / "prediction_band_summary.csv", index=False, float_format="%.4f")
    print(df.to_string(index=False))
    print("outside the band:", [(int(f), round(float(k), 3), round(float(l), 3), round(float(h), 3))
                                for f, k, l, h, o in zip(F[ih], kit[ih], lo[ih], hi[ih], inside) if not o])
    print("no overlap with the measured 90 % interval:", [int(f) for f, o in zip(F[ih], overlap) if not o])
    vals, cnt = np.unique(notch, return_counts=True)
    print("notch minimum over resamples:", dict(zip(vals.tolist(), cnt.tolist())))


if __name__ == "__main__":
    main()
