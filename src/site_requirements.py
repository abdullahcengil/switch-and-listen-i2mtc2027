"""How much data does Switch & Listen need at another site? Answered by subsampling this site.

  * switch: relative uncertainty of Z at 950 Hz (phase a) from n switching steps, n = 5 ... all,
    as the spread of the least-squares estimate over bootstrap samples of n steps; it follows
    c / sqrt(n), and c gives the steps needed for +-10 % and +-5 %.
  * listen: spread of the OLS admittance at 950 Hz (phase a) between single hours of steady
    operation, i.e. what one hour of recording gives.
  * what-if for an operator: the predicted ratio at the notch interharmonic (975 Hz) if the plant
    had twice as many inverters (same Z, Y and relay-open capacitance per inverter) - a model
    prediction, not a measurement. (Until 28 Sep 2026 at the 950 Hz harmonic; moved to the
    interharmonic because (2) describes the part of V the plant does not emit, D6 of
    preregistrations/INDEX.md)

Output: results/site_requirements.csv (one row per quantity)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_notch as an  # noqa: E402
import switching as sw  # noqa: E402


def main():
    c = an.compute(verbose=False)
    k = an.HARM == 19                                       # 950 Hz
    dV, NI = c.D["dV"][:, k, 0], c.D["NI"][:, k, 0]         # (n_steps, 1), phase a
    z_all = sw.z_ls(dV, NI)[0]
    rng = np.random.default_rng(3)
    rows = []
    for n in (5, 10, 20, 40, 80, len(dV)):
        z = np.array([sw.z_ls(dV[j], NI[j])[0] for j in (rng.integers(0, len(dV), n) for _ in range(2000))])
        rows.append(dict(quantity="Z950_rel_sd", n=n, value=np.sqrt(np.mean(np.abs(z - z_all) ** 2)) / abs(z_all)))
    c1 = np.median([r["value"] * np.sqrt(r["n"]) for r in rows])     # relative sd of a single step
    rows.append(dict(quantity="Z950_rel_sd_single_step", n=1, value=c1))
    for tol in (0.10, 0.05):
        rows.append(dict(quantity=f"steps_for_{int(100 * tol)}pct", n=int(np.ceil((c1 / tol) ** 2)), value=tol))

    S = c.D["sums"]                                         # (hours, 6, nf, 3)
    f = an.F_ALL == 950
    y_h = -S[:, 0, f, 0] / S[:, 1, f, 0].real               # OLS per hour, phase a
    y_all = -S[:, 0, f, 0].sum() / S[:, 1, f, 0].real.sum()
    rel_one = float(np.sqrt(np.mean(np.abs(y_h - y_all) ** 2)) / abs(y_all))
    rows.append(dict(quantity="Y950_rel_sd_one_hour", n=1, value=rel_one))
    rows.append(dict(quantity="Y950_rel_sd_all_hours", n=len(y_h), value=rel_one / np.sqrt(len(y_h))))

    fn = an.F_ALL == 975
    for mult in (1, 2):
        r = sw.ratio_prediction(c.Zi[fn, 0], mult * c.Ym[fn, 0], mult * c.Yc[fn, 0])
        rows.append(dict(quantity="ratio975_pred_N_times", n=mult, value=float(r[0])))
    df = pd.DataFrame(rows)
    df.to_csv(sw.ROOT / "results" / "site_requirements.csv", index=False, float_format="%.4f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
