"""Does inverter 3 carry zero-sequence current? (Justifies excluding triplen harmonics, Sec. II-E.)

In every raw hour, over steady feeding windows: zero-sequence current I0 = (Ia + Ib + Ic) / 3 and
voltage V0 = (Va + Vb + Vc) / 3 from the unrotated phasors of the same 200 ms window, at the
triplen harmonics 150-1050 Hz; for comparison the phase current and voltage at 950 Hz.
Output: results/zero_sequence.csv (mean magnitudes over hours, peak-amplitude phasors)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import switching as sw  # noqa: E402

TRIPLEN = (3, 9, 15, 21)


def main():
    rows = []
    for path in sw.hour_files():
        P = np.load(path)
        hr = sw.Hour(sw.hour_label(path), P["t_ms"], P["X"])
        s = hr.steady_on()
        for h in TRIPLEN + (19,):
            X = hr.X[s][:, :, 10 * h]
            rows.append(dict(hour=hr.label, f_hz=50 * h,
                             I0_A=np.abs(X[:, 3:6].mean(1)).mean(), V0_V=np.abs(X[:, 0:3].mean(1)).mean(),
                             Iph_A=np.abs(X[:, 3:6]).mean(), Vph_V=np.abs(X[:, 0:3]).mean()))
        del hr, P
    df = pd.DataFrame(rows).groupby("f_hz")[["I0_A", "V0_V", "Iph_A", "Vph_V"]].mean().reset_index()
    df.to_csv(sw.ROOT / "results" / "zero_sequence.csv", index=False, float_format="%.4f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
