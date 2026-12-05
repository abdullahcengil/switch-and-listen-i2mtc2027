"""Descriptive companion to src/plant_state_ml.py (post hoc, declared as such in
preregistrations/INDEX.md): what separates FEED from OFF segments?

For each interharmonic group 725-1225 Hz and phase: the FEED/OFF ratio of the
rms voltage (10 ** mean log10 difference, per day and pooled) and the class
separation |mean difference| / sd(OFF) of the log level. No model is refitted
and nothing here feeds back into the pre-registered test.

    python src/plant_state_fingerprint.py  -> results/plant_state_fingerprint.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plant_state_ml import build_dataset  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    df = build_dataset()
    rows = []
    for k in range(14, 25):
        f = 50 * k + 25
        for ph in "abc":
            c = f"ih{f}_{ph}"
            for day, g in list(df.groupby("day")) + [("pooled", df)]:
                on, off = g.loc[g.y == 1, c], g.loc[g.y == 0, c]
                d = on.mean() - off.mean()
                rows.append({"day": day, "f_hz": f, "phase": ph, "ratio": 10 ** d,
                             "separation": abs(d) / off.std()})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plant_state_fingerprint.csv", index=False)
    print(out[out.day == "pooled"].pivot(index="f_hz", columns="phase", values="ratio").round(2))


if __name__ == "__main__":
    main()
