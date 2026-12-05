"""Convert raw EDR XML hours into complex 200 ms spectra (voltage and current).

Uses 10-cycle (200 ms, 5000-sample) rectangular windows as in IEC 61000-4-7,
giving 5 Hz bins. Voltage and current come from the same window, so the phase
of I(f)/V(f) is meaningful. Output per hour: data/processed/<stem>_phasors.npz
    t_ms      (n_windows,)            window start, UTC epoch ms
    f         (n_bins,)               0..2000 Hz in 5 Hz steps
    X         (n_windows, 6, n_bins)  complex64 peak-amplitude phasors,
                                      channels La, Lb, Lc, LA, LB, LC
Option --window hann (uncertainty budget, preregistrations/INDEX.md,
A2 row 5): periodic Hann window, amplitude scaled by 2 / sum(w), output to data/processed_hann/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from edr_reader import FS, iter_blocks

ROOT = Path(__file__).resolve().parents[1]
WINDOW = FS // 5            # 200 ms
F_MAX = 2000
N_BINS = F_MAX // 5 + 1


def process(path: Path, window: str = "rect") -> Path:
    w = np.ones(WINDOW) if window == "rect" else 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW)
    times, spectra = [], []
    for block in iter_blocks(path):
        frames = block.data[:6].reshape(6, 5, WINDOW).transpose(1, 0, 2)
        spectrum = np.fft.rfft(frames * w, axis=-1)[..., :N_BINS] * (2.0 / w.sum())
        spectra.append(spectrum.astype(np.complex64))
        times.extend(block.t0_ms + 200 * np.arange(5))
    folder = ROOT / "data" / ("processed" if window == "rect" else f"processed_{window}")
    folder.mkdir(exist_ok=True)
    out = folder / (path.stem + "_phasors.npz")
    np.savez(out, t_ms=np.asarray(times, dtype=np.int64),
             f=5.0 * np.arange(N_BINS), X=np.concatenate(spectra, axis=0))
    print(f"{path.name}: {len(times)} windows -> {out.name}")
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    window = "rect"
    if "--window" in args:
        k = args.index("--window")
        window = args[k + 1]
        del args[k:k + 2]
    assert window in ("rect", "hann"), window
    paths = [Path(p) for p in args] or sorted((ROOT / "data" / "raw").glob("*.xml"))
    for p in paths:
        process(p, window)
