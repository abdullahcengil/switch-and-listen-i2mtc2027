"""N test: does the plant act like N = 4 copies of the measured inverter 3?

Pre-registered before computing: preregistrations/INDEX.md
Whole-plant relay-close (ON0) steps give M = dV / dI_3 = N Z. In the 7 isolated events the other three
inverters already feed, so inverter 3 sees the grid in parallel with them: K = Z / (1 + Y_others Z).
One-scale model (the others act like N - 1 copies of inverter 3 in step current and admittance):
    K(N) = M / (N + (N - 1) M Y).
N_hat = argmin over a grid N = 1.00..12.00 of sum |dV - K(N) dI_3|^2 over the isolated steps and the
main analysis' reliable (harmonic, phase) set. 95 % interval: bootstrap, isolated and whole-plant events
drawn separately, B = 2000, seed 2029. Decision: interval contains 4 and excludes 3 and 5 -> supported;
contains 4 and 3 or 5 -> consistent, not decisive; excludes 4 -> contradicts.
Secondary rows (same method): S1 M from all 128 steps, S2 M from 21 Sep ON0 steps only, S3 raw OLS Y.
Descriptive: Z_iso = K / (1 - 3 K Y) per harmonic and phase.
Outputs: results/n_test.csv, results/n_test_harmonics.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_notch as an  # noqa: E402
import switching as sw  # noqa: E402

RESULTS = sw.ROOT / "results"
B, SEED = 2000, 2029
GRID = np.round(np.arange(1.0, 12.0 + 1e-9, 0.01), 2)
K950 = list(an.HARM).index(19)


def isolated_steps():
    """dV and dI_3 (not multiplied by N) of the isolated events' ON0 steps, each (n, nh, 3)."""
    ev = pd.read_csv(RESULTS / "switching_on_events.csv")
    iso = ev[ev.cls == "isolated"].groupby("hour").t_s.apply(set).to_dict()
    dV, dI, where = [], [], []
    for path in sw.hour_files():
        lab = sw.hour_label(path)
        if lab not in iso:
            continue
        P = np.load(path)
        hr = sw.Hour(lab, P["t_ms"], P["X"])
        on_ok = {hr.close_index(t) for t in iso[lab]}
        d, ni, kinds = sw.step_dv_i(hr, an.HARM, on_ok)
        k = np.array(kinds) == "ON0"
        dV.append(d[k]); dI.append(ni[k] / sw.N_INV); where += [lab] * int(k.sum())
        del hr, P
    return np.concatenate(dV), np.concatenate(dI), where


def transfer(dV, dI):
    """Least-squares dV / dI_3 over steps, per harmonic and phase."""
    return (dV * dI.conj()).sum(0) / (np.abs(dI) ** 2).sum(0)


def n_hat(dVi, dIi, M, Y, rel):
    """Grid least squares for N; returns (N_hat, at_boundary)."""
    K = M[None] / (GRID[:, None, None] + (GRID[:, None, None] - 1) * M[None] * Y[None])   # (g, nh, 3)
    r = dVi[None] - K[:, None] * dIi[None]                                              # (g, s, nh, 3)
    S = (np.abs(r) ** 2 * rel[None, None]).sum((1, 2, 3))
    j = int(np.argmin(S))
    return GRID[j], j in (0, len(GRID) - 1)


def main():
    c = an.compute(verbose=False)
    D, rel = c.D, c.rel
    ih = [int(np.flatnonzero(an.F_ALL == 50 * h)[0]) for h in an.HARM]
    Y = {"branch": c.Ym[ih], "ols": c.Yols[ih]}

    dVi, dIi, where = isolated_steps()
    print(f"isolated ON0 steps: {len(dVi)} ({', '.join(where)})")
    assert len(dVi) == 7

    dVw, dIw = D["dV"], D["NI"] / sw.N_INV
    kinds, hours = D["kinds"], D["step_hour"]
    sel = {"primary": kinds == "ON0",
           "S1_all128": np.ones(len(kinds), bool),
           "S2_21sep": (kinds == "ON0") & np.char.startswith(hours.astype(str), "2024-09-21"),
           "S3_olsY": kinds == "ON0"}
    rows = []
    rng = np.random.default_rng(SEED)
    draws_i = [rng.integers(0, 7, 7) for _ in range(B)]
    for name, m in sel.items():
        wi = np.flatnonzero(m)
        Yv = Y["ols"] if name == "S3_olsY" else Y["branch"]
        M = transfer(dVw[wi], dIw[wi])
        est, edge = n_hat(dVi, dIi, M, Yv, rel)
        rngw = np.random.default_rng(SEED + 1)
        boot = []
        for bi in draws_i:
            bw = wi[rngw.integers(0, len(wi), len(wi))]
            boot.append(n_hat(dVi[bi], dIi[bi], transfer(dVw[bw], dIw[bw]), Yv, rel)[0])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        verdict = ("contradicts" if not lo <= 4 <= hi else
                   "supported" if lo > 3 and hi < 5 else "consistent_not_decisive")
        rows.append(dict(row=name, n_whole_steps=len(wi), N_hat=est, at_boundary=edge, ci_lo=lo, ci_hi=hi,
                         boot_at_boundary=float(np.mean(np.isin(boot, GRID[[0, -1]]))), verdict=verdict))
        print(f"{name:10s} ({len(wi):3d} whole steps): N_hat {est:.2f}{' (boundary)' if edge else ''}, "
              f"95 % [{lo:.2f}, {hi:.2f}] -> {verdict}")

    # --- descriptive: Z from the isolated steps assuming the others are three copies of inverter 3
    M_on = transfer(dVw[kinds == "ON0"], dIw[kinds == "ON0"])
    M_all = transfer(dVw, dIw)
    K = transfer(dVi, dIi)
    Yb = Y["branch"]
    Ziso = K / (1 - 3 * K * Yb)
    Kpred = M_on / (4 + 3 * M_on * Yb)
    zb = np.array([(lambda k: k / (1 - 3 * k * Yb[K950]))(transfer(dVi[bi], dIi[bi])[K950]) for bi in draws_i])
    for p, ph in enumerate("abc"):
        lo, hi = np.percentile(np.abs(zb[:, p]), [2.5, 97.5])
        alo, ahi = np.percentile(np.degrees(np.angle(zb[:, p])), [2.5, 97.5])
        rows.append(dict(row=f"Z950_{ph}", Z_paper_ohm=abs(M_all[K950, p]) / 4,
                         Z_paper_deg=np.degrees(np.angle(M_all[K950, p])),
                         Z_on0_ohm=abs(M_on[K950, p]) / 4, Z_iso_ohm=abs(Ziso[K950, p]),
                         Z_iso_deg=np.degrees(np.angle(Ziso[K950, p])), ci_lo=lo, ci_hi=hi, deg_lo=alo, deg_hi=ahi))
        print(f"950 Hz {ph}: paper Z {abs(M_all[K950, p]) / 4:.2f} Ohm, ON0-only {abs(M_on[K950, p]) / 4:.2f}, "
              f"isolated {abs(Ziso[K950, p]):.2f} Ohm [{lo:.2f}, {hi:.2f}] "
              f"angle {np.degrees(np.angle(Ziso[K950, p])):.0f} deg [{alo:.0f}, {ahi:.0f}]")

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "n_test.csv", index=False, float_format="%.4g")
    hr_rows = [dict(f_hz=50 * h, phase=ph, reliable=bool(rel[k, p]),
                    Z_on0_ohm=abs(M_on[k, p]) / 4, K_meas_ohm=abs(K[k, p]), K_pred4_ohm=abs(Kpred[k, p]),
                    K_meas_deg=np.degrees(np.angle(K[k, p])), K_pred4_deg=np.degrees(np.angle(Kpred[k, p])),
                    Z_iso_ohm=abs(Ziso[k, p]), Z_iso_deg=np.degrees(np.angle(Ziso[k, p])))
              for k, h in enumerate(an.HARM) for p, ph in enumerate("abc")]
    pd.DataFrame(hr_rows).to_csv(RESULTS / "n_test_harmonics.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    main()
