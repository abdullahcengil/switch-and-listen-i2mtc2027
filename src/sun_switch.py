"""Grid impedance from passing clouds ("sun switch"), no switching needed.

Pre-registered in preregistrations/INDEX.md (rules R1-R10) before any result
on the real data was computed.

Physics: V = V_s + Z * (sum of the inverter currents). Any change on the plant side that does not
change the grid source V_s moves the voltage by dV = Z * dI_total; switching is one such change,
a cloud is another. The inverters' 50 Hz power follows the sun and not the grid's harmonic
distortion, so it is an instrument that isolates the plant-driven part of the fluctuations:
  r = sum(p V) / sum(p I_3) = Z m / (1 + Z Y (N - m)),   m = slope of P_total on P_3,
  Z = r / (m - r Y (N - m))       (m = N: every inverter follows the same power, Z = r / N).
Outputs: results/sun_switch.csv (Z per harmonic and phase, bootstrap sd, switching Z),
         results/sun_switch_summary.csv (R8 comparisons and the R9 verdict).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit_data  # noqa: E402
import switching as sw  # noqa: E402

HARM = np.arange(5, 31)
HARM = HARM[HARM % 3 != 0]                     # R4: non-triplen 250-1500 Hz
SETTLE = 750                                   # R1: 150 s after the last I1 <= 0.5 A window
BEFORE_OFF = 25                                # R1: 5 s before the next OFF step
MIN_SEG = 100                                  # R1: segments of at least 20 s
B, SEED = 500, 7                               # R7
N = sw.N_INV
RESULTS = sw.ROOT / "results"


# ---------------------------------------------------------------- estimator core
def detrend(x: np.ndarray) -> np.ndarray:
    """Remove mean and linear trend along axis 0 (R3)."""
    t = np.arange(len(x)) - (len(x) - 1) / 2
    t = t.reshape((-1,) + (1,) * (x.ndim - 1))
    xc = x - x.mean(0)
    return xc - t * (t * xc).sum(0) / (t ** 2).sum()


def segment_sums(V, I, p, segs):
    """Per segment: sum(p~ V~) and sum(p~ I~), each (n_seg, ...) (R5 numerator/denominator)."""
    num, den = [], []
    for s in segs:
        pt = detrend(p[s]).reshape((-1,) + (1,) * (V.ndim - 1))
        num.append((pt * detrend(V[s])).sum(0))
        den.append((pt * detrend(I[s])).sum(0))
    return np.array(num), np.array(den)


def m_sums(t_log, P3_log, Ptot_log, bounds):
    """Per segment (t0, t1): sum(p3~ ptot~) and sum(p3~^2) over the 15 s log samples inside (R6)."""
    a, b = [], []
    for t0, t1 in bounds:
        k = (t_log >= t0) & (t_log <= t1)
        if k.sum() < 3:
            a.append(0.0); b.append(0.0); continue
        p3, pt = detrend(P3_log[k]), detrend(Ptot_log[k])
        a.append((p3 * pt).sum()); b.append((p3 ** 2).sum())
    return np.array(a), np.array(b)


def z_from(num, den, ma, mb, Y):
    """Pooled Z = r / (m - r Y (N - m)) from summed segment statistics."""
    r = num.sum(0) / den.sum(0)
    m = ma.sum() / mb.sum()
    return r / (m - r * Y * (N - m)), m


def bootstrap(num, den, ma, mb, Y, n=B, seed=SEED):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        j = rng.integers(0, len(num), len(num))
        out.append(z_from(num[j], den[j], ma[j], mb[j], Y)[0])
    out = np.array(out)
    return np.sqrt(out.real.var(0) + out.imag.var(0))


# ---------------------------------------------------------------- R10: synthetic test
def synthetic(m_others=1.0, seed=3, n_seg=80, seg_len=1300):
    """Known Z, Y; cloud-like power; grid-side fluctuations much larger than plant-side ones.
    m_others scales the other inverters' power swings (m = 1 + 3 m_others)."""
    rng = np.random.default_rng(seed)
    Z, Y = 1.3 * np.exp(1j * np.radians(35)), 0.13 * np.exp(1j * np.radians(10))
    beta = 2e-5 * np.exp(1j * np.radians(-60))      # A of harmonic current per W of power swing
    V_all, I_all, P3_all, segs, t_log, P3_log, Pt_log, bounds = [], [], [], [], [], [], [], []
    start, t = 0, 0.0
    for _ in range(n_seg):
        n = seg_len
        cloud = np.convolve(rng.standard_normal(n + 200), np.ones(200) / 200 ** 0.5, "same")[100:100 + n]
        P3 = 8000 + 1500 * cloud + 200 * np.arange(n) / n                   # with a slow trend
        Pk = [P3] + [8000 + m_others * 1500 * cloud + 50 * rng.standard_normal(n) for _ in range(3)]
        Vs = 0.9 + 0.3 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) + 0.1 * np.arange(n) / n
        E = [0.05 + beta * P + 0.01 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) for P in Pk]
        V = (Vs + Z * sum(E)) / (1 + Z * N * Y)
        I3 = E[0] - Y * V
        V_all.append(V); I_all.append(I3); P3_all.append(P3)
        segs.append(slice(start, start + n)); start += n
        tt = t + 0.2 * np.arange(n)
        k = np.arange(0, n, 75)                                               # 15 s log samples
        t_log.append(tt[k]); P3_log.append(Pk[0][k]); Pt_log.append(sum(Pk)[k]); bounds.append((tt[0], tt[-1]))
        t = tt[-1] + 100
    V, I, P3 = map(np.concatenate, (V_all, I_all, P3_all))
    num, den = segment_sums(V, I, P3, segs)
    ma, mb = m_sums(np.concatenate(t_log), np.concatenate(P3_log), np.concatenate(Pt_log), bounds)
    Zest, m = z_from(num, den, ma, mb, Y)
    sd = bootstrap(num, den, ma, mb, Y, n=200)
    return Z, Zest, m, sd


# ---------------------------------------------------------------- real data
def used_segments(hr: sw.Hour) -> list[slice]:
    """R1: steady_on, >= 150 s after the last I1 <= 0.5 A window, >= 5 s before the next OFF step."""
    low = hr.I1 <= 0.5
    ok = hr.steady_on() & (np.convolve(low, np.ones(SETTLE), "full")[:len(low)] == 0)
    for i in hr.off:
        ok[max(0, i - BEFORE_OFF):i + 1] = False
    idx = np.flatnonzero(ok)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1) if len(idx) else []
    return [slice(r[0], r[-1] + 1) for r in runs if len(r) >= MIN_SEG]


def gather():
    power = kit_data.load_power()
    t_log = power["Time"].to_numpy()
    P3_log = power["WR03"].to_numpy(float)
    Pt_log = power[kit_data.INVERTERS].sum(axis=1).to_numpy(float)
    NUM, DEN, MA, MB, info = [], [], [], [], []
    for path in sw.hour_files():
        P = np.load(path)
        hr = sw.Hour(sw.hour_label(path), P["t_ms"], P["X"])
        segs = used_segments(hr)
        X1V, X1I = hr.X[:, 0:3, sw.B1], hr.X[:, 3:6, sw.B1]
        p3 = (X1V * X1I.conj()).real.sum(1) / 2                               # R2, W
        num = np.zeros((len(segs), len(HARM), 3), complex)
        den = np.zeros_like(num)
        for k, h in enumerate(HARM):
            V, I = hr.rotated(10 * h)
            num[:, k], den[:, k] = segment_sums(V, I, p3, segs)
        bounds = [(hr.t_ms[s.start], hr.t_ms[s.stop - 1]) for s in segs]
        ma, mb = m_sums(t_log, P3_log, Pt_log, bounds)
        NUM.append(num); DEN.append(den); MA.append(ma); MB.append(mb)
        sd_p = [np.std(detrend(p3[s])) for s in segs]
        info.append(dict(hour=hr.label, segments=len(segs), minutes=sum(s.stop - s.start for s in segs) * 0.2 / 60,
                         p3_swing_sd_W=float(np.median(sd_p)) if sd_p else np.nan))
        print(f"{hr.label}: {len(segs)} segments, {info[-1]['minutes']:.1f} min, "
              f"median detrended P3 sd {info[-1]['p3_swing_sd_W']:.0f} W", flush=True)
        del hr, P
    return (np.concatenate(NUM), np.concatenate(DEN), np.concatenate(MA), np.concatenate(MB), pd.DataFrame(info))


def main():
    # R10 first
    for mo in (1.0, 0.6):
        Z, Zest, m, sd = synthetic(m_others=mo)
        err = abs(Zest / Z - 1)
        print(f"synthetic m_others={mo}: m={m:.2f}, Z true {abs(Z):.3f}/{np.degrees(np.angle(Z)):.1f} deg, "
              f"est {abs(Zest):.3f}/{np.degrees(np.angle(Zest)):.1f} deg, rel err {err:.3f}, sd/|Z| {sd / abs(Z):.3f}")
        assert err < 0.05, "R10 failed: fix the code before touching the real data"
    if "--synthetic-only" in sys.argv:
        return

    import analysis_notch as an
    c = an.compute(verbose=False)
    fz = 50 * HARM
    Yh = np.stack([np.interp(fz, an.F_ALL, c.Ym[:, p].real) + 1j * np.interp(fz, an.F_ALL, c.Ym[:, p].imag)
                   for p in range(3)], 1)
    Zsw = c.Zc[np.isin(an.HARM, HARM)]
    rel_sw = c.rel[np.isin(an.HARM, HARM)]

    num, den, ma, mb, info = gather()
    Zs, m = z_from(num, den, ma, mb, Yh)
    sd = bootstrap(num, den, ma, mb, Yh)
    use = sd / np.abs(Zs) < 0.3                                                # R7
    rows = []
    for k, h in enumerate(HARM):
        for p, ph in enumerate("abc"):
            rows.append(dict(f_hz=50 * h, phase=ph, Z_sun_ohm=abs(Zs[k, p]), Zang_sun_deg=np.degrees(np.angle(Zs[k, p])),
                             sd_rel=sd[k, p] / abs(Zs[k, p]), usable=bool(use[k, p]),
                             Z_switch_ohm=abs(Zsw[k, p]), Zang_switch_deg=np.degrees(np.angle(Zsw[k, p])),
                             switch_reliable=bool(rel_sw[k, p]),
                             rel_diff=abs(Zs[k, p] - Zsw[k, p]) / abs(Zsw[k, p])))
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "sun_switch.csv", index=False, float_format="%.4g")
    info.to_csv(RESULTS / "sun_switch_hours.csv", index=False, float_format="%.4g")

    # R8 comparisons
    a = df[df.usable]
    med = float(a.rel_diff.median()) if len(a) else np.nan
    k950 = int(np.flatnonzero(HARM == 19)[0])
    r950 = abs(Zs[k950, 0]) / abs(Zsw[k950, 0])
    d950 = float(np.degrees(np.angle(Zs[k950, 0] / Zsw[k950, 0])))
    ok950 = bool(use[k950, 0])
    k1150 = int(np.flatnonzero(HARM == 23)[0])
    res_sign = bool(np.angle(Zs[k950, 0]) > 0 and np.angle(Zs[k1150, 0]) < 0)
    band = np.isin(HARM, [14, 16, 17, 19, 20, 22, 23, 25])
    n_band_a = int(use[band, 0].sum())
    pred_score = {}
    if n_band_a >= 4:
        ua = use[:, 0]
        Zi = sw.interp_complex(an.F_ALL, fz[ua], Zs[ua, 0])
        pred = sw.ratio_prediction(Zi, c.Ym[:, 0], c.Yc[:, 0])
        s = an.score(pred, c.kit, c.ih)
        pred_score = dict(pred_corr=s["corr"], pred_med_err=s["med_abs_err"], pred_r2=s["r2"],
                          pred_notch_hz=int(an.F_ALL[c.ih][np.argmin(pred[c.ih])]),
                          kit_notch_hz=int(an.F_ALL[c.ih][np.nanargmin(c.kit[c.ih])]))
        pd.DataFrame({"f_hz": an.F_ALL, "pred_sun_a": pred, "pred_switch_a": c.pred[:, 0], "kit_a": c.kit}).to_csv(
            RESULTS / "sun_switch_prediction.csv", index=False, float_format="%.4g")
    cond_a = bool(len(a) and med <= 0.30)
    cond_b = bool(ok950 and abs(r950 - 1) <= 0.30 and abs(d950) <= 20)
    verdict = ("fails" if n_band_a < 4 else
               "works" if cond_a and cond_b else "partial" if cond_a or cond_b else "fails")
    summ = dict(m=m, n_usable=int(use.sum()), n_total=int(use.size), n_band_usable_a=n_band_a,
                median_rel_diff=med, z950a_ratio=r950, z950a_angle_diff_deg=d950, z950a_usable=ok950,
                z950a_sun_ohm=abs(Zs[k950, 0]), z950a_sun_deg=float(np.degrees(np.angle(Zs[k950, 0]))),
                resonance_sign_a=res_sign, cond_a=cond_a, cond_b=cond_b, verdict=verdict, **pred_score)
    pd.DataFrame([summ]).to_csv(RESULTS / "sun_switch_summary.csv", index=False, float_format="%.4g")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    for k, v in summ.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
