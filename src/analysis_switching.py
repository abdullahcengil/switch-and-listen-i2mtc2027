"""The switching experiment: what happens to the 950 Hz voltage when the PV plant connects.

Per ON event and phase (windows of 200 ms):
    pre   10 s before inverter 3's relay closes          (PV disconnected)
    zp    relay closed, power still ~0 (~1.8 s)          (plant connected, not feeding)
    full  10-20 s after the power ramp starts            (plant feeding)
Ratios: zp/pre ("P~0"), full/pre ("total"), full/zp ("feeding"), and the apparent 950 Hz
admittance change |I/V|full / |I/V|zp of inverter 3. OFF events (power and relay drop in the
same window) give the total ratio from two 2 s windows. A null distribution of the P~0 ratio
from random instants with the relay open tells how large a ratio the grid's own fluctuation makes.

Which inverters switched together? The four inverters do not always start together (Foerstner et
al. 2026, Sec. 3). Every ON event is classified by the inverters' 15 s power logs (first sample
>= 100 W within +-150 s of inverter 3's relay closing), before and independently of inverter 3's
own voltage step:
    whole     all four start in the same sample       -> relay-close statistics, ON steps for Z
    isolated  the other three start before inverter 3 -> per-inverter check
    partial   anything else (e.g. one inverter ~30 s after the others) -> excluded
Correction of 28 Sep 2026, pre-registered in preregistrations/INDEX.md It replaces a
per-hour schedule of inverter 3 that missed inverter 3 closing ~30 s after the others in most
events of 21 Sep 08-11 h and one inverter (WR04) often connecting ~30 s late.

Outputs: results/switching_on_events.csv, results/switching_off_events.csv,
         data/processed/switching_traces.npz (event-aligned traces of the whole-plant events)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit_data  # noqa: E402
import switching as sw  # noqa: E402

B = 190                                   # 950 Hz bin
PRE, FULL0, FULL1 = 50, 50, 100
TRACE = (-30, 100)                        # event-aligned window: -6 s .. +20 s
RESULTS = sw.ROOT / "results"
OTHERS = ("WR01", "WR02", "WR04")         # inverter 3 is WR03


def null_sd(V, off_mask, n_zp=9, n=4000, seed=0):
    """sd of log(mean V[zp-like] / mean V[pre]) at random instants with the relay open, per phase."""
    rng = np.random.default_rng(seed)
    ok = np.flatnonzero(off_mask)
    out = []
    for i in rng.choice(ok, n):
        if PRE + 2 <= i < len(V) - n_zp - 2 and off_mask[i - PRE - 1:i + n_zp + 1].all():
            out.append(np.log(V[i + 1:i + 1 + n_zp].mean(0) / V[i - PRE - 1:i - 1].mean(0)))
    return np.std(out, axis=0)


def first_samples(power: pd.DataFrame, t_close: pd.Timestamp) -> dict:
    """Each inverter's first 15 s power sample >= 100 W that follows a sample below 100 W,
    within +-150 s of inverter 3's relay closing; NaT if there is none."""
    win = power[(power.utc >= t_close - pd.Timedelta(seconds=150)) & (power.utc <= t_close + pd.Timedelta(seconds=150))]
    out = {}
    for w in kit_data.INVERTERS:
        v = (win[w] >= 100).to_numpy()
        k = np.flatnonzero(v[1:] & ~v[:-1])
        out[w] = win.utc.iloc[k[0] + 1] if len(k) else pd.NaT
    return out


def classify(first: dict) -> str:
    t3, others = first["WR03"], [first[w] for w in OTHERS]
    if pd.isna(t3) or any(pd.isna(t) for t in others):
        return "partial"
    if all(t == t3 for t in others):
        return "whole"
    if all(t < t3 for t in others):
        return "isolated"
    return "partial"


def main():
    power = kit_data.load_power()
    on_rows, off_rows, traces = [], [], []
    for path in sw.hour_files():
        P = np.load(path)
        hr = sw.Hour(sw.hour_label(path), P["t_ms"], P["X"])
        A = np.abs(hr.X[:, :, B]) / np.sqrt(2)
        V, I = A[:, 0:3], A[:, 3:6]
        sd = null_sd(V, hr.relay_open())
        n_cls = {"whole": 0, "isolated": 0, "partial": 0}
        for i, ip in hr.on:
            first = first_samples(power, pd.Timestamp(int(hr.t_ms[i]), unit="ms", tz="UTC"))
            cls = classify(first)
            n_cls[cls] += 1
            lags = {f"lag_{w}_s": (first[w] - first["WR03"]).total_seconds()
                    if not (pd.isna(first[w]) or pd.isna(first["WR03"])) else np.nan for w in OTHERS}
            pre, zp, full = slice(i - PRE - 1, i - 1), slice(i + 1, ip - 1), slice(ip + FULL0, ip + FULL1)
            v_pre, v_zp, v_full = V[pre].mean(0), V[zp].mean(0), V[full].mean(0)
            y_zp, y_full = (I[zp] / V[zp]).mean(0), (I[full] / V[full]).mean(0)
            for p, ph in enumerate("abc"):
                on_rows.append(dict(hour=hr.label, t_s=round(hr.s[i], 1), phase=ph, cls=cls, **lags,
                                    zp_s=0.2 * (ip - 1 - (i + 1)), I1_full_A=hr.I1[full].mean(),
                                    ratio_p0=v_zp[p] / v_pre[p], ratio_total=v_full[p] / v_pre[p],
                                    ratio_feeding=v_full[p] / v_zp[p], dY=y_full[p] / y_zp[p],
                                    z_p0=np.log(v_zp[p] / v_pre[p]) / sd[p]))
            if cls == "whole":
                lo, hi = i + TRACE[0], i + TRACE[1]
                traces.append(dict(V=V[lo:hi] / V[pre].mean(0), I1=hr.I1[lo:hi] / hr.I1[full].mean(),
                                   ramp=ip - i))
        for i in hr.off:
            before, after = V[i - sw.W - 1:i - 1].mean(0), V[i + 2:i + 2 + sw.W].mean(0)
            for p, ph in enumerate("abc"):
                off_rows.append(dict(hour=hr.label, t_s=round(hr.s[i], 1), phase=ph,
                                     I1_A=hr.I1[i - PRE - 1:i - 1].mean(), ratio_total=before[p] / after[p]))
        print(f"{hr.label}: ON whole {n_cls['whole']}, isolated {n_cls['isolated']}, partial {n_cls['partial']}; "
              f"{len(hr.off)} OFF; null sd {np.round(sd, 3)}", flush=True)
        del hr, P

    RESULTS.mkdir(exist_ok=True)
    on, off = pd.DataFrame(on_rows), pd.DataFrame(off_rows)
    on.to_csv(RESULTS / "switching_on_events.csv", index=False, float_format="%.4g")
    off.to_csv(RESULTS / "switching_off_events.csv", index=False, float_format="%.4g")
    np.savez(sw.PROCESSED / "switching_traces.npz", t=0.2 * np.arange(*TRACE),
             V=np.array([t["V"] for t in traces]), I1=np.array([t["I1"] for t in traces]),
             ramp=np.array([t["ramp"] for t in traces]))

    gm = lambda x: float(np.exp(np.log(x).mean()))
    whole = on[on.cls == "whole"]
    print(f"\nON events: whole {len(whole) // 3}, isolated {(on.cls == 'isolated').sum() // 3}, "
          f"partial {(on.cls == 'partial').sum() // 3}. Whole: P~0 ratio < 1 in {(whole.ratio_p0 < 1).mean():.0%} "
          f"of event-phases, |z| > 3 in {(whole.z_p0 < -3).mean():.0%}")
    print(" hour              I1 full | P~0     total ON  total OFF | feeding  dY    | P~0 share of log drop")
    for h, g in whole.groupby("hour"):
        o = off[off.hour == h]
        print(f" {h}  {g.I1_full_A.mean():5.1f} A | x{gm(g.ratio_p0):.2f}   x{gm(g.ratio_total):.2f}     "
              f"x{gm(o.ratio_total):.2f}     | x{gm(g.ratio_feeding):.2f}   x{gm(g.dY):.2f} | "
              f"{np.median(np.log(g.ratio_p0) / np.log(g.ratio_total)):.0%}  ({len(g) // 3} events)")
    print(" per phase (all hours): " + ", ".join(
        f"{ph}: P~0 x{gm(whole[whole.phase == ph].ratio_p0):.2f}, OFF x{gm(off[off.phase == ph].ratio_total):.2f}"
        for ph in "abc"))
    # adding inverter 3 at zero power to three feeding inverters (scalar model, each inverter adds
    # x0 when connected at P~0 and xf when feeding): (1 + 3 xf) / (1 + 3 xf + x0)
    r0, rf = gm(whole.ratio_p0), gm(whole.ratio_total)
    x0, xf = (1 / r0 - 1) / sw.N_INV, (1 / rf - 1) / sw.N_INV
    pred = (1 + 3 * xf) / (1 + 3 * xf + x0)
    print(f"\nWhole plant: P~0 {r0:.3f} -> x0 = {x0:.3f}; feeding {rf:.3f} -> xf = {xf:.3f}; "
          f"inverter 3 alone after three feeding ones: predicted {pred:.3f}")
    iso = on[on.cls == "isolated"]
    for (h, t), g in iso.groupby(["hour", "t_s"]):
        print(f"  isolated: {h} t={t:.0f} s (others {g.lag_WR01_s.iloc[0]:+.0f}/{g.lag_WR02_s.iloc[0]:+.0f}/"
              f"{g.lag_WR04_s.iloc[0]:+.0f} s): x{gm(g.ratio_p0):.3f}")
    if len(iso):
        print(f"  mean over {len(iso) // 3} isolated events: x{gm(iso.ratio_p0):.3f} (predicted {pred:.3f})")
    part = on[on.cls == "partial"].groupby(["hour", "t_s"]).first()
    print(f"  partial: {len(part)} events; lags (s) WR01/WR02/WR04 vs WR03:")
    for (h, t), r in part.iterrows():
        print(f"    {h} t={t:.0f}: {r.lag_WR01_s:+.0f}/{r.lag_WR02_s:+.0f}/{r.lag_WR04_s:+.0f}")


if __name__ == "__main__":
    main()
