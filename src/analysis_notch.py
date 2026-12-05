"""Zero-fit prediction of the 700-1250 Hz voltage notch, pooled and hour by hour.

Chain (nothing is ever fitted to a voltage ratio):
  1. Grid impedance Z at harmonics 250-1500 Hz from every whole-plant switching step (all OFF
     steps, ON steps of the events classified "whole" by analysis_switching.py) with the current
     change dI_3 = I_with - I_without; reliable harmonics = bootstrap sd/|Z| < 0.3 on the pooled
     steps, non-triplen.
  2. Inverter admittance Y from natural voltage fluctuations in steady operation (OLS + IV),
     smoothed by a series R-L-C + G branch fitted to robust harmonics only; the capacitance C that
     stays connected with the relay open, from steady relay-open windows (Y_c = j w C).
  3. Prediction |(1 + Z N Y_c) / (1 + Z N Y)| at every harmonic and interharmonic group.
Targets:
  * KIT grouped spectra (phase a, 80 events over two days) - pooled.
  * Per hour and phase: ON-period / OFF-period voltage ratio at the interharmonic groups (raw phasors), with
    Z taken from that hour's steps only and Y common to all hours. Tests whether the hour-to-hour
    change of the grid impedance predicts the hour-to-hour change of the notch.
Outputs: data/processed/notch_inputs.npz (cache), results/notch_pooled.csv, results/notch_per_hour.csv
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit_data  # noqa: E402
import switching as sw  # noqa: E402

F_ALL = np.arange(100, 2001, 25)
HARM = np.arange(5, 31)
CACHE = sw.PROCESSED / "notch_inputs.npz"
RESULTS = sw.ROOT / "results"
BAND = (700, 1250)
CORE = (875, 1125)


def gather():
    events = RESULTS / "switching_on_events.csv"                  # from analysis_switching.py
    z1 = np.zeros(0, complex) if sw.STEP_Z1 is None else sw.STEP_Z1    # frame of the steps
    if CACHE.exists() and CACHE.stat().st_mtime > events.stat().st_mtime:
        d = dict(np.load(CACHE, allow_pickle=True))
        if "step_z1" in d and np.array_equal(d["step_z1"], z1):
            return d
    ev = pd.read_csv(events)
    whole = ev[ev.cls == "whole"].groupby("hour").t_s.apply(set).to_dict()
    labels, dV, NI, kinds, step_hour, sums, caps, cycle_ratio = [], [], [], [], [], [], [], []
    for path in sw.hour_files():
        P = np.load(path)
        hr = sw.Hour(sw.hour_label(path), P["t_ms"], P["X"])
        on_ok = {hr.close_index(t) for t in whole.get(hr.label, set())}
        d, c, k = sw.step_dv_i(hr, HARM, on_ok)
        dV.append(d); NI.append(c); kinds += k; step_hour += [hr.label] * len(k)
        s = sw.admittance_sums(hr, F_ALL)
        sums.append(np.stack([s["ols_num"], s["ols_den"], s["iv1_num"], s["iv1_den"], s["iv2_num"], s["iv2_den"]]))
        caps.append(np.stack(sw.cap_sums(hr, HARM)))                          # (2, nh, 3)
        cycle_ratio.append(on_off_ratio(hr))                                   # (nf, 3)
        labels.append(hr.label)
        print(f"{hr.label}: {len(k)} steps", flush=True)
        del hr, P
    out = dict(labels=np.array(labels), dV=np.concatenate(dV), NI=np.concatenate(NI), kinds=np.array(kinds),
               step_hour=np.array(step_hour), sums=np.array(sums), caps=np.array(caps),
               cycle_ratio=np.array(cycle_ratio), step_z1=z1)
    np.savez(CACHE, **out)
    return out


def capacitance(caps: np.ndarray) -> np.ndarray:
    """Capacitance per phase that stays connected with the relay open, from summed cap sums
    (2, nh, 3): Y_c = -num / den at the non-triplen harmonics, fitted by j w C."""
    Yc = -caps[0] / caps[1].real
    k = HARM % 3 != 0
    return sw.fit_cap(50 * HARM[k], Yc[k])


def on_off_ratio(hr: sw.Hour) -> np.ndarray:
    """Like KIT: RMS over the whole steady ON period / RMS over the following OFF period, per
    switching cycle, geometric mean over cycles -> (nf, 3). Much quieter than 2 s step windows."""
    G = np.stack([hr.group_rms(f) for f in F_ALL], 1) ** 2
    steady, off = hr.steady_on(), hr.I1 < 0.3
    ons = sorted(i for i, _ in hr.on)
    R = []
    for i in sorted(hr.off):
        on_w = np.flatnonzero(steady[:i]); on_w = on_w[on_w > i - 2000]
        nxt = [j for j in ons if j > i]
        off_w = np.arange(i + 10, nxt[0] - 50 if nxt else len(off)); off_w = off_w[off[off_w]]
        if len(on_w) >= 100 and len(off_w) >= 100:
            R.append(np.sqrt(G[on_w].mean(0) / G[off_w].mean(0)))
    return np.exp(np.log(R).mean(0))


def kit_event_logratios():
    """Per KIT event: log(mean on / mean off) of the phase-a subgroups at F_ALL (NaN where KIT has
    no subgroup) -> (n_events, nf), and the hour of each event."""
    G = kit_data.load_grouped_spectra()
    t = G["t_ms"]
    f = np.r_[50 * np.arange(1, 41), 50 * np.arange(1, 40) + 25]
    X = np.column_stack([G["h"], G["ih"]])
    col = [np.flatnonzero(f == fi)[0] if (f == fi).any() else -1 for fi in F_ALL]
    rows, hours = [], []
    for e in kit_data.build_events():
        on = (t >= e["on"]["start_ms"]) & (t <= e["on"]["end_ms"])
        off = (t >= e["off"]["start_ms"]) & (t <= e["off"]["end_ms"])
        lr = np.log(np.nanmean(X[on], 0) / np.nanmean(X[off], 0))
        rows.append([lr[j] if j >= 0 else np.nan for j in col])
        hours.append(pd.Timestamp(e["on"]["start_ms"], unit="ms", tz="UTC").strftime("%Y-%m-%d %H:00"))
    return np.array(rows), np.array(hours)


def kit_ratio():
    """Median over events of log(mean on / mean off), KIT phase-a subgroups; also per raw hour."""
    LR, hours = kit_event_logratios()
    pick = lambda lr: np.exp(np.nanmedian(lr, 0))
    return pick(LR), {h: pick(LR[hours == h]) for h in set(hours)}, len(LR)


def score(pred, meas, sel):
    lp, lm = np.log(pred[sel]), np.log(meas[sel])
    ok = np.isfinite(lm) & np.isfinite(lp)
    lp, lm = lp[ok], lm[ok]
    return dict(n=int(ok.sum()), r2=1 - np.sum((lm - lp) ** 2) / np.sum((lm - lm.mean()) ** 2),
                corr=np.corrcoef(lp, lm)[0, 1], med_abs_err=np.median(np.abs(np.exp(lp) - np.exp(lm))),
                log_bias=np.mean(lp - lm))


def compute(verbose=True):
    """All model quantities; returned as a namespace (also used by figures.py)."""
    D = gather()
    w = 2 * np.pi * F_ALL
    ih = (F_ALL >= BAND[0]) & (F_ALL <= BAND[1]) & (F_ALL % 50 != 0)
    hb = (F_ALL >= BAND[0]) & (F_ALL <= BAND[1]) & (F_ALL % 50 == 0)

    # --- pooled grid impedance and reliability
    Zc, Zsd = sw.z_ls(D["dV"], D["NI"]), sw.z_ls_sd(D["dV"], D["NI"])
    # reliable (bootstrap sd/|Z| < 0.3) and non-triplen: triplen harmonics are mostly zero sequence,
    # which the 3-wire inverter cannot carry and which sees a different grid impedance
    rel = (Zsd / np.abs(Zc) < 0.3) & (HARM % 3 != 0)[:, None]                  # (nh, 3)
    for p, ph in enumerate("abc" if verbose else ""):
        print(f"Z phase {ph}: harmonics used {(50 * HARM[rel[:, p]]).tolist()}")
    fz = 50 * HARM

    # --- admittance (pooled over hours) and branch model per phase
    S = D["sums"].sum(0)
    Yols = -S[0] / S[1].real
    Yiv = {1: -S[2] / S[3], 2: -S[4] / S[5]}
    Ym = np.zeros((len(F_ALL), 3), complex)
    y_used = np.zeros((len(F_ALL), 3), bool)
    for p, ph in enumerate("abc"):
        q, used, rr = sw.fit_y_branch(F_ALL, Yols[:, p], {L: Y[:, p] for L, Y in Yiv.items()})
        R, L, C, G = np.exp(q)
        Ym[:, p] = sw.y_branch(q, w)
        y_used[:, p] = used
        if verbose:
            print(f"Y phase {ph}: fitted on {F_ALL[used].tolist()} Hz: R {R:.1f} Ohm, L {1e3*L:.2f} mH, "
              f"C {1e6*C:.0f} uF, G {1e3*G:.1f} mS, rms rel. residual {rr:.2f}; "
              f"|Y| over 700-1250 Hz {1000*np.abs(Ym[ih|hb, p]).min():.0f}-{1000*np.abs(Ym[ih|hb, p]).max():.0f} mS")

    # --- capacitance that stays connected with the relay open (enters the OFF state)
    C = capacitance(D["caps"].sum(0))
    Yc = 1j * w[:, None] * C[None, :]
    if verbose:
        print(f"relay-open capacitance per phase: {np.round(1e6 * C, 2).tolist()} uF")

    # --- pooled prediction vs KIT
    Zi = np.stack([sw.interp_complex(F_ALL, fz[rel[:, p]], Zc[rel[:, p], p]) for p in range(3)], 1)
    pred = sw.ratio_prediction(Zi, Ym, Yc)
    kit, kit_hour, n_ev = kit_ratio()
    return SimpleNamespace(**locals())


def main():
    c = compute()
    D, ih, hb, fz, rel, Ym, Yc, Zi, pred, kit, kit_hour, n_ev = (
        c.D, c.ih, c.hb, c.fz, c.rel, c.Ym, c.Yc, c.Zi, c.pred, c.kit, c.kit_hour, c.n_ev)
    s_ih, s_h = score(pred[:, 0], kit, ih), score(pred[:, 0], kit, hb)
    print(f"\nPooled, phase a vs KIT ({n_ev} events), 700-1250 Hz:")
    for name, s in [("interharmonics", s_ih), ("harmonics", s_h)]:
        print(f"  {name:15s} n={s['n']:2d}  R2(log) {s['r2']:5.2f}  corr {s['corr']:.2f}  "
              f"median|err| {s['med_abs_err']:.3f}  log bias {s['log_bias']:+.3f}")
    print(f"  notch minimum (IH): predicted {F_ALL[ih][np.argmin(pred[ih, 0])]} Hz, KIT {F_ALL[ih][np.nanargmin(kit[ih])]} Hz;"
          f" band median predicted {np.median(pred[ih, 0]):.2f}, KIT {np.nanmedian(kit[ih]):.2f}")
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame({"f_hz": F_ALL, "kind": np.where(F_ALL % 50, "IH", "H"),
                  **{f"Z_{ph}_ohm": np.abs(Zi[:, p]) for p, ph in enumerate("abc")},
                  **{f"Zang_{ph}_deg": np.degrees(np.angle(Zi[:, p])) for p, ph in enumerate("abc")},
                  **{f"Y_{ph}_mS": 1000 * np.abs(Ym[:, p]) for p, ph in enumerate("abc")},
                  **{f"pred_{ph}": pred[:, p] for p, ph in enumerate("abc")},
                  "kit_a": kit}).to_csv(RESULTS / "notch_pooled.csv", index=False, float_format="%.4g")

    # --- pooled, every phase, vs raw ON/OFF-period ratio of the four hours
    core = (F_ALL >= CORE[0]) & (F_ALL <= CORE[1]) & (F_ALL % 50 != 0)
    meas_all = np.exp(np.log(D["cycle_ratio"]).mean(0))                        # (nf, 3)
    print("\nPooled, per phase vs raw ON/OFF-period ratio (all raw hours), interharmonics:")
    for p, ph in enumerate("abc"):
        s = score(pred[:, p], meas_all[:, p], ih)
        print(f"  phase {ph}: band median pred {np.median(pred[ih, p]):.2f} meas {np.median(meas_all[ih, p]):.2f} | "
              f"core {CORE[0]}-{CORE[1]} Hz pred {np.median(pred[core, p]):.2f} meas {np.median(meas_all[core, p]):.2f} | "
              f"shape corr {s['corr']:.2f}, R2(log) {s['r2']:.2f}")

    # --- per hour: Z from that hour's steps only, Y common to all hours
    rows = []
    print(f"\nPer hour and phase (Z from the hour's own steps, Y common); notch core = IH {CORE[0]}-{CORE[1]} Hz:")
    print("  hour              ph | |Z|950 | core pred  core meas | band pred  band meas (KIT a) | shape corr")
    for k, lab in enumerate(D["labels"]):
        m = D["step_hour"] == lab
        Zh = sw.z_ls(D["dV"][m], D["NI"][m])
        kh = kit_hour.get(lab)
        for p, ph in enumerate("abc"):
            hp = sw.ratio_prediction(sw.interp_complex(F_ALL, fz[rel[:, p]], Zh[rel[:, p], p]), Ym[:, p], Yc[:, p])
            meas = D["cycle_ratio"][k][:, p]
            rows.append(dict(hour=lab, phase=ph, Z950_ohm=abs(Zh[HARM == 19, p][0]),
                             core_pred=np.median(hp[core]), core_meas=np.median(meas[core]),
                             band_pred=np.median(hp[ih]), band_meas=np.median(meas[ih]),
                             band_kit=np.nanmedian(kh[ih]) if (kh is not None and p == 0) else np.nan,
                             shape_corr=score(hp, meas, ih)["corr"]))
            r = rows[-1]
            kit_txt = "" if np.isnan(r["band_kit"]) else f"{r['band_kit']:.2f}"
            print(f"  {lab}  {ph} | {r['Z950_ohm']:5.2f}  |   {r['core_pred']:.2f}      {r['core_meas']:.2f}    |"
                  f"   {r['band_pred']:.2f}      {r['band_meas']:.2f}   ({kit_txt:4s})  |   {r['shape_corr']:5.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "notch_per_hour.csv", index=False, float_format="%.4g")
    for name, a, b in [("core", df.core_pred, df.core_meas), ("band", df.band_pred, df.band_meas)]:
        print(f"{len(df)} hour-phase cases, {name}: corr {np.corrcoef(np.log(a), np.log(b))[0, 1]:.2f}, "
              f"mean |pred-meas| {np.mean(np.abs(a - b)):.3f}, measured spread (sd) {np.std(b):.3f}")


if __name__ == "__main__":
    main()
