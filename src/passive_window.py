"""Filter or control? Inverter 3's admittance before and after its current controller starts.

Pre-registered in preregistrations/INDEX.md (the rules are fixed there; this file implements them).
After every relay closure inverter 3 first carries its uncompensated filter current (~0.72 A at 50 Hz) for about
0.05-0.15 s; then its current control starts (50 Hz current ~0.12 A); power follows ~2 s later. The first state
shows the inverter before the controller acts, the second the controlled inverter at zero power.

Stage A (current only, all 80 ON events; the estimate is per inverter, so the event classes do not matter):
  relay-close instant, end of the ~30 ms closure episode, onset of control, power ramp, grid frequency.
Stage B: voltage and current harmonic phasors by a joint least-squares harmonic regression in whole-cycle windows
  open    (relay open, ending 300 ms before closure),
  passive (all whole cycles, max 6, in [episode end + 2 ms, onset - 2 ms], anchored at onset - 2 ms),
  active0 (same number of cycles from closure + 500 ms: controller acting, zero power);
  admittance per state, harmonic and phase: Y = -sum I V* / sum |V|^2 over events (current counted positive into
  the busbar, I = E - Y V; E = 0 assumed, checked by gate G2); cluster bootstrap over events.
  With the paper's frozen grid impedance Z, capacitance Y_c and feeding admittance Y_feed (OLS),
  r_x = |(1 + Z N Y_c) / (1 + Z N Y_x)| and F_x = ln r_x / ln r_feed (share of the feeding reduction).
Outputs: results/passive_window_events.csv (stage A), results/passive_window.csv (stage B)
Run: .venv/Scripts/python src/passive_window.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_notch as an  # noqa: E402
import raw_access as ra  # noqa: E402
import switching as sw  # noqa: E402

FS = 25_000
RESULTS = sw.ROOT / "results"
HARM = [250, 350, 550, 650, 850, 950, 1150, 1250, 1450]      # non-triplen 250-1450 Hz (no harmonic dropped later)
BAND = [850, 950, 1150, 1250]                                 # band set, three phases
PRIMARY = (950, 0)                                            # 950 Hz, phase a
K_FIT = 100                                                   # harmonics in the regression (to 5 kHz)
MAX_CYCLES = 6
B_BOOT, SEED = 1000, 1
SOS_RES = butter(4, [150, 5000], "band", fs=FS, output="sos")


# ------------------------------------------------------------------ stage A: segmentation from the current only
def env50(x, t):
    """rms 50 Hz envelope per row (centred one-cycle boxcar)."""
    ph = np.exp(-2j * np.pi * 50 * t / 1000.0)
    return np.array([np.sqrt(2) * np.abs(np.convolve(r * ph, np.ones(500) / 500, "same")) for r in x])


def segment(t, x):
    """Timings in ms relative to the nominal event instant, from the inverter-3 currents (x[3:6]) only;
    the grid frequency from the phase-a voltage before closure."""
    I = x[3:6]
    M = env50(I, t).mean(0)
    k = np.flatnonzero((t > -1500) & (t < 1500) & (M > 0.35))
    if not len(k):
        return {"status": "no_closure"}
    tco = t[k[0]]
    d = np.zeros_like(I)
    d[:, 500:] = I[:, 500:] - I[:, :-500]                     # one-cycle difference
    first = []
    for p in range(3):
        sig = d[p, (t > tco - 1500) & (t < tco - 200)].std()
        kk = np.flatnonzero((t > tco - 30) & (t < tco + 30) & (np.abs(d[p]) > 5 * sig))
        first.append(t[kk[0]] if len(kk) else np.nan)
    first = np.array(first)
    if not np.isfinite(first).any():
        return {"status": "no_refined_closure"}
    tcl = float(np.nanmin(first))
    rel = t - tcl
    res = sosfiltfilt(SOS_RES, d, axis=1)
    envr = np.sqrt(np.convolve((res ** 2).sum(0), np.ones(125) / 125, "same"))    # 5 ms rms
    bg = np.median(envr[(rel > -1000) & (rel < -100)])
    k = np.flatnonzero((rel > 40) & (envr < 2 * bg))
    t_end = float(rel[k[0]] - 20) if len(k) else np.nan
    run = np.convolve((envr > 3 * bg).astype(int), np.ones(125, int), "valid")    # >= 5 ms above 3 x background
    k = np.flatnonzero((rel[:len(run)] > t_end + 25) & (run == 125)) if np.isfinite(t_end) else []
    t_on = float(rel[k[0]]) if len(k) else np.nan
    act = float(np.median(M[(rel > 300) & (rel < 800)]))
    k = np.flatnonzero((rel > 300) & (M > max(2 * act, act + 0.3)))
    ramp = float(rel[k[0]]) if len(k) else np.nan
    m = (rel > -1600) & (rel < -100)
    z = np.convolve(x[0, m] * np.exp(-2j * np.pi * 50 * t[m] / 1000.0), np.ones(500) / 500, "valid")
    ang = np.unwrap(np.angle(z))
    f1 = 50 + np.polyfit(np.arange(len(ang)) / FS, ang, 1)[0] / (2 * np.pi)
    out = {"status": "ok", "closure_ms": tcl, "closure_phases": int(np.isfinite(first).sum()),
           "closure_spread_ms": float(np.nanmax(first) - np.nanmin(first)), "episode_end_ms": t_end,
           "onset_ms": t_on, "ramp_ms": ramp, "f1_hz": float(f1),
           "I50_passive_A": float(np.median(M[(rel > 35) & (rel < 80)])), "I50_active0_A": act}
    if not (np.isfinite(t_end) and np.isfinite(t_on)):
        out["status"] = "no_plateau"
        return out
    a1 = t_on - 2
    nc = int(min(MAX_CYCLES, np.floor((a1 - (t_end + 2)) / 20)))
    out["n_cycles"] = nc
    if nc < 2:
        out["status"] = "plateau_too_short"
    elif not (np.isfinite(ramp) and ramp > 500 + 20 * nc + 50):
        out["status"] = "ramp_too_early"
    return out


# ------------------------------------------------------------------ stage B: harmonic phasors in a window
def harmonic_phasors(seg, f1):
    """Joint LS fit x = a0 + a1 tau + a2 tau^2 + sum_k (c_k cos + s_k sin)(2 pi k f1 tau); returns complex peak
    phasors P_k = c_k - j s_k, shape (rows, K_FIT), k = 1..K_FIT, with tau centred in the window."""
    n = seg.shape[1]
    tau = (np.arange(n) - (n - 1) / 2) / FS
    u = tau / np.abs(tau).max()
    cols = [np.ones(n), u, u ** 2]
    for k in range(1, K_FIT + 1):
        w = 2 * np.pi * k * f1 * tau
        cols += [np.cos(w), np.sin(w)]
    beta = np.linalg.lstsq(np.array(cols).T, seg.T, rcond=None)[0]
    return (beta[3::2] - 1j * beta[4::2]).T


def window_phasors(t, x, a_ms, nc, f1):
    """V and I phasors (3 phases x K_FIT) in [a_ms, a_ms + nc cycles), rotated into each phase's fundamental
    voltage frame (harmonic k multiplied by exp(-j k phi_1))."""
    i0 = int(np.searchsorted(t, a_ms))
    P = harmonic_phasors(x[:6, i0:i0 + int(round(nc * FS / f1))], f1)
    V, I = P[:3], P[3:6]
    rot = np.exp(-1j * np.outer(np.angle(V[:, 0]), np.arange(1, K_FIT + 1)))
    return V * rot, I * rot


# ------------------------------------------------------------------ estimators
def y_origin(V, I):
    """Y = -sum I V* / sum |V|^2 over events (axis 0)."""
    return -(I * V.conj()).sum(0) / (np.abs(V) ** 2).sum(0)


def y_intercept(V, I):
    """I = E - Y V with an intercept (complex OLS over events): returns (Y, E)."""
    Vc, Ic = V - V.mean(0), I - I.mean(0)
    Y = -(Ic * Vc.conj()).sum(0) / (np.abs(Vc) ** 2).sum(0)
    return Y, I.mean(0) + Y * V.mean(0)


def main():
    ev = pd.read_csv(RESULTS / "switching_on_events.csv")
    ev = ev[ev.phase == "a"][["hour", "t_s", "cls"]].reset_index(drop=True)
    kh = np.array([h // 50 for h in HARM]) - 1                 # column index in the phasor arrays
    rows, S = [], {w: {"V": [], "I": []} for w in ("open", "passive", "active0", "pas_first2", "pas_last2")}
    for i, e in ev.iterrows():
        t, x = ra.read_around(e.hour, float(e.t_s), 2500, 1500)
        r = {"hour": e.hour, "t_s": e.t_s, "cls": e.cls, **segment(t, x)}
        rows.append(r)
        # episode_end_ms and onset_ms are relative to the closure; closure_ms to the nominal event instant
        print(f"{i:2d} {e.hour} {e.t_s:7.1f} {e.cls:8s} {r['status']:18s} close {r.get('closure_ms', np.nan):7.1f} "
              f"end {r.get('episode_end_ms', np.nan):5.1f} onset {r.get('onset_ms', np.nan):6.1f} "
              f"cycles {r.get('n_cycles', -1)}", flush=True)
        if r["status"] != "ok":
            continue
        rel, nc, f1 = t - r["closure_ms"], r["n_cycles"], r["f1_hz"]
        a1 = r["onset_ms"] - 2
        cyc = 1000 / f1
        wins = {"open": -300 - nc * cyc, "passive": a1 - nc * cyc, "active0": 500.0}
        for w, a in wins.items():
            V, I = window_phasors(rel, x, a, nc, f1)
            S[w]["V"].append(V[:, kh]); S[w]["I"].append(I[:, kh])
        if nc >= 4:                                            # stability check: first vs last two cycles
            for w, a in (("pas_first2", a1 - nc * cyc), ("pas_last2", a1 - 2 * cyc)):
                V, I = window_phasors(rel, x, a, 2, f1)
                S[w]["V"].append(V[:, kh]); S[w]["I"].append(I[:, kh])
    seg = pd.DataFrame(rows)
    seg.to_csv(RESULTS / "passive_window_events.csv", index=False, float_format="%.3f")
    ok = seg.status == "ok"
    print(f"\nstage A: {ok.sum()} of {len(seg)} events usable; status counts {seg.status.value_counts().to_dict()}")
    print(f"onset after closure: median {np.median(seg.onset_ms[ok]):.0f} ms; cycles "
          f"{seg.n_cycles[ok].value_counts().sort_index().to_dict()}")

    A = {w: {q: np.array(S[w][q]).transpose(0, 2, 1) for q in ("V", "I")} for w in S}   # (events, harmonic, phase)
    n_ev = len(A["open"]["V"])

    # ---- paper quantities, frozen (analysis_notch.py): Z (LS, all steps), C (relay open), OLS feeding admittance
    c = an.compute(verbose=False)
    hi = np.array([list(an.HARM).index(h // 50) for h in HARM])
    fi = np.array([list(an.F_ALL).index(h) for h in HARM])
    Z, Zrel = c.Zc[hi], c.rel[hi]
    Yfeed = c.Yols[fi]
    w = 2 * np.pi * np.array(HARM, float)[:, None]
    Yc = 1j * w * c.C[None, :]
    N = sw.N_INV

    def r_of(Y):
        return np.abs((1 + Z * N * Yc) / (1 + Z * N * Y))

    def F_of(Y):
        return np.log(r_of(Y)) / np.log(r_of(Yfeed))

    def stats(idx):
        Yo = y_origin(A["open"]["V"][idx], A["open"]["I"][idx])
        Yp = y_origin(A["passive"]["V"][idx], A["passive"]["I"][idx])
        Ya = y_origin(A["active0"]["V"][idx], A["active0"]["I"][idx])
        Ypi, Ep = y_intercept(A["passive"]["V"][idx], A["passive"]["I"][idx])
        Yai, Ea = y_intercept(A["active0"]["V"][idx], A["active0"]["I"][idx])
        Fp = F_of(Yp)
        band = np.median(Fp[[HARM.index(h) for h in BAND]])
        C_open = sw.fit_cap(np.array(HARM, float), Yo)
        return dict(Yo=Yo, Yp=Yp, Ya=Ya, Ypi=Ypi, Ep=Ep, Yai=Yai, Ea=Ea, Fp=Fp, Fa=F_of(Ya), Fai=F_of(Yai),
                    band=band, C_open=C_open)

    est = stats(np.arange(n_ev))
    rng = np.random.default_rng(SEED)
    boot = [stats(rng.integers(0, n_ev, n_ev)) for _ in range(B_BOOT)]
    q = lambda key: np.percentile(np.array([b[key] for b in boot]), [5, 95], axis=0)
    sd = lambda key: np.sqrt(np.var(np.array([b[key] for b in boot]).real, 0) + np.var(np.array([b[key] for b in boot]).imag, 0))

    # ---- gates
    C_paper = c.C
    g1 = np.abs(est["C_open"] / C_paper - 1)
    gate1 = bool(np.all(g1 < 0.15))
    Ip_scale = np.median(np.abs(est["Yp"][None] * A["passive"]["V"]), 0)            # typical |Y_pas V|
    Ep_sd = sd("Ep")
    e_ok = (np.abs(est["Ep"]) < 2 * Ep_sd) | (np.abs(est["Ep"]) < 0.2 * Ip_scale)
    j950 = HARM.index(950)
    gate2 = bool(np.all(e_ok[j950]))
    print(f"\nG1 relay-open capacitance {np.round(1e6 * est['C_open'], 2).tolist()} uF vs paper "
          f"{np.round(1e6 * C_paper, 2).tolist()} uF (rel. dev. {np.round(g1, 3).tolist()}): {'PASS' if gate1 else 'FAIL'}")
    print(f"G2 passive intercept at 950 Hz |E| {np.round(1e3 * np.abs(est['Ep'][j950]), 2).tolist()} mA, 2 sd "
          f"{np.round(2e3 * Ep_sd[j950], 2).tolist()} mA, 0.2|YV| {np.round(0.2e3 * Ip_scale[j950], 2).tolist()} mA: "
          f"{'PASS' if gate2 else 'FAIL'}")

    # ---- G3 (reported): active0 admittance -> zero-power ratio at 950 Hz, phase a, vs the measured whole-plant value
    ev_on = pd.read_csv(RESULTS / "switching_on_events.csv")
    meas_p0 = float(np.exp(np.log(ev_on[(ev_on.cls == "whole") & (ev_on.phase == "a")].ratio_p0).mean()))
    ra0, ra0i = r_of(est["Ya"])[j950, 0], r_of(est["Yai"])[j950, 0]
    print(f"G3 zero-power ratio at 950 Hz, phase a: from active0 admittance {ra0:.3f} (through origin), "
          f"{ra0i:.3f} (with intercept); measured whole-plant P~0 {meas_p0:.3f}")

    # ---- endpoints and decision
    Fq, Bq = q("Fp"), q("band")
    fp, lo, hi_ = est["Fp"][j950, 0], Fq[0][j950, 0], Fq[1][j950, 0]

    def verdict(lo_, hi__):
        return "control" if hi__ < 0.33 else "filter" if lo_ > 0.67 else "mixture"
    v_primary, v_band = verdict(lo, hi_), verdict(Bq[0], Bq[1])
    if not (gate1 and gate2):
        v_primary = v_band = "not separable (gate failed)"
    print(f"\nPRIMARY F_pas(950 Hz, a) = {fp:.3f} [90 % {lo:.3f}, {hi_:.3f}] -> {v_primary}")
    print(f"BAND median F_pas over {BAND} x abc = {est['band']:.3f} [90 % {Bq[0]:.3f}, {Bq[1]:.3f}] -> {v_band}")

    out = []
    for s_key, s_name in (("Yo", "open"), ("Yp", "passive"), ("Ya", "active0"), ("Yai", "active0_intercept"),
                          ("Ypi", "passive_intercept")):
        for j, h in enumerate(HARM):
            for p in range(3):
                Y = est[s_key][j, p]
                row = {"state": s_name, "f_hz": h, "phase": "abc"[p], "Y_mS": 1e3 * abs(Y),
                       "Yang_deg": np.degrees(np.angle(Y)), "G_mS": 1e3 * Y.real, "B_mS": 1e3 * Y.imag,
                       "C_uF": 1e6 * Y.imag / (2 * np.pi * h), "Z_reliable": bool(Zrel[j, p]),
                       "Yfeed_mS": 1e3 * abs(Yfeed[j, p]), "Yfeed_ang_deg": np.degrees(np.angle(Yfeed[j, p])),
                       "r_feed": r_of(Yfeed)[j, p]}
                if s_name in ("passive", "active0", "active0_intercept"):
                    key = {"passive": "Fp", "active0": "Fa", "active0_intercept": "Fai"}[s_name]
                    Ysrc = {"passive": "Yp", "active0": "Ya", "active0_intercept": "Yai"}[s_name]
                    row.update(r=r_of(est[Ysrc])[j, p], F=est[key][j, p])
                    Fb = q(key)
                    row.update(F_lo=Fb[0][j, p], F_hi=Fb[1][j, p])
                if s_name == "passive":
                    row.update(E_mA=1e3 * abs(est["Ep"][j, p]), E_2sd_mA=2e3 * Ep_sd[j, p],
                               E_ok=bool(e_ok[j, p]), YV_mA=1e3 * Ip_scale[j, p])
                out.append(row)
    df = pd.DataFrame(out)
    # angle spread of the passive admittance (bootstrap), all harmonics
    ang_b = np.degrees(np.angle(np.array([b["Yp"] for b in boot])))
    df.loc[df.state == "passive", "Yang_lo"] = np.percentile(ang_b, 5, axis=0).ravel()
    df.loc[df.state == "passive", "Yang_hi"] = np.percentile(ang_b, 95, axis=0).ravel()
    df.to_csv(RESULTS / "passive_window.csv", index=False, float_format="%.4g")

    print("\npassive admittance per harmonic (phase a | b | c): |Y| mS, angle deg, C uF")
    for j, h in enumerate(HARM):
        print(f"  {h:5d} Hz  " + " | ".join(
            f"{1e3 * abs(est['Yp'][j, p]):6.1f} {np.degrees(np.angle(est['Yp'][j, p])):+6.1f} "
            f"{1e6 * est['Yp'][j, p].imag / (2 * np.pi * h):5.1f}" for p in range(3)))
    if len(A["pas_first2"]["V"]) >= 10:
        y1 = y_origin(A["pas_first2"]["V"], A["pas_first2"]["I"])[j950]
        y2 = y_origin(A["pas_last2"]["V"], A["pas_last2"]["I"])[j950]
        print(f"stability (events with >= 4 cycles, n={len(A['pas_first2']['V'])}), 950 Hz: first two cycles "
              + ", ".join(f"{1e3 * abs(v):.1f} mS {np.degrees(np.angle(v)):+.0f} deg" for v in y1)
              + " | last two " + ", ".join(f"{1e3 * abs(v):.1f} mS {np.degrees(np.angle(v)):+.0f} deg" for v in y2))


if __name__ == "__main__":
    main()
