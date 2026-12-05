"""Source-frame rotation for the KIT switching steps (does the V1 frame bias the OFF steps?).

Pre-registered before computing: preregistrations/INDEX.md
The main chain rotates every window by the measured fundamental phase (Hour.rotated). A step that
changes the fundamental current moves that phase by about Im(Z1 N dI1)/|V1|, h times as much at
harmonic h. Here every window is rotated by the source phase angle(V1 - Z1 N I3_1) instead;
Z1 = R + j w L per phase from Z at 250 and 350 Hz (all 128 steps), 3 iterations from the V1 frame.
P1  950 Hz phase a: share f = 1 - |Z_OFF - Z_ON0|_src / |...|_V1 of the ON/OFF difference
    explained; precondition |Z_ON0,src - Z_ON0,V1| / |Z_ON0,V1| < 2 %.
P2  source frame becomes the main chain if the precondition holds and Z_all(950, a) moves by
    >= 1 % in magnitude or >= 1 deg in angle.
S1  fundamental phase jump at the OFF steps, measured (line fits before/after) vs the model.
S2  median |Z_OFF - Z_ON0| / |Z_all| over the main analysis' reliable (h, p), both frames.
S3  power step (power_step.py definition) at 950 Hz phase a in the source frame.
S4  prediction scores with the source-frame Z (analysis_notch.compute, Y unchanged).
Outputs: results/source_frame.csv, results/source_frame_harmonics.csv, results/source_frame_phasejump.csv,
results/source_frame_z1.csv; by P2 also results/source_frame_z1.json, the Z1 that the main chain
(switching.step_dv_i, power_step.py) then uses for every switching step.
"""
from __future__ import annotations

import sys
from pathlib import Path

import json

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_notch as an  # noqa: E402
import power_step as ps  # noqa: E402
import switching as sw  # noqa: E402

RESULTS = sw.ROOT / "results"
FIT_H = (5, 7)                                     # 250 and 350 Hz, lowest non-triplen harmonics of HARM
N_ITER = 3
K950 = list(an.HARM).index(19)


def set_frame(Z1):
    """Frame of the switching steps: None = V1 frame, else the source frame with Z1 per phase."""
    sw.STEP_Z1 = None if Z1 is None else np.asarray(Z1, complex)


def whole_on():
    ev = pd.read_csv(RESULTS / "switching_on_events.csv")
    return ev[ev.cls == "whole"].groupby("hour").t_s.apply(set).to_dict()


def gather_steps(Z1, jumps=False):
    """dV, NI, kinds over all hours (same steps as the main analysis) in the frame given by Z1
    (None = V1 frame); with jumps=True also the fundamental V1, I1 around every OFF step (S1)."""
    set_frame(Z1)
    whole = whole_on()
    dV, NI, kinds, J = [], [], [], []
    for path in sw.hour_files():
        P = np.load(path)
        hr = sw.Hour(sw.hour_label(path), P["t_ms"], P["X"])
        on_ok = {hr.close_index(t) for t in whole.get(hr.label, set())}
        d, c, k = sw.step_dv_i(hr, an.HARM, on_ok)
        dV.append(d); NI.append(c); kinds += k
        if jumps:
            for i in hr.off:
                win = np.arange(i - sw.W - 1, i + 2 + sw.W)
                J.append((hr.label, i, hr.X[win, 0:3, sw.B1].astype(complex), hr.X[win, 3:6, sw.B1].astype(complex)))
        del hr, P
    set_frame(None)
    return np.concatenate(dV), np.concatenate(NI), np.array(kinds), J


def fit_z1(Z):
    """R + j w L per phase from Z at FIT_H (least squares for L through the origin, mean for R)."""
    k = [list(an.HARM).index(h) for h in FIT_H]
    w = 2 * np.pi * 50 * np.array(FIT_H, float)
    L = (w[:, None] * Z[k].imag).sum(0) / (w ** 2).sum()
    R = Z[k].real.mean(0)
    return R + 1j * 2 * np.pi * 50 * L, L


def split(dV, NI, kinds):
    return {name: sw.z_ls(dV[m], NI[m]) for name, m in
            [("all", np.ones(len(kinds), bool)), ("ON0", kinds == "ON0"), ("OFF", kinds == "OFF")]}


def phase_jumps(J, Z1):
    """S1: measured jump of the fundamental phase at every OFF step and phase (difference of line
    fits to the unwrapped phase before and after, at the step window i) vs the model jump of
    angle(V1 / (V1 - Z1 N I1)) between the side means."""
    W = sw.W
    t = np.arange(-W - 1, 2 + W)
    pre, post = slice(0, W), slice(W + 3, 2 * W + 3)          # windows i-W-1..i-2 and i+2..i+W+1
    rows = []
    for lab, i, V1, I1 in J:
        for p, ph in enumerate("abc"):
            phi = np.unwrap(np.angle(V1[:, p]))
            a0 = np.polyval(np.polyfit(t[pre], phi[pre], 1), 0)
            a1 = np.polyval(np.polyfit(t[post], phi[post], 1), 0)
            g = np.angle(V1[:, p] / (V1[:, p] - Z1[p] * sw.N_INV * I1[:, p]))
            rows.append(dict(hour=lab, i=i, phase=ph, jump_meas_deg=np.degrees(a1 - a0),
                             jump_model_deg=np.degrees(g[post].mean() - g[pre].mean()),
                             dI1_A=abs(sw.N_INV * (I1[post, p].mean() - I1[pre, p].mean())) / np.sqrt(2)))
    return pd.DataFrame(rows)


def chain_scores(dV, NI, kinds, D0):
    """S4: analysis_notch.compute with the given steps (Y, capacitance, ratios unchanged)."""
    D = dict(D0); D["dV"], D["NI"] = dV, NI
    assert (D["kinds"] == kinds).all()
    old = an.gather
    an.gather = lambda: D
    try:
        c = an.compute(verbose=False)
    finally:
        an.gather = old
    s = an.score(c.pred[:, 0], c.kit, c.ih)
    return dict(corr=s["corr"], r2_log=s["r2"], med_abs_err=s["med_abs_err"],
                notch_hz=int(an.F_ALL[c.ih][np.argmin(c.pred[c.ih, 0])]),
                r975=float(c.pred[an.F_ALL == 975, 0][0]), rband=float(np.median(c.pred[c.ih, 0])),
                n_rel_a=int(c.rel[:, 0].sum())), c


def power_z950(Z1):
    set_frame(Z1)
    try:
        dV, NI = ps.gather()
    finally:
        set_frame(None)
    k = list(ps.HARM).index(19)
    return sw.z_ls(dV, NI)[k, 0]


def deg(z):
    return float(np.degrees(np.angle(z)))


def main():
    set_frame(None)                                    # the pre-registered baseline is the V1 frame
    D0 = an.gather()
    c0 = an.compute(verbose=False)
    rel = c0.rel

    # V1 frame: must reproduce the cached main-analysis steps exactly
    dV1, NI1, kinds, _ = gather_steps(None)
    assert np.allclose(dV1, D0["dV"]) and np.allclose(NI1, D0["NI"]) and (kinds == D0["kinds"]).all()
    Zv = split(dV1, NI1, kinds)

    # source frame, 3 iterations from the V1-frame Z
    Z1, L = fit_z1(Zv["all"])
    hist = [dict(iteration=0, **{f"R1_{ph}_mohm": 1e3 * Z1[p].real for p, ph in enumerate("abc")},
                 **{f"L1_{ph}_uH": 1e6 * L[p] for p, ph in enumerate("abc")})]
    for it in range(1, N_ITER + 1):
        last = it == N_ITER
        dVs, NIs, ks, J = gather_steps(Z1, jumps=last)
        Zs = split(dVs, NIs, ks)
        if not last:
            Z1, L = fit_z1(Zs["all"])
        else:
            Z1_final, L_final = fit_z1(Zs["all"])          # reported only: the steps used Z1 of iteration 2
        hist.append(dict(iteration=it, **{f"R1_{ph}_mohm": 1e3 * (Z1 if not last else Z1_final)[p].real
                                          for p, ph in enumerate("abc")},
                         **{f"L1_{ph}_uH": 1e6 * (L if not last else L_final)[p] for p, ph in enumerate("abc")}))
        print(f"iteration {it}: L1 (uH) {np.round(1e6 * (L if not last else L_final), 1).tolist()}", flush=True)
    Z1_used = Z1
    conv = bool(np.all(np.abs(L_final / L - 1) <= 0.05))

    # P1 and P2
    Dv, Ds = Zv["OFF"][K950, 0] - Zv["ON0"][K950, 0], Zs["OFF"][K950, 0] - Zs["ON0"][K950, 0]
    f = 1 - abs(Ds) / abs(Dv)
    on0_shift = abs(Zs["ON0"][K950, 0] - Zv["ON0"][K950, 0]) / abs(Zv["ON0"][K950, 0])
    pre_ok = on0_shift < 0.02
    p1 = ("mechanism not supported" if not pre_ok else "explains most" if f >= 0.5
          else "explains part" if f >= 0.1 else "does not explain")
    dmag = abs(Zs["all"][K950, 0]) / abs(Zv["all"][K950, 0]) - 1
    dang = deg(Zs["all"][K950, 0]) - deg(Zv["all"][K950, 0])
    p2 = "source frame" if pre_ok and (abs(dmag) >= 0.01 or abs(dang) >= 1.0) else "V1 frame stays"

    # S1 phase jumps
    pj = phase_jumps(J, Z1_used)
    pj.to_csv(RESULTS / "source_frame_phasejump.csv", index=False, float_format="%.4g")
    x, y = pj.jump_model_deg.to_numpy(), pj.jump_meas_deg.to_numpy()
    slope = float((x * y).sum() / (x ** 2).sum())
    corr = float(np.corrcoef(x, y)[0, 1])

    # S2 all reliable harmonics
    s2 = {fr: float(np.median((np.abs(Z["OFF"] - Z["ON0"]) / np.abs(Z["all"]))[rel])) for fr, Z in [("V1", Zv), ("src", Zs)]}

    # S3 power step, S4 prediction
    zp_v, zp_s = power_z950(None), power_z950(Z1_used)
    s4v, _ = chain_scores(dV1, NI1, kinds, D0)
    s4s, cs = chain_scores(dVs, NIs, ks, D0)

    rows = []
    for fr, Z in [("V1", Zv), ("src", Zs)]:
        for k in ("all", "ON0", "OFF"):
            rows += [dict(frame=fr, steps=k, f_hz=50 * h, phase=ph, Z_ohm=abs(Z[k][j, p]), Zang_deg=deg(Z[k][j, p]),
                          reliable=bool(rel[j, p]))
                     for j, h in enumerate(an.HARM) for p, ph in enumerate("abc")]
    pd.DataFrame(rows).to_csv(RESULTS / "source_frame_harmonics.csv", index=False, float_format="%.5g")

    summ = dict(
        Z950a_all_V1=abs(Zv["all"][K950, 0]), Zang950a_all_V1=deg(Zv["all"][K950, 0]),
        Z950a_all_src=abs(Zs["all"][K950, 0]), Zang950a_all_src=deg(Zs["all"][K950, 0]),
        Z950a_ON0_V1=abs(Zv["ON0"][K950, 0]), Zang950a_ON0_V1=deg(Zv["ON0"][K950, 0]),
        Z950a_ON0_src=abs(Zs["ON0"][K950, 0]), Zang950a_ON0_src=deg(Zs["ON0"][K950, 0]),
        Z950a_OFF_V1=abs(Zv["OFF"][K950, 0]), Zang950a_OFF_V1=deg(Zv["OFF"][K950, 0]),
        Z950a_OFF_src=abs(Zs["OFF"][K950, 0]), Zang950a_OFF_src=deg(Zs["OFF"][K950, 0]),
        D_V1=abs(Dv), D_src=abs(Ds), f_explained=f, on0_shift=on0_shift, precondition=pre_ok, P1=p1,
        dZmag_rel=dmag, dZang_deg=dang, P2=p2,
        **{f"Z1_{ph}_ohm": f"{Z1_used[p].real:.4f}{Z1_used[p].imag:+.4f}j" for p, ph in enumerate("abc")},
        Z1_converged=conv,
        S1_n=len(pj), S1_slope=slope, S1_corr=corr, S1_X1_ohm_a=float(Z1_used[0].imag * slope),
        S1_median_meas_deg=float(np.median(y)), S1_median_model_deg=float(np.median(x)),
        S2_median_V1=s2["V1"], S2_median_src=s2["src"],
        S3_power_V1=abs(zp_v), S3_power_ang_V1=deg(zp_v), S3_power_src=abs(zp_s), S3_power_ang_src=deg(zp_s),
        **{f"S4_{k}_V1": v for k, v in s4v.items()}, **{f"S4_{k}_src": v for k, v in s4s.items()},
        S4_rel_same=bool((cs.rel == rel).all()))
    pd.DataFrame([summ]).T.rename(columns={0: "value"}).to_csv(RESULTS / "source_frame.csv", float_format="%.5g")
    pd.DataFrame(hist).to_csv(RESULTS / "source_frame_z1.csv", index=False, float_format="%.5g")
    if p2 == "source frame":
        sw.STEP_Z1_FILE.write_text(json.dumps(
            {**{f"R1_{ph}": float(Z1_used[p].real) for p, ph in enumerate("abc")},
             **{f"X1_{ph}": float(Z1_used[p].imag) for p, ph in enumerate("abc")}}, indent=1))
    elif sw.STEP_Z1_FILE.exists():
        sw.STEP_Z1_FILE.unlink()
    for k, v in summ.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
