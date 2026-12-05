"""Uncertainty of Switch & Listen: 95 % intervals (A1) and a GUM-style budget (A2).

Pre-registered before computing: preregistrations/INDEX.md
Quantities: |Z| and angle at 950 Hz (phases a-c), branch-model |Y| and angle at 950 Hz (a-c), and
the phase-a prediction r at the 975 Hz interharmonic (notch) and as the median over the 700-1250 Hz
interharmonics ("band").

A1  Resampling unit = raw hour (16), B = 2000, seed 2027, 95 % percentile interval; every resample
    repeats the whole chain (Z by least squares over the drawn hours' steps, Y by OLS/IV + agreement
    rule + branch fit, relay-open capacitance, prediction). The reliable harmonics of Z stay those of
    the main analysis. Measured ratio (KIT, phase a): bootstrap over the 80 events, B = 2000, seed 2028.
    E_n = |pred - meas| / sqrt(U_pred^2 + U_meas^2), U = 2 u (k = 2).
A2  Rows (u = a / sqrt(3) for a half-width a):
    1 statistical   A1 hour-bootstrap sd.
    2 quantization  LSB / sqrt(12) per sample from the file headers; informative, not added (it is
                    already inside row 1).
    3 sensor gain   current channel x 1.01, whole chain; enters |Z| and |Y| 1:1 (accuracy not
                    published, not added), added for r as |dr| per 1 %.
    4 channel phase current channel +1 deg (and a 10 us delay, reported); bound a = max |angle of the
                    pre-control capacitor at 950 Hz - 90 deg| over the phases.
    5 window        whole chain with Hann instead of rectangular windows (data/processed_hann/).
    6 method        Z from ON steps only vs OFF steps only (main-analysis harmonic set), a = |diff| / 2.
    7 model         r: natural cubic spline instead of linear interpolation; raw OLS admittance at every
                    frequency instead of the branch model. Y(950): a = | |Y_branch| - |Y_OLS| |.
Outputs: results/uncertainty_ci.csv, uncertainty_budget.csv, uncertainty_validation.csv,
uncertainty_hann.csv, uncertainty_extra.csv
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_notch as an  # noqa: E402
import switching as sw  # noqa: E402

RESULTS = sw.ROOT / "results"
B, SEED, SEED_KIT = 2000, 2027, 2028
LEVEL = (2.5, 97.5)
K950, F950, F975 = list(an.HARM).index(19), an.F_ALL == 950, an.F_ALL == 975
N_WIN = 5000                                      # samples per 200 ms window


def chain(c, D=None, hours=None, kinds=None, gI=None, interp="linear", ymodel="branch"):
    """The whole Switch & Listen chain on (a subset of) the cached sufficient statistics.
    hours: indices into D['labels'] (repeats allowed); kinds: restrict steps to 'ON0' or 'OFF';
    gI: complex gain function of frequency applied to the current channel (sensor sensitivity)."""
    D = c.D if D is None else D
    hours = np.arange(len(D["labels"])) if hours is None else hours
    steps = np.concatenate([np.flatnonzero(D["step_hour"] == D["labels"][h]) for h in hours])
    if kinds is not None:
        steps = steps[D["kinds"][steps] == kinds]
    fz = 50 * an.HARM
    gz = np.ones(len(fz)) if gI is None else gI(fz)
    gf = np.ones(len(an.F_ALL)) if gI is None else gI(an.F_ALL)
    Z = sw.z_ls(D["dV"][steps], D["NI"][steps] * gz[None, :, None])
    S = D["sums"][hours].sum(0).astype(complex)
    for i in (0, 2, 4):                                  # numerators sum(I V*) scale with the current gain
        S[i] = S[i] * gf[:, None]
    Yols, Yiv = -S[0] / S[1].real, {1: -S[2] / S[3], 2: -S[4] / S[5]}
    caps = D["caps"][hours].sum(0).astype(complex)
    caps[0] = caps[0] * gz[:, None]
    Ym = np.zeros((len(an.F_ALL), 3), complex)
    for p in range(3):
        if ymodel == "branch":
            q, *_ = sw.fit_y_branch(an.F_ALL, Yols[:, p], {L: Y[:, p] for L, Y in Yiv.items()})
            Ym[:, p] = sw.y_branch(q, c.w)
        else:
            Ym[:, p] = Yols[:, p]
    Yc = 1j * c.w[:, None] * an.capacitance(caps)[None, :]
    Zi = np.zeros((len(an.F_ALL), 3), complex)
    for p in range(3):
        k = c.rel[:, p]
        if interp == "linear":
            Zi[:, p] = sw.interp_complex(an.F_ALL, c.fz[k], Z[k, p])
        else:
            Zi[:, p] = (CubicSpline(c.fz[k], Z[k, p].real, bc_type="natural")(an.F_ALL)
                        + 1j * CubicSpline(c.fz[k], Z[k, p].imag, bc_type="natural")(an.F_ALL))
    pred = sw.ratio_prediction(Zi, Ym, Yc)
    return dict(Z=Z[K950], Y=Ym[F950][0], Yols=Yols[F950][0], pred=pred,
                r975=pred[F975, 0][0], rband=float(np.median(pred[c.ih, 0])))


def quantities(o) -> dict:
    out = {}
    for p, ph in enumerate("abc"):
        out[f"Zmag_{ph}"] = abs(o["Z"][p]); out[f"Zang_{ph}"] = np.degrees(np.angle(o["Z"][p]))
        out[f"Ymag_{ph}"] = 1000 * abs(o["Y"][p]); out[f"Yang_{ph}"] = np.degrees(np.angle(o["Y"][p]))
    out["r975"], out["rband"] = o["r975"], o["rband"]
    return out


def lsb_from_headers() -> dict:
    """ADC step (V, A) from the channel descriptions of every raw file: range / 65535 * scale factor,
    the largest over files and channels of each kind."""
    pat = re.compile(r'<data chnr="(\d)" name="[^"]*" samples="\d+" scaleFactor="([^"]*)" offset="[^"]*" '
                     r'voltageRange="([^"]*)"')
    lsb = {"V": 0.0, "A": 0.0}
    for path in sorted((sw.ROOT / "data" / "raw").glob("*.xml")):
        with open(path, "r", encoding="utf-8") as fh:
            head = fh.read(3_000_000)
        for ch, scale, rng in pat.findall(head):
            kind = "V" if int(ch) <= 3 else ("A" if int(ch) <= 6 else None)
            if kind:
                lsb[kind] = max(lsb[kind], float(rng) / 65535 * float(scale))
    return lsb


def n_steady_windows() -> int:
    n = 0
    for path in sw.hour_files():
        P = np.load(path)
        n += int(sw.Hour(sw.hour_label(path), P["t_ms"], P["X"]).steady_on().sum())
        del P
    return n


def main():
    c = an.compute(verbose=False)
    base = chain(c)
    q0 = quantities(base)
    # the chain must reproduce the main analysis exactly
    assert np.allclose(base["pred"], c.pred) and np.allclose(base["Z"], c.Zc[K950]), "chain differs from analysis_notch"

    # ---------------- A1: hour bootstrap of the whole chain
    rng = np.random.default_rng(SEED)
    n_h = len(c.D["labels"])
    boot = pd.DataFrame([quantities(chain(c, hours=rng.integers(0, n_h, n_h))) for _ in range(B)])
    LR, _ = an.kit_event_logratios()
    rk = np.random.default_rng(SEED_KIT)
    kit_b = []
    for _ in range(B):
        m = np.exp(np.nanmedian(LR[rk.integers(0, len(LR), len(LR))], 0))
        kit_b.append(dict(r975=m[F975][0], rband=float(np.nanmedian(m[c.ih]))))
    kit_b = pd.DataFrame(kit_b)
    kit0 = dict(r975=c.kit[F975][0], rband=float(np.nanmedian(c.kit[c.ih])))
    ci = [dict(quantity=k, source="pred", estimate=q0[k], sd=boot[k].std(ddof=1),
               lo=np.percentile(boot[k], LEVEL[0]), hi=np.percentile(boot[k], LEVEL[1])) for k in q0]
    ci += [dict(quantity=k, source="kit", estimate=kit0[k], sd=kit_b[k].std(ddof=1),
                lo=np.percentile(kit_b[k], LEVEL[0]), hi=np.percentile(kit_b[k], LEVEL[1])) for k in kit0]
    ci = pd.DataFrame(ci)

    # ---------------- A2: budget
    rows = []

    def row(qty, name, typ, a=None, u=None, added=True, note=""):
        if u is None:
            u = a / np.sqrt(3)
        rows.append(dict(quantity=qty, row=name, type=typ, half_width=a, u=u, added=added, note=note))

    targets = ["Zmag_a", "Ymag_a", "r975", "rband"]
    for t in targets + ["Zang_a"]:
        row(t, "statistical", "A", u=boot[t].std(ddof=1), note="hour bootstrap, whole chain")

    # 2 quantization (informative)
    lsb = lsb_from_headers()
    sq = {k: v / np.sqrt(12) for k, v in lsb.items()}
    var_bin = {k: 4 * s ** 2 / N_WIN for k, s in sq.items()}            # complex total variance per phasor
    var_step = {k: 2 * v / sw.W for k, v in var_bin.items()}             # difference of two W-window means
    rq = np.random.default_rng(5)
    D = c.D
    cn = lambda shape, v: rq.normal(0, np.sqrt(v / 2), shape) + 1j * rq.normal(0, np.sqrt(v / 2), shape)
    zq, rq975, rqband = [], [], []
    for _ in range(500):
        dV = D["dV"] + cn(D["dV"].shape, var_step["V"])
        NI = D["NI"] + sw.N_INV * cn(D["NI"].shape, var_step["A"])
        Z = sw.z_ls(dV, NI)
        zq.append(abs(Z[K950, 0]))
        Zi = sw.interp_complex(an.F_ALL, c.fz[c.rel[:, 0]], Z[c.rel[:, 0], 0])
        pr = sw.ratio_prediction(Zi, c.Ym[:, 0], c.Yc[:, 0])
        rq975.append(pr[F975][0]); rqband.append(np.median(pr[c.ih]))
    n_st = n_steady_windows()
    den950 = float(D["sums"][:, 1, F950, 0].real.sum())               # sum |Vc|^2 (stored as complex)
    y_bias = var_bin["V"] / (den950 / n_st)                            # relative dilution of the OLS slope
    pr_y = sw.ratio_prediction(c.Zi[:, 0], c.Ym[:, 0] * (1 - y_bias), c.Yc[:, 0])
    row("Zmag_a", "quantization", "B", u=float(np.std(zq)), added=False, note="inside row 1")
    row("Ymag_a", "quantization", "B", u=float(y_bias * q0["Ymag_a"]), added=False, note="inside row 1")
    row("r975", "quantization", "B", u=float(np.hypot(np.std(rq975), abs(pr_y[F975][0] - q0["r975"]))),
        added=False, note="inside row 1")
    row("rband", "quantization", "B", u=float(np.hypot(np.std(rqband), abs(np.median(pr_y[c.ih]) - q0["rband"]))),
        added=False, note="inside row 1")

    # 3 sensor gain (+1 % on the current channel)
    g = quantities(chain(c, gI=lambda f: np.full(len(f), 1.01)))
    sens_gain = {t: (g[t] - q0[t]) / 0.01 for t in targets}
    row("Zmag_a", "sensor gain", "B", u=0.0, added=False, note=f"c = {sens_gain['Zmag_a'] / q0['Zmag_a']:+.3f} per unit gain; accuracy not published")
    row("Ymag_a", "sensor gain", "B", u=0.0, added=False, note=f"c = {sens_gain['Ymag_a'] / q0['Ymag_a']:+.3f} per unit gain; accuracy not published")
    for t in ("r975", "rband"):
        row(t, "sensor gain", "B", u=abs(g[t] - q0[t]), note="|dr| per 1 % gain")

    # 4 channel phase (+1 deg; 10 us delay reported)
    ph1 = quantities(chain(c, gI=lambda f: np.full(len(f), np.exp(1j * np.radians(1.0)))))
    dly = quantities(chain(c, gI=lambda f: np.exp(-2j * np.pi * np.asarray(f, float) * 10e-6)))
    pw = pd.read_csv(RESULTS / "passive_window.csv")
    ang = pw[(pw.state == "passive") & (pw.f_hz == 950)].Yang_deg.to_numpy()
    a_phi = float(np.max(np.abs(ang - 90)))
    u_phi = a_phi / np.sqrt(3)
    for t in targets:
        row(t, "channel phase", "B", a=abs(ph1[t] - q0[t]) * a_phi,
            note=f"per 1 deg: {ph1[t] - q0[t]:+.4g}; bound {a_phi:.2f} deg; 10 us delay: {dly[t] - q0[t]:+.4g}")
    row("Zang_a", "channel phase", "B", a=a_phi, note="enters the angle directly")

    # 5 window (Hann)
    hann = hann_chain()
    if hann is not None:
        qh, sh, info = hann
        for t in targets:
            row(t, "window", "B", a=abs(qh[t] - q0[t]), note="Hann vs rectangular, whole chain")
        s0 = an.score(c.pred[:, 0], c.kit, c.ih)
        pd.DataFrame([dict(metric=k, rect=v0, hann=v1) for k, v0, v1 in [
            ("Zmag_a", q0["Zmag_a"], qh["Zmag_a"]), ("Zang_a", q0["Zang_a"], qh["Zang_a"]),
            ("Ymag_a", q0["Ymag_a"], qh["Ymag_a"]), ("Yang_a", q0["Yang_a"], qh["Yang_a"]),
            ("r975", q0["r975"], qh["r975"]), ("rband", q0["rband"], qh["rband"]),
            ("corr", s0["corr"], sh["corr"]), ("r2_log", s0["r2"], sh["r2"]),
            ("med_abs_err", s0["med_abs_err"], sh["med_abs_err"]),
            ("notch_hz", int(an.F_ALL[c.ih][np.argmin(c.pred[c.ih, 0])]), info["notch_hz"]),
            ("n_steps", len(c.D["kinds"]), info["n_steps"]),
            ("n_Z_harmonics_a", int(c.rel[:, 0].sum()), info["n_rel_a"])]]).to_csv(
            RESULTS / "uncertainty_hann.csv", index=False, float_format="%.5g")

    # 6 method: ON-only vs OFF-only steps
    on, off = quantities(chain(c, kinds="ON0")), quantities(chain(c, kinds="OFF"))
    for t in ("Zmag_a", "r975", "rband"):
        row(t, "method (ON vs OFF steps)", "B", a=abs(on[t] - off[t]) / 2, note=f"ON {on[t]:.4g}, OFF {off[t]:.4g}")

    # 7 model
    sp = quantities(chain(c, interp="spline"))
    ol = quantities(chain(c, ymodel="ols"))
    for t in ("r975", "rband"):
        row(t, "model: interpolation", "B", a=abs(sp[t] - q0[t]), note=f"spline {sp[t]:.4g}")
        row(t, "model: admittance", "B", a=abs(ol[t] - q0[t]), note=f"raw OLS {ol[t]:.4g}")
    row("Ymag_a", "model: admittance", "B", a=abs(1000 * abs(base["Yols"][0]) - q0["Ymag_a"]),
        note=f"raw OLS {1000 * abs(base['Yols'][0]):.4g} mS")

    bud = pd.DataFrame(rows)
    comb = []
    for t in targets + ["Zang_a"]:
        m = (bud.quantity == t) & bud.added
        uc = float(np.sqrt((bud[m].u ** 2).sum()))
        comb.append(dict(quantity=t, row="combined", type="", half_width=None, u=uc, added=False,
                         note=f"U (k=2) = {2 * uc:.4g}"))
    bud = pd.concat([bud, pd.DataFrame(comb)], ignore_index=True)
    bud.to_csv(RESULTS / "uncertainty_budget.csv", index=False, float_format="%.5g")
    ci.to_csv(RESULTS / "uncertainty_ci.csv", index=False, float_format="%.5g")

    # validation: E_n of prediction against the independent KIT measurement
    en = []
    for t in ("r975", "rband"):
        uc = float(bud[(bud.quantity == t) & (bud.row == "combined")].u.iloc[0])
        um = float(kit_b[t].std(ddof=1))
        d = q0[t] - kit0[t]
        en.append(dict(quantity=t, pred=q0[t], meas=kit0[t], diff=d, U_pred=2 * uc, U_meas=2 * um,
                       En=abs(d) / np.hypot(2 * uc, 2 * um)))
    en = pd.DataFrame(en)
    en.to_csv(RESULTS / "uncertainty_validation.csv", index=False, float_format="%.5g")
    extra = pd.DataFrame([dict(quantity="lsb_V", value=lsb["V"]), dict(quantity="lsb_A", value=lsb["A"]),
                          dict(quantity="n_steady_windows", value=n_st), dict(quantity="phase_bound_deg", value=a_phi),
                          dict(quantity="u_phase_deg", value=u_phi), dict(quantity="n_resamples", value=B)])
    extra.to_csv(RESULTS / "uncertainty_extra.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    for df in (ci, bud, en, extra):
        print(df.to_string(index=False))


def hann_chain():
    """Main chain (analysis_notch.compute, unchanged) on the Hann-window phasors."""
    folder = sw.ROOT / "data" / "processed_hann"
    if len(list(folder.glob("*_phasors.npz"))) != 16:
        print("Hann phasors missing: window row skipped")
        return None
    old = sw.PROCESSED, an.CACHE
    sw.PROCESSED, an.CACHE = folder, folder / "notch_inputs.npz"
    try:
        ch = an.compute(verbose=False)
    finally:
        sw.PROCESSED, an.CACHE = old
    qh = quantities(dict(Z=ch.Zc[K950], Y=ch.Ym[F950][0], r975=ch.pred[F975, 0][0],
                         rband=float(np.median(ch.pred[ch.ih, 0]))))
    sh = an.score(ch.pred[:, 0], ch.kit, ch.ih)
    info = dict(notch_hz=int(an.F_ALL[ch.ih][np.argmin(ch.pred[ch.ih, 0])]), n_steps=len(ch.D["kinds"]),
                n_rel_a=int(ch.rel[:, 0].sum()))
    return qh, sh, info


if __name__ == "__main__":
    main()
