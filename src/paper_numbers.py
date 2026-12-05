"""Every number quoted in the paper, computed from the results (never typed by hand).

Writes paper/numbers.tex (one \\newcommand per number) and paper/tab_robustness.tex (Table I).
main.tex and build_phone_view.py read these files, so a rerun of the pipeline can never leave a
stale number in the paper or in the phone view. Run after robustness.py.

Sources: results/switching_on_events.csv, switching_off_events.csv, notch_per_hour.csv,
robustness.csv, prediction_band.csv, prediction_band_summary.csv, zero_sequence.csv,
baseline_summary.csv, site_requirements.csv, and analysis_notch.compute() (cached Z, Y,
prediction, KIT ratio).
Consistency checks (assert) stop the script when a qualitative statement of the text no longer
holds, e.g. that phase a has the largest |Z| at 950 Hz.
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
PAPER = sw.ROOT / "paper"
V_NOM = 230.0                          # nominal phase voltage, only for the kW and 50 Hz figures

gm = lambda x: float(np.exp(np.log(np.asarray(x)).mean()))
macros: dict[str, str] = {}


def put(name: str, value, fmt: str = "{}"):
    assert name.isalpha(), name
    macros[name] = fmt.format(value)


def switching_numbers():
    on = pd.read_csv(RESULTS / "switching_on_events.csv")
    off = pd.read_csv(RESULTS / "switching_off_events.csv")
    whole = on[on.cls == "whole"]
    ev = lambda d: d.groupby(["hour", "t_s"])
    put("NumHours", on.hour.nunique())
    put("NumOnEvents", len(on) // 3)
    put("NumOffEvents", len(off) // 3)
    put("NumWhole", len(whole) // 3)
    put("NumWholePhases", len(whole))
    put("NumIsolated", len(ev(on[on.cls == "isolated"])))
    put("NumPartial", len(ev(on[on.cls == "partial"])))
    assert (whole.ratio_p0 < 1).all(), "text says the zero-power drop occurs in all event-phases"
    put("PctBeyondThreeSd", 100 * (whole.z_p0 < -3).mean(), "{:.0f}")
    put("ZeroPowerSeconds", whole.zp_s.median(), "{:.0f}")
    # partial events: spread between the first and the last inverter to start (power logs, 15 s
    # samples; inverter 3 at lag 0)
    part = ev(on[on.cls == "partial"]).first()
    lag4 = part[["lag_WR01_s", "lag_WR02_s", "lag_WR04_s"]].assign(WR03=0.0)
    spread = lag4.max(axis=1) - lag4.min(axis=1)
    put("PartialLateMin", spread.min(), "{:.0f}"); put("PartialLateMax", spread.max(), "{:.0f}")

    r0, rf = gm(whole.ratio_p0), gm(whole.ratio_total)
    put("RatioPzero", r0, "{:.3f}")
    put("PctPzeroDrop", 100 * (1 - r0), "{:.0f}")
    put("RatioFull", rf, "{:.3f}")

    hr = whole.groupby("hour")
    p0_h, dy_h = hr.ratio_p0.apply(gm), hr.dY.apply(gm)
    off_h = off.groupby("hour").ratio_total.apply(gm)
    i_h = hr.I1_full_A.mean()
    put("NumWholeHours", len(p0_h))
    put("RatioPzeroHourMin", p0_h.min(), "{:.2f}"); put("RatioPzeroHourMax", p0_h.max(), "{:.2f}")
    put("RatioOffHourMin", off_h.min(), "{:.2f}"); put("RatioOffHourMax", off_h.max(), "{:.2f}")
    put("DeltaYHourMin", dy_h.min(), "{:.1f}"); put("DeltaYHourMax", dy_h.max(), "{:.1f}")
    put("CurrentHourMin", i_h.min(), "{:.1f}"); put("CurrentHourMax", i_h.max(), "{:.0f}")
    put("PowerHourMin", 3 * V_NOM * i_h.min() / 1000, "{:.1f}")
    put("PowerHourMax", 3 * V_NOM * i_h.max() / 1000, "{:.1f}")
    for ph, name in zip("abc", ("A", "B", "C")):
        put(f"RatioOffPhase{name}", gm(off[off.phase == ph].ratio_total), "{:.2f}")
    assert gm(off[off.phase == "a"].ratio_total) < min(gm(off[off.phase == p].ratio_total) for p in "bc")

    # share of the log drop already present at zero power, per hour
    share = hr.apply(lambda g: np.median(np.log(g.ratio_p0) / np.log(g.ratio_total)))
    put("ShareMin", 100 * share.min(), "{:.0f}"); put("ShareMax", 100 * share.max(), "{:.0f}")
    assert 0.4 < share.min() and share.max() < 0.65, "text says about half of the reduction is present at zero power"

    # per-inverter check: inverter 3 closes at zero power after the other three are feeding.
    # Scalar model: each inverter adds x0 when connected at P~0 and xf when feeding.
    x0, xf = (1 / r0 - 1) / sw.N_INV, (1 / rf - 1) / sw.N_INV
    put("PerInverterXzero", x0, "{:.3f}"); put("PerInverterXfeed", xf, "{:.3f}")
    put("RatioIsolatedPred", (1 + 3 * xf) / (1 + 3 * xf + x0), "{:.3f}")
    iso = on[on.cls == "isolated"]
    iso_ev = ev(iso)
    iso_r = iso_ev.ratio_p0.apply(gm)
    lead = -iso_ev[["lag_WR01_s", "lag_WR02_s", "lag_WR04_s"]].first().max(axis=1)   # latest of the others
    put("IsolatedLeadMin", lead.min(), "{:.0f}"); put("IsolatedLeadMax", lead.max(), "{:.0f}")
    put("RatioIsolatedMin", iso_r.min(), "{:.3f}"); put("RatioIsolatedMax", iso_r.max(), "{:.3f}")
    put("RatioIsolatedMean", gm(iso.ratio_p0), "{:.3f}")


def impedance_numbers(c):
    fz, Z, rel = c.fz, c.Zc, c.rel
    kinds = c.D["kinds"]
    put("NumSteps", len(kinds))
    put("NumStepsOff", int((kinds == "OFF").sum())); put("NumStepsOn", int((kinds == "ON0").sum()))

    low = np.isin(an.HARM, [5, 7, 11, 13])                        # 250-650 Hz, non-triplen
    assert (np.angle(Z[low]) > 0).all(), "grid no longer inductive up to 650 Hz"
    put("ZmagTwoFifty", np.abs(Z[an.HARM == 5]).mean(), "{:.1f}")
    put("ZangTwoFifty", np.degrees(np.angle(Z[an.HARM == 5])).mean(), "{:.0f}")
    put("GridLmH", 1e3 * (Z[low].imag / (2 * np.pi * fz[low, None])).mean(), "{:.2f}")

    # resonance: |Z| peak 850-1050 Hz per phase, angle zero crossing (phase a)
    pk = [np.abs(Z[rel[:, p] & (fz >= 850) & (fz <= 1050), p]).max() for p in range(3)]
    put("ZpeakMin", min(pk), "{:.2f}"); put("ZpeakMax", max(pk), "{:.2f}")
    k = rel[:, 0]
    f, ang = fz[k], np.degrees(np.angle(Z[k, 0]))
    j = next(i for i in range(len(f) - 1) if f[i] >= 850 and ang[i] > 0 >= ang[i + 1])
    f0 = f[j] + (f[j + 1] - f[j]) * ang[j] / (ang[j] - ang[j + 1])
    put("ZzeroCrossHz", round(f0, -1), "{:.0f}")
    put("ZresKHz", f0 / 1000, "{:.1f}")
    # |Z| peak per phase (main chain); the text no longer orders it against the crossing: with the post hoc
    # moment correction (posthoc_checks.py H6b) the peak moves to the even harmonic at 1000 Hz
    sel = [rel[:, p] & (fz >= 850) & (fz <= 1050) for p in range(3)]
    fpk = [fz[sel[p]][np.abs(Z[sel[p], p]).argmax()] for p in range(3)]
    put("ZpeakHzMin", min(fpk)); put("ZpeakHzMax", max(fpk))
    put("ZangElevenFifty", np.degrees(np.angle(Z[an.HARM == 23, 0][0])), "{:.0f}")
    assert (np.angle(Z[an.HARM == 23]) < 0).all(), "grid no longer capacitive at 1150 Hz"
    k23 = list(an.HARM).index(23)
    if np.degrees(np.angle(Z[k23, 0])) < -90:
        sd23 = sw.z_ls_sd(c.D["dV"], c.D["NI"])[k23, 0]
        assert abs(Z[k23, 0].real) < 2 * sd23, "text: real part at 1150 Hz zero within its uncertainty"
    z950 = np.abs(Z[an.HARM == 19][0])
    assert z950.argmax() == 0, "phase a no longer has the largest |Z| at 950 Hz"
    put("ZnineFiftyA", z950[0], "{:.2f}")

    # inverter admittance over the band, all phases
    band = (an.F_ALL >= an.BAND[0]) & (an.F_ALL <= an.BAND[1])
    Yb = c.Ym[band]
    put("YmagMin", 1000 * np.abs(Yb).min(), "{:.0f}"); put("YmagMax", 1000 * np.abs(Yb).max(), "{:.0f}")
    put("YangMin", np.degrees(np.angle(Yb)).min(), "{:+.0f}"); put("YangMax", np.degrees(np.angle(Yb)).max(), "{:+.0f}")
    R, Cb, Lb, Gb = [], [], [], []
    for p in range(3):
        q, *_ = sw.fit_y_branch(an.F_ALL, c.Yols[:, p], {L: Y[:, p] for L, Y in c.Yiv.items()})
        R.append(np.exp(q[0])); Lb.append(np.exp(q[1])); Cb.append(np.exp(q[2])); Gb.append(np.exp(q[3]))
    put("YRmin", min(R), "{:.1f}"); put("YRmax", max(R), "{:.1f}"); put("YRround", np.mean(R), "{:.0f}")
    assert max(Gb) < 1e-6, "text: the branch fit converges to G = 0"
    put("BranchCMin", 1e6 * min(Cb), "{:.0f}"); put("BranchCMax", 1e6 * max(Cb), "{:.0f}")
    put("BranchLMax", 1e3 * max(Lb), "{:.2f}")
    # how well the branch model follows the regression at the robust harmonics
    band_dev, low_dev = 0.0, 0.0
    for p in range(3):
        u = c.y_used[:, p]
        f_u, r = an.F_ALL[u], np.abs(c.Ym[u, p]) / np.abs(c.Yols[u, p]) - 1
        band_dev = max(band_dev, np.abs(r[f_u >= 550]).max())
        low_dev = max(low_dev, -r[f_u < 400].min())
    put("YFitBandDevPct", 100 * band_dev, "{:.0f}"); put("YFitLowDevPct", 100 * low_dev, "{:.0f}")

    # listen assumes grid-side fluctuations: emission-driven ones would give Y = -1/(N Z) instead
    f = an.F_ALL == 950
    g_emis = 1000 * (-1 / (sw.N_INV * c.Zc[an.HARM == 19, 0][0])).real
    g_ols = 1000 * c.Yols[f, 0][0].real
    # text (5 Oct): Y_hat = (1-w) Y - w/(NZ); with Re(-1/(NZ)) < 0 a positive measured conductance is a lower bound
    assert g_emis < 0 < g_ols, "text: emission alternative has negative conductance, measured one positive (lower bound)"
    put("EmisGmS", g_emis, "{:.0f}")
    put("YOlsGmS", g_ols, "{:.0f}")

    # capacitance that stays connected with the relay open (off-state admittance, relay-open windows)
    Cs = c.D["caps"].sum(0)
    Yc_h = -Cs[0] / Cs[1].real
    k = (an.HARM % 3 != 0) & (an.HARM <= 25)
    ang = np.degrees(np.angle(Yc_h[k]))
    assert (np.abs(ang - 90) < 30).all(), "text calls the relay-open admittance capacitive"
    put("CapuF", 1e6 * c.C.mean(), "{:.1f}")
    put("CapFiftyA", 2 * np.pi * 50 * c.C.mean() * V_NOM, "{:.2f}")
    band = (an.F_ALL >= an.BAND[0]) & (an.F_ALL <= an.BAND[1])
    no_c = sw.ratio_prediction(c.Zi[:, 0], c.Ym[:, 0])
    put("CapEffectPct", 100 * np.max(np.abs(c.pred[band, 0] / no_c[band] - 1)), "{:.0f}")


def zero_sequence_numbers():
    """Triplen harmonics: the inverter carries no zero-sequence current (src/check_zero_sequence.py)."""
    df = pd.read_csv(RESULTS / "zero_sequence.csv").set_index("f_hz") / np.sqrt(2)   # peak -> rms
    trip = df.loc[[150, 450, 750, 1050]]
    assert trip.I0_A.max() < 0.01, "text says the zero-sequence current stays below 0.01 A"
    put("VzeroSevenFifty", df.loc[750, "V0_V"], "{:.1f}")
    put("VphNineFifty", df.loc[950, "Vph_V"], "{:.1f}")
    put("IphNineFifty", df.loc[950, "Iph_A"], "{:.2f}")


def band_numbers():
    """Bootstrap band of the prediction and interval of the measurement (src/prediction_band.py)."""
    v = pd.read_csv(RESULTS / "prediction_band_summary.csv").set_index("quantity").value
    put("BandResamples", v.n_resamples, "{:.0f}")
    put("BandPoints", v.n_ih_points, "{:.0f}")
    put("BandInside", v.n_inside, "{:.0f}")
    put("BandOverlap", v.n_overlap_with_kit_interval, "{:.0f}")
    put("BandCorrLo", v.corr_lo, "{:.2f}"); put("BandCorrHi", v.corr_hi, "{:.2f}")
    put("BandNotchPct", 100 * v.notch_share_at_measured, "{:.0f}")
    put("BandWidth", v.band_width_median, "{:.2f}")
    put("KitWidth", v.kit_width_median, "{:.2f}")
    assert v.band_width_median < 0.1, "text calls the band narrow"
    assert v.n_overlap_with_kit_interval < v.n_ih_points / 2, "text says most differences are systematic"
    b = pd.read_csv(RESULTS / "prediction_band.csv")
    b = b[(b.f_hz >= an.BAND[0]) & (b.f_hz <= an.BAND[1]) & (b.f_hz % 50 != 0)]
    apart = b[(b.kit_hi < b.band_lo) | (b.kit_lo > b.band_hi)]
    shallow, deep = apart[apart.pred_a > apart.kit_a], apart[apart.pred_a < apart.kit_a]
    assert set(shallow.f_hz) == {725, 775, 825, 1175} and set(deep.f_hz) == {975, 1025, 1075}, \
        "text: too shallow on the flanks (725-825, 1175 Hz), too deep at and just above the minimum (975-1075 Hz)"


def prediction_numbers(c):
    F = an.F_ALL
    s = an.score(c.pred[:, 0], c.kit, c.ih)
    put("NumKitEvents", c.n_ev)
    put("PredMedErr", s["med_abs_err"], "{:.3f}")
    put("PredRsq", s["r2"], "{:.2f}")
    put("PredCorr", s["corr"], "{:.2f}")
    put("PredShallowPct", 100 * (np.exp(s["log_bias"]) - 1), "{:.1f}")
    put("PredNotchHz", F[c.ih][np.argmin(c.pred[c.ih, 0])], "{:.0f}")
    put("MeasNotchHz", F[c.ih][np.nanargmin(c.kit[c.ih])], "{:.0f}")
    assert macros["PredNotchHz"] == macros["MeasNotchHz"], "text says the predicted notch is where it is measured"
    put("PredBandMedian", np.median(c.pred[c.ih, 0]), "{:.2f}")
    put("MeasBandMedian", np.nanmedian(c.kit[c.ih]), "{:.2f}")
    sh = an.score(c.pred[:, 0], c.kit, c.hb)
    put("PredRsqHarm", sh["r2"], "{:.2f}")
    # the two harmonics with the largest error, in frequency order
    fh, err = F[c.hb], np.abs(c.pred[c.hb, 0] - c.kit[c.hb])
    worst = np.sort(np.argsort(-err)[:2])
    for i, name in zip(worst, ("One", "Two")):
        put(f"Worst{name}Hz", fh[i], "{:.0f}")
        put(f"Worst{name}Pred", c.pred[c.hb, 0][i], "{:.2f}")
        put(f"Worst{name}Meas", c.kit[c.hb][i], "{:.2f}")

    ph = pd.read_csv(RESULTS / "notch_per_hour.csv")
    put("NumHourPhase", len(ph))
    put("PerHourErr", np.mean(np.abs(ph.core_pred - ph.core_meas)), "{:.2f}")
    put("PerHourSpread", np.std(ph.core_meas), "{:.2f}")


ROBUST_LABELS = {
    "Z: R+jwL from 250-650 Hz, extrapolated": (r"$R+j\omega L$ (250--650\,Hz)", "branch"),
    "Z: (R+jwL)||C fitted to reliable harmonics": (r"$(R+j\omega L)\parallel C$ fit", "branch"),
    "Z: median of step ratios, reliable harmonics": ("Median of step ratios", "branch"),
    "Z: least squares, reliable harmonics": ("LS, all harmonics", "branch"),
    "Z: least squares, reliable non-triplen (final)": (r"\textbf{LS, non-triplen (main)}", r"\textbf{branch}"),
    "Z: least squares, ON steps only (no emission), reliable non-triplen": ("ON steps only", "branch"),
    "final Z, Y: raw OLS at each frequency (no model)": ("LS, non-triplen", "OLS"),
}


def robustness_table(c):
    df = pd.read_csv(RESULTS / "robustness.csv")
    num = lambda v, d: f"${v:.{d}f}$" if round(v, d) < 0 else f"{abs(v) if round(v, d) == 0 else v:.{d}f}"
    smooth_rows, meas_rows = [], []
    for idx, r in df.iterrows():
        z_lab, y_lab = ROBUST_LABELS[r.variant]
        cells = [z_lab, y_lab, num(r.r2_log, 2), num(r["corr"], 2), num(r.median_abs_err, 2),
                 f"{r.notch_min_hz:.0f}"]
        if "(final)" in r.variant:
            cells = cells[:2] + [rf"\textbf{{{x}}}" for x in cells[2:]]
            line = r"\rowcolor{tblhi}" + " & ".join(cells) + r"\\"
        else:
            line = " & ".join(cells) + r"\\"
        (smooth_rows if idx < 2 else meas_rows).append(line)
    # all pre-registered GP rows (preregistrations/INDEX.md, G9: "hepsi raporlanir");
    # the paper chain (linear Z / RLC Y) is already the bold row above
    gpv = pd.read_csv(RESULTS / "gp_variants.csv").set_index("variant")
    gp_labels = [("GP Z / GP Y (main candidate)", ("GP", "GP")),
                 ("GP Z / RLC Y", ("GP", "branch")),
                 ("linear Z / GP Y", ("LS, non-triplen", "GP")),
                 ("GP Z / GP Y from harmonics only (sensitivity)", (r"GP (harm.\ only)", "GP"))]
    gp_row = "\n".join(" & ".join([zl, yl, num(gpv.loc[v].r2_log, 2), num(gpv.loc[v]["corr"], 2),
                                   num(gpv.loc[v].median_abs_err, 2), f"{gpv.loc[v].notch_min_hz:.0f}"]) + r"\\"
                       for v, (zl, yl) in gp_labels)
    # post hoc rows prompted by an internal review
    pv = pd.read_csv(RESULTS / "posthoc_checks_variants.csv").set_index("variant")
    # IV rows: between harmonics the lagged products have no defined reference frame (switching.Hour.rotated uses a
    # non-integer order there); the rows stay as computed and are marked
    ph_labels = [("moment-corrected step least squares / model", ("Moment-corrected", "branch")),
                 ("instrumental, lag 1 window(s), at every frequency", ("LS, non-triplen", r"IV ($k=1$)$^\S$")),
                 ("instrumental, lag 2 window(s), at every frequency", ("LS, non-triplen", r"IV ($k=2$)$^\S$"))]
    ph_row = "\n".join(" & ".join([zl, yl, num(pv.loc[v].r2_log, 2), num(pv.loc[v]["corr"], 2),
                                   num(pv.loc[v].med_abs_err, 2), f"{pv.loc[v].notch_hz:.0f}"]) + r"\\"
                       for v, (zl, yl) in ph_labels)
    gp_z = gpv.loc[[v for v, _ in gp_labels if v.startswith("GP Z")]]
    assert (gp_z.notch_min_hz == 1025).all() and int(gpv.loc["linear Z / GP Y"].notch_min_hz) == 975, \
        "text: every variant with a GP for Z puts the minimum at 1025 Hz"
    # GP pre-registration G7: coverage <= 6/11 -> the "flank errors from interpolation" explanation is dropped
    gps = pd.read_csv(RESULTS / "gp_summary.csv").set_index("quantity").value
    assert float(gps["coverage_ih"]) <= 6, "text calls the flank differences model error (G7); coverage now allows the explanation"
    gp_all = gpv.loc[[v for v, _ in gp_labels]]
    put("GPRsqMax", gp_all.r2_log.max(), "{:.2f}")
    assert int(gp_all.loc[gp_all.r2_log.idxmax()].notch_min_hz) != int(macros["MeasNotchHz"]), \
        "text: the best GP variant misses the notch"
    smooth, measured = df.iloc[:2], df.iloc[2:]
    final, raw = df[df.variant.str.contains(r"\(final\)")].iloc[0], df.iloc[-1]
    assert raw.variant.startswith("final Z, Y: raw OLS") and raw.pred_950 > final.pred_950, \
        "text says the raw OLS admittance gives a too shallow notch"
    put("CorrSmoothMin", smooth["corr"].min(), "{:.2f}"); put("CorrSmoothMax", smooth["corr"].max(), "{:.2f}")
    bound = np.ceil(100 * smooth["corr"].max()) / 100              # "correlation below X": X rounded up
    if bound <= smooth["corr"].max():
        bound += 0.01
    put("CorrSmoothBound", bound, "{:.2f}")
    assert smooth["corr"].max() < bound
    put("CorrMeasZMin", measured["corr"].min(), "{:.2f}"); put("CorrMeasZMax", measured["corr"].max(), "{:.2f}")
    meas_min = int(an.F_ALL[c.ih][np.nanargmin(c.kit[c.ih])])
    med = measured.variant.str.startswith("Z: median of step ratios")
    assert (measured[~med].notch_min_hz == meas_min).all(), "text: the least-squares variants hit the notch"
    assert int(measured[med].notch_min_hz.iloc[0]) != meas_min, "text: the median of step ratios misses it"
    put("MedianNotchHz", int(measured[med].notch_min_hz.iloc[0]))
    assert (smooth.r2_log < 0).all(), "text: smooth grid models fail (R2 < 0)"
    tab = "\n".join([
        "% generated by src/paper_numbers.py from results/robustness.csv -- do not edit",
        r"\begin{table}[t]",
        rf"\caption{{Robustness of ratio prediction (phase a, 700--1250\,Hz)}}",
        r"\label{tab:robust}",
        r"\centering",
        r"\footnotesize\setlength{\tabcolsep}{3pt}\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}\setlength{\extrarowheight}{1.4pt}\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabularx}{\columnwidth}{@{}Xlrrrr@{}}",
        r"\toprule",
        r"\rowcolor{tblhead}\textbf{$Z$ estimator} & \textbf{$Y$} & \textbf{$R^2$} & \textbf{corr.} & \textbf{$|$err.$|$} & \textbf{min.\ [Hz]}\\",
        r"\midrule",
        r"\rowcolor{tblband}\multicolumn{6}{@{}l@{}}{\emph{Smooth grid models}}\\",
        *smooth_rows,
        r"\rowcolor{tblband}\multicolumn{6}{@{}l@{}}{\emph{Measured $Z$ from switching steps}}\\",
        *meas_rows,
        r"\rowcolor{tblband}\multicolumn{6}{@{}l@{}}{\emph{Pre-registered GP variants}$^\dagger$}\\",
        gp_row,
        r"\rowcolor{tblband}\multicolumn{6}{@{}l@{}}{\emph{Post hoc checks}$^\ddagger$}\\",
        ph_row,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\par\vspace{3pt}\noindent\parbox{\columnwidth}{\footnotesize LS: least squares; $|$err.$|$: med.\ abs.\ err.; "
        rf"notch: {meas_min}\,Hz. "
        r"$^\dagger$GP: physics-structured Gaussian process. $^\ddagger$Post hoc. "
        r"$^\S$No phase frame between harmonics (III-A).}",
        r"\end{table}",
    ])
    (PAPER / "tab_robustness.tex").write_text(tab + "\n", encoding="utf-8")


def baseline_numbers():
    """Voltage-only fits (src/baseline_voltage_fit.py): macros and Table II."""
    df = pd.read_csv(RESULTS / "baseline_summary.csv")
    meas, a, b = (df[df.model.str.startswith(k)].iloc[0] for k in ("measured", "A:", "B:"))
    assert (a.resonance_in, b.resonance_in, meas.resonance_in) == ("inverter", "grid", "grid")
    assert a.notch_hz == b.notch_hz == meas.notch_hz
    for name, r in (("BaseA", a), ("BaseB", b), ("Meas", meas)):
        put(f"{name}FitRsq", r.r2_fit_ih, "{:.2f}")
        put(f"{name}HeldRsq", r.r2_heldout_h, "{:.2f}")
        put(f"{name}YShape", r.Y_shape, "{:.1f}")
        put(f"{name}ZShape", r.Z_shape, "{:.1f}")
        put(f"{name}ResHz", r.resonance_hz, "{:.0f}")
    put("BaseNotchHz", a.notch_hz, "{:.0f}")
    row = lambda label, r: (rf"{label} & {r.r2_fit_ih:.2f} & {r.r2_heldout_h:.2f} & {r.Y_shape:.1f} & "
                            rf"{r.Z_shape:.1f} & {r.resonance_in}, {r.resonance_hz:.0f}\\")
    tab = "\n".join([
        "% generated by src/paper_numbers.py from results/baseline_summary.csv -- do not edit",
        r"\begin{table}[t]",
        r"\caption{Voltage-only fits versus separately measured $Z$ and $Y$ (phase a). $R^2$ of the log ratio at the fitted interharmonics above 100\,Hz (IH) and the held-out harmonics (H); nothing in the last row is fitted to the ratio}",
        r"\label{tab:baseline}",
        r"\centering",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lccccl@{}}",
        r"\toprule",
        r"Model & $R^2_\mathrm{IH}$ & $R^2_\mathrm{H}$ & $\frac{|Y_{950}|}{|Y_{250}|}$ & "
        r"$\frac{|Z_{950}|}{|Z_{250}|}$ & resonance [Hz]\\",
        r"\midrule",
        row(r"A: $R+j\omega L$ / $R$--$L$--$C$ trap", a),
        row(r"B: $(R+j\omega L)\parallel C$ / $G$", b),
        r"\midrule",
        row(r"measured $Z$, $Y$ (no fit)", meas),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (PAPER / "tab_baseline.tex").write_text(tab + "\n", encoding="utf-8")


def site_numbers():
    """Data needed at another site (src/site_requirements.py)."""
    df = pd.read_csv(RESULTS / "site_requirements.csv")
    get = lambda q, n=None: df[(df.quantity == q) & ((df.n == n) if n is not None else True)].iloc[0]
    put("ZsdPerStep", get("Z950_rel_sd_single_step").value, "{:.2f}")
    put("StepsTenPct", get("steps_for_10pct").n, "{:.0f}")
    put("StepsFivePct", get("steps_for_5pct").n, "{:.0f}")
    put("YsdOneHourPct", 100 * get("Y950_rel_sd_one_hour").value, "{:.0f}")
    put("YsdAllHoursPct", 100 * get("Y950_rel_sd_all_hours").value, "{:.0f}")
    put("RatioNowNotch", get("ratio975_pred_N_times", 1).value, "{:.2f}")
    put("RatioDoubleNotch", get("ratio975_pred_N_times", 2).value, "{:.2f}")


def sun_numbers():
    """Passing clouds instead of switching (src/sun_switch.py, pre-registered; verdict reported as is)."""
    s = pd.read_csv(RESULTS / "sun_switch_summary.csv").iloc[0]
    h = pd.read_csv(RESULTS / "sun_switch_hours.csv")
    assert s.verdict == "fails", "text says clouds did not suffice"
    put("SunUsable", s.n_usable, "{:.0f}")
    put("SunTotal", s.n_total, "{:.0f}")
    put("SunSwingMaxkW", h.p3_swing_sd_W.max() / 1000, "{:.1f}")
    put("SunM", s.m, "{:.1f}")


def step_split_numbers(c):
    """ON-only vs OFF-only switching steps and the pure power step (pre-registered checks,
    preregistrations/INDEX.md; reported as they came out)."""
    k = list(an.HARM).index(19)
    out = {}
    for kind in ("ON0", "OFF"):
        m = c.D["kinds"] == kind
        out[kind] = (sw.z_ls(c.D["dV"][m], c.D["NI"][m])[k, 0], sw.z_ls_sd(c.D["dV"][m], c.D["NI"][m])[k, 0])
    (zon, son), (zoff, soff) = out["ON0"], out["OFF"]
    assert abs(zoff - zon) / np.hypot(son, soff) > 3, "text says ON and OFF steps differ beyond their uncertainty"
    put("OnZ", abs(zon), "{:.2f}"); put("OnAng", np.degrees(np.angle(zon)), "{:.0f}")
    put("OffZ", abs(zoff), "{:.2f}"); put("OffAng", np.degrees(np.angle(zoff)), "{:.0f}")
    r = pd.read_csv(RESULTS / "robustness.csv").set_index("variant")
    on = r.loc["Z: least squares, ON steps only (no emission), reliable non-triplen"]
    fin = r.loc["Z: least squares, reliable non-triplen (final)"]
    assert on["corr"] >= fin["corr"] - 0.02 and on.notch_min_hz == fin.notch_min_hz, "text says ON-only is equally good"
    ps = pd.read_csv(RESULTS / "power_step_summary.csv").iloc[0]
    assert ps.verdict == "partial", "text says the power step agrees partly (pre-registered verdict)"
    put("PowerZ", ps.z950a_power_ohm, "{:.2f}")
    put("PowerAng", ps.z950a_power_deg, "{:.0f}")


def passive_numbers(c):
    """Inverter 3 before and after its current controller starts (pre-registered test,
    preregistrations/INDEX.md; results/passive_window*.csv from src/passive_window.py).
    The zero-power check is also given with Z from the OFF steps alone (disjoint from the relay-close steps whose
    window defines the measured zero-power ratio); added after the result on a verifier's advice, not a decision rule."""
    e = pd.read_csv(RESULTS / "passive_window_events.csv")
    d = pd.read_csv(RESULTS / "passive_window.csv")
    assert (e.status == "ok").all(), "text says all ON events are usable"
    put("CtrlOnsetMs", e.onset_ms.median(), "{:.0f}")
    put("CtrlOnsetMin", e.onset_ms.min(), "{:.0f}"); put("CtrlOnsetMax", e.onset_ms.max(), "{:.0f}")
    put("IfiftyPassive", e.I50_passive_A.median(), "{:.2f}"); put("IfiftyActive", e.I50_active0_A.median(), "{:.2f}")
    p = d[d.state == "passive"]
    assert (p.Yang_deg.between(75, 105)).all(), "text says the uncontrolled inverter is a capacitor at every harmonic"
    put("PasCuF", p.C_uF.median(), "{:.1f}")
    put("PasCmin", p.C_uF.min(), "{:.1f}"); put("PasCmax", p.C_uF.max(), "{:.1f}")
    put("PasAngMin", p.Yang_deg.min(), "{:.0f}"); put("PasAngMax", p.Yang_deg.max(), "{:.0f}")
    put("PasNHarm", p.f_hz.nunique(), "{:d}")   # "at all ... non-triplen harmonics from 250 Hz to 1450 Hz"
    assert p.f_hz.min() == 250 and p.f_hz.max() == 1450 and not (p.f_hz % 150 == 0).any(), "text: non-triplen, 250-1450 Hz"
    p9 = p[p.f_hz == 950].set_index("phase")
    assert (p9.r > 1).all() and p9.loc["a", "F_hi"] < 0.33, "text says the filter alone would amplify at 950 Hz (verdict: control)"
    put("PasRatioMin", p9.r.min(), "{:.2f}"); put("PasRatioMax", p9.r.max(), "{:.2f}")
    put("PasF", p9.loc["a", "F"], "{:.2f}")
    # post hoc, descriptive (preregistrations/INDEX.md): spread of the pre-control capacitance between
    # the phases at 950 Hz, seen through the same voltage and current channels as the per-phase |Z|
    put("PasCSpreadPct", 100 * (p9.C_uF.max() / p9.C_uF.min() - 1), "{:.0f}")
    a9 = d[(d.state == "active0") & (d.f_hz == 950)].set_index("phase")
    on = pd.read_csv(RESULTS / "switching_on_events.csv")
    meas = {ph: gm(on[(on.cls == "whole") & (on.phase == ph)].ratio_p0) for ph in "abc"}
    assert all(abs(a9.loc[ph, "r"] - meas[ph]) < 0.03 for ph in "abc"), "text says the controlled admittance predicts the P~0 ratio"
    for ph in "abc":
        put(f"CtrlPred{ph.upper()}", a9.loc[ph, "r"], "{:.2f}")
        put(f"PzeroMeas{ph.upper()}", meas[ph], "{:.2f}")
    put("CtrlMaxDiff", np.ceil(100 * max(abs(a9.loc[ph, "r"] - meas[ph]) for ph in "abc")) / 100, "{:.2f}")
    put("CtrlGmin", a9.G_mS.min(), "{:.0f}"); put("CtrlGmax", a9.G_mS.max(), "{:.0f}")
    put("PasGmax", p.G_mS.abs().max(), "{:.0f}")
    k = list(an.HARM).index(19)
    off = c.D["kinds"] == "OFF"
    Zoff = sw.z_ls(c.D["dV"][off], c.D["NI"][off])[k]
    Ya0 = 1e-3 * (a9.loc[list("abc"), "G_mS"].values + 1j * a9.loc[list("abc"), "B_mS"].values)
    Yc = 1j * 2 * np.pi * 950 * c.C
    r_off = np.abs((1 + Zoff * sw.N_INV * Yc) / (1 + Zoff * sw.N_INV * Ya0))
    assert all(abs(r_off[i] - meas[ph]) < 0.05 for i, ph in enumerate("abc")), "text says the check holds with OFF-step Z"
    assert all(abs(r_off[i] - meas[ph]) <= float(macros["CtrlMaxDiff"]) for i, ph in enumerate("abc")), \
        "abstract: within CtrlMaxDiff also with OFF-step Z"
    for i, ph in enumerate("abc"):
        put(f"CtrlPredOff{ph.upper()}", r_off[i], "{:.2f}")


def plant_state_numbers():
    """Voltage-only plant-state classifier (pre-registered, preregistrations/INDEX.md)."""
    summ = pd.read_csv(RESULTS / "plant_state_ml_summary.csv")
    folds = pd.read_csv(RESULTS / "plant_state_ml_folds.csv")
    verdict = pd.read_csv(RESULTS / "plant_state_ml_verdict.csv").iloc[0]
    imp = pd.read_csv(RESULTS / "plant_state_ml_importance.csv").dropna(subset=["band_share"])
    fp = pd.read_csv(RESULTS / "plant_state_fingerprint.csv")
    lodo = summ[summ.scheme == "LODO"].set_index(["model", "set"])
    loho = summ[summ.scheme == "LOHO"].set_index(["model", "set"])
    acc = lambda m, st: lodo.loc[(m, st), "bal_acc"]
    assert verdict.decision == "GO C" and bool(verdict.S1) and bool(verdict.S2), "text says the pre-registered test passed"
    assert bool(verdict.S3_importance) and bool(verdict.S3_ablation), "text says the evidence sits in the band"
    n = folds[(folds.scheme == "LODO") & (folds.model == "LR") & (folds["set"] == "IH-BANT")].n_test.sum()
    put("MLSegments", int(n))
    put("MLAccPrimary", acc("LR", "IH-BANT"), "{:.3f}")
    put("MLAccPrimaryPct", 100 * acc("LR", "IH-BANT"), "{:.1f}")
    put("MLAucPrimary", lodo.loc[("LR", "IH-BANT"), "auc"], "{:.4f}")
    put("MLAccGBBand", acc("GB", "IH-BANT"), "{:.3f}")
    put("MLAccGBFull", acc("GB", "TAM"), "{:.2f}")
    put("MLAccLRFull", acc("LR", "TAM"), "{:.2f}")
    put("MLAccGBNoBand", acc("GB", "BANTSIZ"), "{:.2f}")
    put("MLAccLRNoBand", acc("LR", "BANTSIZ"), "{:.2f}")
    put("MLAccThr", acc("T1", "-"), "{:.2f}")
    put("MLAccThrPct", 100 * acc("T1", "-"), "{:.0f}")
    put("MLAccTHD", acc("T2-THD", "-"), "{:.2f}")
    lf = folds[(folds.scheme == "LODO")].set_index(["model", "set", "fold"])
    prim = lf.loc[("LR", "IH-BANT")].bal_acc
    put("MLAccPrimaryDayMin", prim.min(), "{:.3f}"); put("MLAccPrimaryDayMax", prim.max(), "{:.3f}")
    nob = lf.loc[("LR", "BANTSIZ")]
    put("MLAccLRNoBandDayMin", nob.bal_acc.min(), "{:.2f}"); put("MLAccLRNoBandDayMax", nob.bal_acc.max(), "{:.2f}")
    put("MLAucLRNoBandMin", nob.auc.min(), "{:.2f}"); put("MLAucLRNoBandMax", nob.auc.max(), "{:.2f}")
    assert nob.auc.min() > 0.9 and nob.bal_acc.min() < 0.6 < 0.9 < nob.bal_acc.max(), "text says: outside the band the scores still rank the classes, but the threshold does not carry over to the other day"
    assert prim.min() > 0.99, "text says both directions exceed 0.99"
    ml_loho = loho.loc[[i for i in loho.index if i[0] in ("LR", "GB")], "bal_acc"]
    put("MLLohoMin", np.floor(100 * ml_loho.min()) / 100, "{:.2f}")  # text: "more than"
    put("MLBandShareMin", imp.band_share.min(), "{:.2f}")
    put("MLBandFeatPct", 100 * imp.feature_share.iloc[0], "{:.0f}")
    pooled = fp[fp.day == "pooled"]
    assert (pooled.ratio < 1).all(), "text says feeding lowers every interharmonic in the band (damping, not emission)"
    for ph in "abc":
        d = pooled[pooled.phase == ph]
        i = d.ratio.idxmin()
        assert int(d.loc[i, "f_hz"]) == int(macros["MeasNotchHz"]), "text says the fingerprint minimum is at the measured notch"
        put(f"FingerMin{ph.upper()}", d.loc[i, "ratio"], "{:.2f}")
    put("FingerEdgeMax", pooled.ratio.max(), "{:.2f}")
    put("FingerSepMax", pooled.separation.max(), "{:.1f}")
    assert acc("LR", "IH-BANT") - acc("T1", "-") >= 0.05


def posthoc_numbers():
    """Post-hoc classifier checks after an independent audit (src/plant_state_posthoc.py); NOT pre-registered."""
    ph = pd.read_csv(RESULTS / "plant_state_posthoc.csv")
    g = ph.groupby(["check", "model", "set"]).bal_acc.mean()
    single = g.loc["single_phase"]
    put("PhSingleMin", single.min(), "{:.3f}"); put("PhSingleMax", single.max(), "{:.3f}")
    put("PhTemplate", g.loc[("template", "class-mean difference", "IH-BANT")], "{:.2f}")
    put("PhCentNoBand", g.loc[("day_median_centring", "LR", "BANTSIZ")], "{:.2f}")
    bs = ph[ph.check == "interval_bootstrap_95"].iloc[0]
    put("PhCILo", bs.lo, "{:.3f}"); put("PhCIHi", bs.hi, "{:.3f}")
    assert single.min() > 0.98, "text says one phase alone already reaches about 0.99"
    assert g.loc[("template", "class-mean difference", "IH-BANT")] < 0.85, "text says a fixed template stays far below the classifier"
    assert g.loc[("day_median_centring", "LR", "BANTSIZ")] > 0.9, "notes (oral): day-centring lets the no-band spectrum transfer (cut from the paper on 6 Oct for space)"
    assert bs.lo > 0.98, "text says the interval-bootstrap interval stays near 0.99"


def power_numbers():
    """Pre-registered power / inverter-count tests (preregistrations/INDEX.md, src/plant_power_ml.py)."""
    v = pd.read_csv(RESULTS / "plant_power_ml_verdict.csv").iloc[0]
    summ = pd.read_csv(RESULTS / "plant_power_ml_summary.csv").set_index(["analysis", "set", "model"])
    pred = pd.read_csv(RESULTS / "plant_power_ml_pred.csv")
    g2 = pred[(pred.analysis == "G2_delta")]
    put("PwMin", np.floor(g2.true.min()), "{:.0f}"); put("PwMax", np.ceil(g2.true.max()), "{:.0f}")
    put("PwBandRsq", v.G2_r2_IHBANT, "{:.2f}"); put("PwLowRsq", v.G2_r2_HDUSUK, "{:.2f}")
    put("PwTamGbRsq", summ.loc[("G2_delta", "TAM", "GBR"), "r2"], "{:.2f}")
    put("PwCount", v.K4_count_bal_acc, "{:.2f}"); put("PwNThree", int(v.n_F3))
    assert bool(v.K1_band_no_power) and not bool(v.K2_power_in_emission), "text: band says nothing about power; low-harmonic expectation failed"
    assert v.K4_count_bal_acc < 0.80, "text: count below the pre-set 0.80"
    put("PwCountThr", 0.80, "{:.2f}")  # pre-set threshold, preregistrations/INDEX.md (K4)


def physics_posthoc_numbers(c):
    """Post hoc variants prompted by an internal audit: NOT pre-registered."""
    from scipy.interpolate import CubicSpline
    sel = c.ih
    R_CONST = 7.3                                           # the audit's constant, inside the fitted series R range
    put("PhResOhm", R_CONST, "{:.1f}")
    assert float(macros["YRmin"]) <= R_CONST <= float(macros["YRmax"]), "text: 7.3 Ohm lies in the fitted R range"
    rres = sw.ratio_prediction(c.Zi, np.full_like(c.Ym, 1 / R_CONST), c.Yc)
    s = an.score(rres[:, 0], c.kit, sel)
    put("PhResCorr", s["corr"], "{:.2f}"); put("PhResMed", s["med_abs_err"], "{:.3f}")
    assert s["corr"] >= float(macros["PredCorr"]), "text: a constant resistor predicts at least as well"
    Zs = np.stack([CubicSpline(c.fz[c.rel[:, p]], c.Zc[c.rel[:, p], p].real, bc_type="natural")(an.F_ALL)
                   + 1j * CubicSpline(c.fz[c.rel[:, p]], c.Zc[c.rel[:, p], p].imag, bc_type="natural")(an.F_ALL)
                   for p in range(3)], 1)
    ps = sw.ratio_prediction(Zs, c.Ym, c.Yc)[:, 0]
    put("PhSplineMinHz", int(an.F_ALL[sel][np.argmin(ps[sel])]))
    assert int(an.F_ALL[sel][np.argmin(ps[sel])]) != int(macros["MeasNotchHz"]), "text: a spline moves the minimum"


def extra_posthoc_numbers(c):
    """Post hoc checks prompted by an internal review: NOT pre-registered. Plan written and
    committed before computing (preregistrations/INDEX.md); code src/posthoc_checks.py."""
    ph = pd.read_csv(RESULTS / "posthoc_checks.csv")
    v = lambda chk, name: float(ph[(ph.check == chk) & (ph.name == name)].value.iloc[0])
    var = pd.read_csv(RESULTS / "posthoc_checks_variants.csv").set_index("variant")
    put("PowerThrW", 100)                                   # classification threshold of the 15 s power logs
    put("GuardS", 30)                                       # classifier labels: guard at every change of state
    # H1, H1b: OFF events sorted by the power logs like the ON events
    put("OffSameSample", int(v("H1", "off_same_sample")))
    assert v("H1", "off_events") == int(macros["NumOffEvents"]) and v("H1", "off_missing") == 0
    assert v("H1", "off_max_lag_s") <= 15, "text: the others stop one 15 s sample apart"
    for unit_m, unit_a in (("ohm", "deg"),):
        dm = abs(v("H1b", f"Z950a_same_{unit_m}") - v("H1b", f"Z950a_other_{unit_m}"))
        da = abs(v("H1b", f"Zang950a_same_{unit_a}") - v("H1b", f"Zang950a_other_{unit_a}"))
        assert dm < 2 * np.hypot(v("H1b", "Z950a_same_sd_ohm"), v("H1b", "Z950a_other_sd_ohm")), "text: same Z"
        assert da < 2 * np.hypot(v("H1b", "Zang950a_same_sd_deg"), v("H1b", "Zang950a_other_sd_deg")), "text: same Z"
    # H2: angle budget with an ON/OFF row
    assert round(v("H2", "U_pre_registered_deg")) == int(macros["ZangU"])
    put("ZangUOnOff", v("H2", "U_with_onoff_deg"), "{:.0f}")
    # H3: instrumental admittance
    y = {k: v("H3", f"Y950_{k}_mS") for k in ("ols", "iv1", "iv2")}
    assert max(abs(y["iv1"] / y["ols"] - 1), abs(y["iv2"] / y["ols"] - 1)) < 0.02, "text: IV within 2 % of OLS at 950 Hz"
    put("IvAgreePct", 2)
    put("YIvOneNineFifty", y["iv1"], "{:.0f}"); put("YIvTwoNineFifty", y["iv2"], "{:.0f}")
    assert round(y["ols"]) == int(macros["YOlsMag"]), "the direct (OLS) |Y| at 950 Hz is the budget's raw OLS value"
    put("YOlsAng", v("H3", "Y950_ols_deg"), "{:.0f}")           # angle of the direct value (text IV-A since 16 Nov 2026)
    y9 = {k: v("H3", f"Y975_{k}_mS") for k in ("ols", "iv1", "iv2")}
    assert y9["iv1"] > 1.2 * y9["ols"] and y9["iv2"] > 1.2 * y9["iv1"], "text: the instrumental estimates scatter at 975 Hz"
    put("YOlsNineSevenFive", y9["ols"], "{:.0f}")
    put("YIvOneNineSevenFive", y9["iv1"], "{:.0f}"); put("YIvTwoNineSevenFive", y9["iv2"], "{:.0f}")
    iv = var.loc[[k for k in var.index if k.startswith("instrumental")]]
    assert (iv.notch_hz == int(macros["MeasNotchHz"])).all() and (iv.r2_log < float(macros["PredRsq"])).all(), \
        "text: the instrumental variants keep the minimum but fit worse"
    # H4: spread of the measured ratio (to read R^2)
    put("KitLogSd", v("H4", "log_ratio_sd"), "{:.2f}")
    put("KitBandMin", v("H4", "ratio_min"), "{:.2f}"); put("KitBandMax", v("H4", "ratio_max"), "{:.2f}")
    assert macros["KitNineTwentyFive"] == macros["RNotchMeas"], "text: 925 and 975 Hz both read 0.66"
    # H5: scores of the existing post hoc variants
    r = var.loc["constant 7.3 Ohm instead of the admittance model"]
    put("PhResRsq", r.r2_log, "{:.2f}"); put("PhResNotch", r.r975, "{:.2f}")
    assert r.r975 < float(macros["RNotchPred"]) and r.r2_log > float(macros["PredRsq"]), "text: fits the band better, deeper notch"
    sp = var.loc["spline instead of linear interpolation of Z"]
    assert int(sp.notch_hz) == int(macros["PhSplineMinHz"])
    put("PhSplineZLin", v("H5", "Z1075_linear_ohm"), "{:.2f}"); put("PhSplineZSpl", v("H5", "Z1075_spline_ohm"), "{:.2f}")
    put("PhSplineDr", abs(v("H5", "r975_spline") - v("H5", "r975_linear")), "{:.3f}")
    assert 21 % 3 == 0, "1050 Hz (h = 21) is triplen, so the spline has no point between 1000 and 1100 Hz"
    # H6, H6b: background fluctuations in the step least squares
    put("StepNoiseOdd", np.ceil(100 * v("H6", "noise_share_max_odd_reliable")), "{:.0f}")     # "below X %"
    put("StepNoiseEvenMin", 100 * v("H6", "noise_share_min_even_reliable"), "{:.0f}")
    put("StepNoiseEvenMax", 100 * v("H6", "noise_share_max_even_reliable"), "{:.0f}")
    assert abs(v("H6b", "Z950a_corr_ohm") / v("H6b", "Z950a_main_ohm") - 1) < 0.005, "text: Z(950 Hz) unchanged"
    put("ZcorrUpPct", 100 * (v("H6b", "Z1000a_corr_ohm") / v("H6b", "Z1000a_main_ohm") - 1), "{:.0f}")
    assert all(v("H6b", f"peak_hz_{p}_corr") == 1000 for p in "abc"), "text: corrected |Z| largest at 1000 Hz"
    pk = [v("H6b", f"peak_ohm_{p}_corr") for p in "abc"]
    put("ZcorrPeakMin", min(pk), "{:.2f}"); put("ZcorrPeakMax", max(pk), "{:.2f}")
    assert round(v("H6b", "crossing_hz_a_corr"), -1) == float(macros["ZzeroCrossHz"]), "text: crossing unchanged"
    m = var.loc["moment-corrected step least squares / model"]
    put("CorrNotchHz", int(m.notch_hz)); put("CorrRNotch", m.r975, "{:.2f}")
    put("CorrRsq", m.r2_log, "{:.2f}"); put("CorrMed", m.med_abs_err, "{:.3f}")
    assert int(m.notch_hz) != int(macros["MeasNotchHz"]), "text: the correction moves the predicted minimum"
    # H7: sub-LSB currents
    put("SubLsbCodesMin", int(v("H7", "open_codes_min")))
    med = [v("H7", f"{st}_res_median") for st in ("open", "zero_power", "feeding")]
    put("SubLsbResLo", min(med), "{:.1f}"); put("SubLsbResHi", max(med), "{:.1f}")
    put("QuantRms", 1 / np.sqrt(12), "{:.2f}")
    assert min(med) > 1 / np.sqrt(12), "text: more scatter than quantization alone"
    # H8: interval of the capacitor angle
    put("CapAngEdge", v("H8", "max_dev_interval_edge_deg"), "{:.1f}")
    assert round(v("H8", "max_dev_point_deg"), 1) == float(macros["PhaseBoundDeg"])
    # H9: paired hour bootstrap of the difference
    put("PairedSd", v("H9", "r975_sd_diff_paired"), "{:.3f}")
    assert round(v("H9", "r975_sd_diff_paired"), 3) == round(v("H9", "r975_sd_diff_unpaired"), 3), "text: the same 0.013"
    assert round(v("H9", "r975_En_paired_without_model_rows"), 1) == float(macros["EnNotchNoModel"])


def uncertainty_numbers():
    """Pre-registered uncertainty analysis (preregistrations/INDEX.md,
    src/uncertainty_budget.py): A1 hour-bootstrap 95 % intervals, A2 budget (Table II), E_n."""
    ci = pd.read_csv(RESULTS / "uncertainty_ci.csv")
    bud = pd.read_csv(RESULTS / "uncertainty_budget.csv")
    val = pd.read_csv(RESULTS / "uncertainty_validation.csv").set_index("quantity")
    ex = pd.read_csv(RESULTS / "uncertainty_extra.csv").set_index("quantity").value
    hann = pd.read_csv(RESULTS / "uncertainty_hann.csv").set_index("metric")
    g = lambda q, s="pred": ci[(ci.quantity == q) & (ci.source == s)].iloc[0]
    z, za, y, r, rm = g("Zmag_a"), g("Zang_a"), g("Ymag_a"), g("r975"), g("r975", "kit")
    assert abs(z.estimate - float(macros["ZnineFiftyA"])) < 0.006, "budget chain differs from the main analysis"
    assert abs(r.estimate - float(macros["RatioNowNotch"])) < 0.006
    put("LsbV", ex["lsb_V"], "{:.3f}"); put("LsbA", ex["lsb_A"], "{:.2f}")
    put("UncResamples", int(ex["n_resamples"]))
    put("ZCILo", z.lo, "{:.2f}"); put("ZCIHi", z.hi, "{:.2f}")
    put("ZangNineFifty", za.estimate, "{:.0f}"); put("ZangCILo", za.lo, "{:.0f}"); put("ZangCIHi", za.hi, "{:.0f}")
    put("YNineFifty", y.estimate, "{:.0f}"); put("YCILo", y.lo, "{:.0f}"); put("YCIHi", y.hi, "{:.0f}")
    put("RNotchPred", r.estimate, "{:.2f}"); put("RNotchCILo", r.lo, "{:.2f}"); put("RNotchCIHi", r.hi, "{:.2f}")
    put("RNotchMeas", rm.estimate, "{:.2f}"); put("RNotchMeasLo", rm.lo, "{:.2f}"); put("RNotchMeasHi", rm.hi, "{:.2f}")
    put("RNotchU", val.loc["r975", "U_pred"], "{:.3f}"); put("RNotchMeasU", val.loc["r975", "U_meas"], "{:.3f}")
    put("RBandU", val.loc["rband", "U_pred"], "{:.2f}")
    ya = g("Yang_a")
    put("YangNineFifty", ya.estimate, "{:.0f}"); put("YangCILo", ya.lo, "{:.0f}"); put("YangCIHi", ya.hi, "{:.0f}")
    for ph in "BC":
        zb, yb, ab = g(f"Zmag_{ph.lower()}"), g(f"Ymag_{ph.lower()}"), g(f"Yang_{ph.lower()}")
        put(f"Zmag{ph}", zb.estimate, "{:.2f}"); put(f"ZCILo{ph}", zb.lo, "{:.2f}"); put(f"ZCIHi{ph}", zb.hi, "{:.2f}")
        put(f"Ymag{ph}", yb.estimate, "{:.0f}"); put(f"YCILo{ph}", yb.lo, "{:.0f}"); put(f"YCIHi{ph}", yb.hi, "{:.0f}")
        put(f"Yang{ph}", ab.estimate, "{:.0f}")
        za_ = g(f"Zang_{ph.lower()}")
        put(f"Zang{ph}", za_.estimate, "{:.0f}"); put(f"ZangCILo{ph}", za_.lo, "{:.0f}"); put(f"ZangCIHi{ph}", za_.hi, "{:.0f}")
    # post hoc, descriptive (preregistrations/INDEX.md): spread of the per-phase |Z| at 950 Hz
    zs = [g(f"Zmag_{p}") for p in "abc"]
    zmax, zmin = max(x.estimate for x in zs), min(x.estimate for x in zs)
    put("ZPhaseSpreadPct", 100 * (zmax / zmin - 1), "{:.0f}")
    assert 100 * (zmax / zmin - 1) > 2 * float(macros["PasCSpreadPct"]), \
        "text: channel gain (spread of the pre-control capacitance) does not explain the phase spread of |Z|"
    assert zmax - zmin > 5 * max(x.hi - x.lo for x in zs) / 2, "text: the phases differ far more than their intervals"
    # "the statistical intervals of the angle reach at most X deg": X rounded UP, so the sentence stays true
    put("YangCIHiMax", int(np.ceil(max(g(f"Yang_{p}").hi for p in "abc"))))
    rb, rbm = g("rband"), g("rband", "kit")
    put("RBandCILo", rb.lo, "{:.2f}"); put("RBandCIHi", rb.hi, "{:.2f}")
    put("RBandMeasLo", rbm.lo, "{:.2f}"); put("RBandMeasHi", rbm.hi, "{:.2f}")
    assert rm.lo > r.lo and rm.lo < r.hi, "text: the statistical intervals at the notch only just overlap"
    # the E_n test is weak: the measured value lies between the branch-model and raw-OLS predictions
    ols_pred = lambda q: float(bud[(bud.quantity == q) & (bud.row == "model: admittance")].note.iloc[0].split()[-1])
    put("ROlsNotch", ols_pred("r975"), "{:.2f}")
    for q, meas in [("r975", rm.estimate), ("rband", g("rband", "kit").estimate)]:
        assert min(g(q).estimate, ols_pred(q)) < meas < max(g(q).estimate, ols_pred(q)), "text: measured value between the two admittance models"
    pb = pd.read_csv(RESULTS / "prediction_band.csv").set_index("f_hz")
    put("KitNineTwentyFive", pb.loc[925, "kit_a"], "{:.2f}")
    assert pb.loc[925, "kit_lo"] < pb.loc[975, "kit_hi"] and pb.loc[975, "kit_lo"] < pb.loc[925, "kit_hi"], \
        "text: measured 925 and 975 Hz equal within their intervals"
    put("HannRsq", hann.loc["r2_log", "hann"], "{:.2f}"); put("HannNZ", int(hann.loc["n_Z_harmonics_a", "hann"]))
    put("RectNZ", int(hann.loc["n_Z_harmonics_a", "rect"]))
    put("EnNotch", val.loc["r975", "En"], "{:.2f}"); put("EnBand", val.loc["rband", "En"], "{:.2f}")
    put("PhaseBoundDeg", ex["phase_bound_deg"], "{:.1f}")
    for q, name in [("Zmag_a", "Hann"), ("r975", "HannR")]:
        put(f"{name}Rect", hann.loc[q, "rect"], "{:.2f}"); put(f"{name}Val", hann.loc[q, "hann"], "{:.2f}")
    put("HannCorr", hann.loc["corr", "hann"], "{:.2f}"); put("HannNotchHz", int(hann.loc["notch_hz", "hann"]))
    put("HannSteps", int(hann.loc["n_steps", "hann"]))
    comb = bud[bud.row == "combined"].set_index("quantity").u
    put("ZUrelPct", 100 * 2 * comb["Zmag_a"] / z.estimate, "{:.0f}")
    put("YUrelPct", 100 * 2 * comb["Ymag_a"] / y.estimate, "{:.0f}")
    put("ZangU", 2 * comb["Zang_a"], "{:.0f}")
    assert abs(float(macros["OffAng"]) - float(macros["OnAng"])) > 2 * comb["Zang_a"], \
        "text: the ON/OFF angle spread exceeds the angle budget"
    gain = bud[(bud.row == "sensor gain") & (bud.quantity.isin(["r975", "rband"]))].u
    assert (gain < 1e-4).all(), "text: a 1 % sensor gain changes the predicted ratio by less than 1e-4"
    u = lambda q, row: float(bud[(bud.quantity == q) & (bud.row == row)].u.iloc[0])
    added = bud[bud.added]
    for q, top in [("r975", "model: admittance"), ("rband", "model: admittance"),
                   ("Ymag_a", "model: admittance")]:
        assert added[added.quantity == q].sort_values("u").row.iloc[-1] == top, f"text: largest term of {q} is {top}"
    top2 = set(added[added.quantity == "Zmag_a"].sort_values("u").row.iloc[-2:])
    assert top2 == {"statistical", "method (ON vs OFF steps)"}, "text: statistical and ON/OFF terms dominate |Z|"
    assert abs(u("Zmag_a", "statistical") / u("Zmag_a", "method (ON vs OFF steps)") - 1) < 0.1, "text: about equal"
    put("ZStatU", 1000 * u("Zmag_a", "statistical"), "{:.0f}"); put("ZMethodU", 1000 * u("Zmag_a", "method (ON vs OFF steps)"), "{:.0f}")
    note = bud[(bud.quantity == "Ymag_a") & (bud.row == "model: admittance")].note.iloc[0]
    put("YOlsMag", float(note.split()[2]), "{:.0f}")
    ph = bud[(bud.quantity == "r975") & (bud.row == "channel phase")]
    assert float(ph.half_width.iloc[0]) < 1e-3, "text: the phase bound changes r975 by less than 0.001"
    delay = float(ph.note.iloc[0].split("10 us delay:")[1])
    put("DelayR", abs(delay), "{:.3f}")
    assert u("Zmag_a", "quantization") / z.estimate < 1e-3, "Table I: quantization below 0.1 % of |Z|"
    assert abs(hann.loc["Zmag_a", "hann"] / hann.loc["Zmag_a", "rect"] - 1) < 1e-3, "text: Hann changes |Z| by < 0.1 %"
    assert int(hann.loc["notch_hz", "hann"]) == int(macros["MeasNotchHz"]), "text: Hann keeps the notch"
    # post hoc (not pre-registered): E_n without the two model-choice terms of the prediction
    for q, name in [("r975", "EnNotchNoModel")]:
        u_nm = np.sqrt(comb[q] ** 2 - u(q, "model: admittance") ** 2 - u(q, "model: interpolation") ** 2)
        en_nm = abs(val.loc[q, "diff"]) / np.hypot(2 * u_nm, val.loc[q, "U_meas"])
        put(name, en_nm, "{:.1f}")
    assert val.loc["r975", "En"] <= 1 and val.loc["rband", "En"] <= 1, "text: prediction and measurement agree (E_n <= 1)"
    assert en_nm > 1, "text: without the model terms the notch values disagree"

    # Table II: budget, phase a (u in the units of the column header)
    cols = [("Zmag_a", 1000, r"$|Z|$ (m$\Omega$)"), ("Ymag_a", 1, r"$|Y|$ (mS)"),
            ("r975", 1000, r"$r_{975}$"), ("rband", 1000, r"$r_\mathrm{band}$")]
    fmt = lambda v: "--" if v is None or not np.isfinite(v) else (f"{v:.1f}" if abs(v) < 10 else f"{v:.0f}")
    est = {"Zmag_a": z.estimate, "Ymag_a": y.estimate, "r975": r.estimate, "rband": g("rband").estimate}
    labels = [("statistical", f"Statistical, {macros['NumHours']} hours (A)"),
              ("quantization", "ADC quantization (in A)"),
              ("channel phase", "Channel phase (B)"), ("window", "Window, Hann (B)"),
              ("method (ON vs OFF steps)", "ON vs OFF steps (B)"), ("model: interpolation", "Interpolation of $Z$ (B)"),
              ("model: admittance", "Admittance model (B)"), ("sensor gain", r"Sensor gain, 1\,\% (B)")]
    body = [r"\rowcolor{tblband}" + " & ".join([r"\textbf{Estimate}"] + [rf"\textbf{{{fmt(est[q] * s)}}}" for q, s, _ in cols]) + r"\\", r"\midrule"]
    for key, lab in labels:
        cells = []
        for q, s, _ in cols:
            m = bud[(bud.quantity == q) & (bud.row == key)]
            if m.empty:
                cells.append("--")
            elif key == "sensor gain" and q in ("Zmag_a", "Ymag_a"):
                cells.append(r"1:1$^\ast$")
            else:
                v = fmt(float(m.u.iloc[0]) * s)
                cells.append(f"({v})" if key == "quantization" else v)
        body.append(" & ".join([lab] + cells) + r"\\")
    body += [r"\midrule",
             " & ".join(["Combined $u_c$"] + [fmt(comb[q] * s) for q, s, _ in cols]) + r"\\",
             r"\rowcolor{tblhi}" + " & ".join([r"\textbf{Expanded $U$ ($k=2$)}"] + [rf"\textbf{{{fmt(2 * comb[q] * s)}}}" for q, s, _ in cols]) + r"\\"]
    tab = "\n".join([
        "% generated by src/paper_numbers.py from results/uncertainty_budget.csv -- do not edit",
        r"\begin{table}[t]",
        r"\caption{Uncertainty budget, phase a: standard uncertainties $u$ of $|Z|$ and $|Y|$ at 950\,Hz and of the predicted ratio}",
        r"\label{tab:budget}",
        r"\centering",
        r"\footnotesize\setlength{\tabcolsep}{6pt}\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}\setlength{\extrarowheight}{1.6pt}\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabularx}{\columnwidth}{@{}Xrrrr@{}}",
        r"\toprule",
        r"\rowcolor{tblhead}" + " & ".join([r"\textbf{Source (type)}"] + [rf"\textbf{{{h}}}" for _, _, h in cols]) + r"\\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabularx}",
        r"\par\vspace{3pt}\noindent\parbox{\columnwidth}{\footnotesize Ratios in $10^{-3}$; $r_\mathrm{band}$: median "
        r"over 700--1250\,Hz. ( ): included in Type~A. $^\ast$1:1; sensor accuracy unpublished, not in $u_c$. "
        r"$u_c$ from unrounded terms.}",
        r"\end{table}",
    ])
    (PAPER / "tab_budget.tex").write_text(tab + "\n", encoding="utf-8")
    return bud, val, hann


def gp_numbers():
    """Pre-registered physics-structured Gaussian process (preregistrations/INDEX.md): negative result."""
    v = pd.read_csv(RESULTS / "gp_variants.csv").set_index("variant")
    g = v.loc["GP Z / GP Y (main candidate)"]
    base = v.loc["linear Z / RLC Y (paper chain)"]
    assert g["corr"] < base["corr"] and int(g.notch_min_hz) != int(macros["MeasNotchHz"]), "text says the GP did worse and missed the notch"
    assert g.r2_log < base.r2_log, "text says the pre-registered GP fits worse (R2) than the direct chain"
    put("GPCorr", g["corr"], "{:.2f}"); put("GPRsq", g.r2_log, "{:.2f}"); put("GPNotchHz", int(g.notch_min_hz))
    put("GPMedErr", g.median_abs_err, "{:.2f}")


def n_test_numbers():
    """N test (pre-registered, preregistrations/INDEX.md; src/n_test.py)."""
    t = pd.read_csv(RESULTS / "n_test.csv").set_index("row")
    p = t.loc["primary"]
    assert p.verdict == "consistent_not_decisive" and p.ci_lo <= 4 <= p.ci_hi, \
        "text says the isolated steps are consistent with N = 4 but, by the rule, not decisive"
    assert not p.at_boundary and p.boot_at_boundary == 0
    put("NtestN", p.N_hat, "{:.1f}")
    put("NtestLo", p.ci_lo, "{:.1f}"); put("NtestHi", p.ci_hi, "{:.1f}")
    s1 = t.loc["S1_all128"]
    assert s1.ci_lo <= 4 <= s1.ci_hi, "text says the 128-step variant is also consistent with N = 4"
    put("NtestAllN", s1.N_hat, "{:.1f}")
    put("NtestAllLo", s1.ci_lo, "{:.1f}"); put("NtestAllHi", s1.ci_hi, "{:.1f}")
    za = t.loc["Z950_a"]
    put("NtestZisoA", za.Z_iso_ohm, "{:.2f}")
    put("NtestZisoLo", za.ci_lo, "{:.2f}"); put("NtestZisoHi", za.ci_hi, "{:.2f}")
    assert za.ci_lo <= za.Z_paper_ohm <= za.ci_hi, "text says Z_iso(950, a) agrees with the paper's Z"


def source_frame_numbers(c):
    """Source-frame check (pre-registered, preregistrations/INDEX.md;
    src/source_frame.py). By its rule P2 the main chain uses the source frame for every step."""
    s = pd.read_csv(RESULTS / "source_frame.csv", index_col=0)["value"]
    assert s.P1 == "explains most" and s.P2 == "source frame", "text says the frame explains most of the ON/OFF difference"
    assert sw.STEP_Z1 is not None, "main chain must use the source frame (P2)"
    k = list(an.HARM).index(19)
    assert abs(abs(c.Zc[k, 0]) - float(s.Z950a_all_src)) < 1e-6, "main chain Z(950, a) = source-frame result"
    put("ZVoneMag", float(s.Z950a_all_V1), "{:.2f}"); put("ZVoneAng", float(s.Zang950a_all_V1), "{:.0f}")
    put("OnZVone", float(s.Z950a_ON0_V1), "{:.2f}"); put("OnAngVone", float(s.Zang950a_ON0_V1), "{:.0f}")
    put("OffZVone", float(s.Z950a_OFF_V1), "{:.2f}"); put("OffAngVone", float(s.Zang950a_OFF_V1), "{:.0f}")
    put("SrcExplainedPct", 100 * float(s.f_explained), "{:.0f}")
    # S2 (pre-registered secondary, in the paper since 16 Nov 2026): median |Z_OFF - Z_ON0| / |Z_all| over the
    # reliable harmonics and phases, against the same quantity at 950 Hz in phase a
    s2, d950 = float(s.S2_median_src), float(s.D_src) / float(s.Z950a_all_src)
    assert s2 > d950, "text: the ON/OFF difference is larger away from 950 Hz, phase a"
    put("SrcOnOffMedPct", 100 * s2, "{:.0f}"); put("SrcOnOffNineFiftyPct", 100 * d950, "{:.0f}")
    put("SrcJumpDeg", -float(s.S1_median_meas_deg), "{:.2f}")
    put("SrcJumpModelDeg", -float(s.S1_median_model_deg), "{:.2f}")
    put("SrcLuH", 1e6 * float(s.Z1_a_ohm.split("+")[1].rstrip("j")) / (2 * np.pi * 50), "{:.0f}")
    import source_frame as sf                                    # "Z_1 ... iterated N times from the measured frame"
    assert sf.FIT_H == (5, 7) and bool(s.Z1_converged), "text: Z_1 from 250 and 350 Hz, converged"
    put("SrcIter", sf.N_ITER)


def sensitivity_numbers(c):
    """First-order sensitivity of the predicted ratio: d ln r = -Re{T (eps_Z + eps_Y)}, T = ZNY / (1 + ZNY)
    (complementary sensitivity of the minor loop of Sun 2011; notes/Teori_Yedek_2026-10-05.md, theme A).
    Descriptive property of the reported Z and Y, not a test."""
    x = c.Zi * sw.N_INV * c.Ym
    T = np.abs(x / (1 + x))
    assert T.max() < 1, "text: |T| < 1, errors of ZNY reach the ratio attenuated"
    put("TMax", np.ceil(100 * T.max()) / 100, "{:.2f}")


def kit_reference_numbers():
    """Comparison with KIT's injection measurement at the same point (src/kit_reference.py). Rules written
    and committed before any KIT value was seen: preregistrations/INDEX.md,
    ..._Ek2_2026-10-29.md and KIT_Empedans_Okuma_Notu_2026-10-29.md. Text: Section IV-D ("Injection
    reference"), abstract, Limitations, Conclusion and Fig. 1. Rows marked post hoc there are post hoc here."""
    import kit_reference as kr
    s = pd.read_csv(RESULTS / "kit_reference_summary.csv", dtype=str).set_index("name")
    num = lambda k: float(s.loc[k, "value"])
    verdict = lambda k: str(s.loc[k, "verdict"])
    word = lambda k: str(s.loc[k, "value"])            # S1/S3 store their reading as the value
    # date: our recordings 20-21 Sep 2024, the injection measurement in the first PV-off window
    t_kit = kr.read_windows(kr.RAW / "Data_Impedance_PVOffTimes.txt")[0][0]
    months = (t_kit.date() - pd.Timestamp("2024-09-21").date()).days / 30.44
    assert round(months) == 3, "text: three months later"
    put("KitMonths", {3: "three"}[round(months)])
    put("KitDate", t_kit.strftime("%-d %B %Y") if sys.platform != "win32" else t_kit.strftime("%#d %B %Y"))
    # P1 (primary): 950 Hz, phase a, plant off
    za, zk = num("P1_Z950_ours_ohm"), num("P1_Z950_kit_ohm")
    assert abs(za - float(macros["ZnineFiftyA"])) < 0.006, "P1 used the main chain's Z(950, a)"
    put("KitZoffA", zk, "{:.2f}"); put("KitAngOffA", num("P1_Z950_kit_deg"), "{:.0f}")
    put("KitEn", num("P1_En"), "{:.1f}")
    assert num("P1_En") > 1 and zk < za, "text: the injection |Z| is lower and disagrees (P1)"
    # descriptive: the scatter of the
    # injection readings at 950 Hz, phase a, plant off; not part of E_n (the pre-set rule uses our U only)
    put("KitNoff", int(num("n_off_measurements_a"))); put("KitSdPct", 100 * num("P1_Z950_kit_sd_ohm") / zk, "{:.0f}")
    # P3 (primary of the 14 Oct addendum, 2050-4850 Hz, outside this paper's band): in the paper since 16 Nov 2026
    assert verdict("P3_share_En_le_1") == "inconsistent" and num("P3_n_compared") >= 10, \
        "text: the pre-registered 2-5 kHz comparison also disagrees"
    put("KitPThreeN", int(num("P3_n_compared"))); put("KitPThreeRatio", num("P3_median_ratio_ours_over_kit"), "{:.2f}")
    # P2 (primary): peak within its rule, angle crossing outside it -> overall inconsistent
    pk, cx = num("P2_peak_hz_kit"), num("P2_crossing_hz_kit")
    put("KitPeakHz", pk, "{:.0f}"); put("KitCrossHz", round(cx, -1), "{:.0f}")
    assert 800 <= pk <= 1000 and not 980 <= cx <= 1180, "text: peak within the rule, crossing outside"
    assert verdict("P1P2_overall") == "inconsistent", "text: by the pre-set rule the two disagree"
    # post hoc: all three phases at 950 Hz
    zk3 = [num(f"D_phase_{p}_Z950_kit_ohm") for p in "abc"]
    zo3 = [num(f"D_phase_{p}_Z950_ours_ohm") for p in "abc"]
    dang = [num(f"D_phase_{p}_Z950_ours_deg") - num(f"D_phase_{p}_Z950_kit_deg") for p in "abc"]
    put("KitPhMin", min(zk3), "{:.2f}"); put("KitPhMax", max(zk3), "{:.2f}")
    assert max(zk3) / min(zk3) < 1.1, "text: the injection's three phases agree"
    dev_bc = max(abs(zo3[i] / zk3[i] - 1) for i in (1, 2))
    put("KitBCDevPct", np.ceil(100 * dev_bc), "{:.0f}")
    assert dev_bc < 0.1 and abs(zo3[0] / zk3[0] - 1) > 0.3, "text: phases b and c close in magnitude, a not"
    put("KitAngDiffMin", min(dang), "{:.0f}"); put("KitAngDiffMax", max(dang), "{:.0f}")
    assert min(dang) > 15, "text: our angle is larger in every phase"
    # S3: drop of the injection impedance when the plant is on, against our predicted ratio
    t = pd.read_csv(RESULTS / "kit_reference.csv")
    h = t[(t.f_hz >= 700) & (t.f_hz <= 1250)]
    d = (h.Zon_kit_ohm / h.Zoff_kit_ohm).to_numpy()
    put("KitDropPct", 100 * (1 - d.min()), "{:.0f}"); put("KitDropHz", h.f_hz.to_numpy()[d.argmin()], "{:.0f}")
    assert int(num("S3_min_hz_kit")) == int(h.f_hz.to_numpy()[d.argmin()])
    c3 = num("S3_corr_log")
    put("KitSThreeCorr", c3, "{:.3f}")
    put("KitSThreeThr", 0.8, "{:.1f}")                  # threshold of the 29 Oct pre-registration (S3)
    assert 0.75 < c3 < 0.8 and word("S3_reading") == "inconsistent", "text: just below the pre-set 0.8"
    # S1: the injection Z with our admittance in the ratio formula, against the measured on/off ratio
    put("KitSOneRsq", num("S1_all_R2"), "{:.2f}"); put("KitSOneCorr", num("S1_all_corr"), "{:.2f}")
    put("KitSOneNotchHz", num("S1_all_min_hz"), "{:.0f}")
    assert word("S1_reading") == "holds" and num("S1_all_R2") > float(macros["PredRsq"]), \
        "text: pre-set reading met, higher R2 than with our own Z"
    assert num("S1_all_corr") < float(macros["PredCorr"]), "text: but a lower correlation than our own Z"
    assert int(num("S1_all_min_hz")) == int(macros["PredNotchHz"]) == int(macros["MeasNotchHz"]), \
        "text: the same minimum"
    # S2: the injection angle at 1150 Hz; pre-written reading for -45..45 deg: our 1150 Hz angle may be wrong
    a2 = num("S2_angle1150_kit_deg")
    put("KitAngElevenFifty", a2, "{:.0f}")
    assert -45 < a2 < 0 and verdict("S2_angle1150_kit_deg") == "our 1150 Hz angle may be wrong", \
        "text: the injection angle at 1150 Hz is far less capacitive than ours"


def plain_text_checks():
    """Qualitative sentences of the plain-language rewrite (25 Nov 2026) that replaced numbers."""
    f = lambda k: float(macros[k])
    assert f("RatioPzeroHourMax") - f("RatioPzeroHourMin") < 0.1 and f("RatioOffHourMax") - f("RatioOffHourMin") < 0.1, \
        "text: neither drop changes much from hour to hour"
    assert f("EnBand") <= 1, "text: the band median agrees as well"
    assert f("KitCrossHz") < f("ZzeroCrossHz"), "text: the injection angle crosses zero earlier than ours"
    assert f("MeasYShape") < 1.5 and f("MeasZShape") > 3, "text: |Y| hardly changes while |Z| grows"
    assert f("GPRsq") < f("PredRsq"), "text: the GP fits worse"
    assert abs(f("BaseAFitRsq") - f("BaseBFitRsq")) < 0.15, "text: both explanations fit about equally well"
    assert f("PasRatioMin") > 1, "text: the capacitor alone would amplify"
    assert f("YangMax") < 30, "text: admittance at small angles"
    assert abs(f("PasAngMin") - 90) <= 10 and abs(f("PasAngMax") - 90) <= 10, "text: capacitor angles near 90 deg"
    assert f("PasGmax") < f("CtrlGmin"), "text: no measurable conductance before control, conductance after"
    assert macros["NumOffEvents"] == macros["NumOnEvents"], "text: as many OFF events as ON events"
    assert f("SrcOnOffMedPct") > f("SrcOnOffNineFiftyPct"), "Table III: ON/OFF difference larger elsewhere"
    assert f("MLAccThr") < 0.85 and f("MLAccTHD") < 0.85 < f("MLAccPrimary"), "text: far above simple thresholds"
    assert f("MLAccGBNoBand") < 0.6, "text: gradient boosting fails without the band"
    assert f("KitSOneRsq") > f("PredRsq") and f("KitSOneCorr") < f("PredCorr"), \
        "text: injection Z gives a higher R2 but a lower correlation than ours"


def main():
    c = an.compute(verbose=False)
    source_frame_numbers(c)
    sensitivity_numbers(c)
    n_test_numbers()
    passive_numbers(c)
    site_numbers()
    sun_numbers()
    step_split_numbers(c)
    switching_numbers()
    impedance_numbers(c)
    prediction_numbers(c)
    zero_sequence_numbers()
    band_numbers()
    robustness_table(c)
    baseline_numbers()
    plant_state_numbers()
    gp_numbers()
    posthoc_numbers()
    power_numbers()
    physics_posthoc_numbers(c)
    uncertainty_numbers()
    extra_posthoc_numbers(c)
    kit_reference_numbers()
    plain_text_checks()
    lines = ["% generated by src/paper_numbers.py from results/ -- do not edit, rerun the script"]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for k, v in macros.items():
        print(f"  {k:22s} {v}")
    print(f"wrote {PAPER / 'numbers.tex'} ({len(macros)} numbers) and {PAPER / 'tab_robustness.tex'}")


if __name__ == "__main__":
    main()
