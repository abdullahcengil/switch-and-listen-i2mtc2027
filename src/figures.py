"""Paper figures (IEEE single column, 3.5 in). Run after analysis_switching.py and analysis_notch.py.

fig0_model         circuit of the model: grid V_s behind Z, busbar, relay, N inverters E || Y
fig1_relay_close   event-aligned 950 Hz voltage and inverter output around the relay closing
                   (whole-plant ON events: all four inverters started together)
fig2_power         950 Hz ratio vs inverter power: P~0, full power (whole-plant ON events), OFF step
fig3_z_y           grid impedance (switching steps) and inverter admittance (regression + model)
fig4_prediction    predicted vs measured V_on/V_off ratio, 500-1500 Hz, with the 90 % bootstrap
                   band of the prediction and the 90 % interval of the measurement
                   (run prediction_band.py first)
fig5_ml            voltage-only plant-state classifier: held-out-day balanced accuracy per model
                   (results/plant_state_ml_summary.csv) and the FEED/OFF interharmonic fingerprint
                   (results/plant_state_fingerprint.csv) next to the physics prediction
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_notch as an  # noqa: E402
import switching as sw  # noqa: E402

OUT = sw.ROOT / "figures"
RESULTS = sw.ROOT / "results"
# first three validated categorical slots (all-pairs safe) + line style / marker as second encoding
PHASE = {"a": dict(color="#2a78d6", ls="-", marker="o"),
         "b": dict(color="#eb6834", ls="--", marker="s"),
         "c": dict(color="#1baf7a", ls=":", marker="^")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
W1 = 3.5

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8, "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def fig_model():
    """Circuit of the model (1): grid source V_s behind Z, busbar voltage V, relay, N inverters E || Y."""
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
    GRID, INV = PHASE["a"]["color"], PHASE["b"]["color"]
    fig, ax = plt.subplots(figsize=(W1, 1.75))
    ax.set_xlim(-0.15, 10.55); ax.set_ylim(-0.62, 4.02); ax.set_aspect("equal"); ax.axis("off")
    top, bot = 2.85, 0.78
    mid = 0.5 * (top + bot)
    wire = dict(color=INK, lw=1.05, solid_capstyle="round", zorder=2)

    def line(x, y, **kw):
        ax.plot(x, y, **{**wire, **kw})

    # Symmetric domain cards (exact same 3.70 x 2.96 box on left and right)
    ax.add_patch(FancyBboxPatch((0.05, 0.44), 3.70, 2.96, boxstyle="round,pad=0.05,rounding_size=0.18",
                                fc="#EEF4FC", ec="#94BCEB", lw=0.85, ls="--", zorder=0))
    ax.add_patch(FancyBboxPatch((6.65, 0.44), 3.70, 2.96, boxstyle="round,pad=0.05,rounding_size=0.18",
                                fc="#FDF4EE", ec="#EDAA8E", lw=0.85, ls="--", zorder=0))

    # Top titles (aligned on exact same baseline y = 3.68)
    ax.text(1.90, 3.68, "Grid", ha="center", va="bottom", color=GRID, fontsize=7.5, weight="bold")
    ax.text(4.45, 3.68, "busbar, $V$", ha="center", va="bottom", color=INK, fontsize=7.2)
    ax.text(8.50, 3.68, "$N = 4$ inverters", ha="center", va="bottom", color=INV, fontsize=7.5, weight="bold")

    # Main top and bottom conductors
    line([1.05, 1.05, 1.95], [mid + 0.42, top, top])
    line([1.05, 1.05, 9.65], [mid - 0.42, bot, bot])
    line([3.15, 5.35], [top, top])
    line([6.05, 9.65], [top, top])

    # Grid: smooth sine voltage source V_s + impedance Z
    ax.add_patch(Circle((1.05, mid), 0.42, fc="white", ec=GRID, lw=1.25, zorder=3))
    sx = np.linspace(-0.22, 0.22, 60)
    ax.plot(1.05 + sx, mid + 0.13 * np.sin(2 * np.pi * sx / 0.44), color=GRID, lw=1.1, zorder=4)
    ax.text(0.50, mid, "$V_s$", ha="right", va="center", color=GRID, fontsize=8)
    ax.add_patch(Rectangle((1.95, top - 0.24), 1.20, 0.48, fc="white", ec=GRID, lw=1.25, zorder=3))
    ax.text(2.55, top, "$Z$", ha="center", va="center", color=GRID, fontsize=8)

    # Center PCC busbar node (non-shorting dotted interface + crisp node dot)
    ax.plot([4.45, 4.45], [0.44, 3.44], color="#B0AEA8", lw=0.75, ls=":", zorder=1)
    ax.plot(4.45, top, "o", ms=3.4, color=INK, zorder=5)

    # Relay switch + plant current arrow (generator convention: into grid)
    line([5.35, 5.98], [top, top + 0.34], lw=1.15, zorder=4)
    ax.plot([5.35, 6.05], [top, top], "o", ms=3.0, mfc="white", mec=INK, mew=0.95, zorder=5)
    ax.text(5.70, top + 0.46, "relay", ha="center", va="bottom", fontsize=6.6, color=MUTED)
    ax.add_patch(FancyArrowPatch((5.85, top - 0.55), (4.62, top - 0.55), arrowstyle="-|>", mutation_scale=7.5,
                                 color=INV, lw=1.15, zorder=4))
    ax.text(5.24, top - 0.72, "$I_\\mathrm{pv} = N I_3$", ha="center", va="top", fontsize=6.8, color=INV)

    # PV plant: Norton emission NE || admittance NY
    line([7.40, 7.40], [top, mid + 0.42]); line([7.40, 7.40], [mid - 0.42, bot])
    ax.plot([7.40, 7.40], [top, bot], "o", ms=2.4, color=INK, zorder=5)
    ax.add_patch(Circle((7.40, mid), 0.42, fc="white", ec=INV, lw=1.25, zorder=3))
    ax.add_patch(FancyArrowPatch((7.40, mid - 0.26), (7.40, mid + 0.29), arrowstyle="-|>", mutation_scale=6.5,
                                 color=INV, lw=1.1, zorder=4))
    ax.text(7.94, mid, "$NE$", ha="left", va="center", color=INV, fontsize=8)
    line([9.65, 9.65], [top, mid + 0.52]); line([9.65, 9.65], [mid - 0.52, bot])
    ax.add_patch(Rectangle((9.41, mid - 0.52), 0.48, 1.04, fc="white", ec=INV, lw=1.25, zorder=3))
    ax.text(9.28, mid, "$NY$", ha="right", va="center", color=INV, fontsize=8)

    # Symmetric bottom method labels (aligned on exact same baseline y = 0.24)
    ax.text(1.90, 0.24, "Switch: $\\Delta V = Z\\,N\\,\\Delta I_3$\nat switching steps", ha="center", va="top",
            color=GRID, fontsize=6.6, linespacing=1.28)
    ax.text(8.50, 0.24, "Listen: $I_3$ vs. natural\nfluctuations of $V$", ha="center", va="top",
            color=INV, fontsize=6.6, linespacing=1.28)
    save(fig, "fig0_model")


def fig1():
    T = np.load(sw.PROCESSED / "switching_traces.npz")
    t, V, I1, ramp = T["t"], T["V"], T["I1"], T["ramp"]
    t_ramp = 0.2 * np.median(ramp)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W1, 2.55), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    for ax in (a1, a2):
        ax.axvspan(0, t_ramp, color="#eceae4", lw=0)
        ax.axvline(0, color=MUTED, lw=0.6)
    for p, ph in enumerate("abc"):
        m = np.exp(np.log(V[:, :, p]).mean(0))
        a1.plot(t, m, color=PHASE[ph]["color"], ls=PHASE[ph]["ls"], label=f"phase {ph}")
    lo, hi = np.percentile(V[:, :, 0], [25, 75], axis=0)
    a1.fill_between(t, lo, hi, color=PHASE["a"]["color"], alpha=0.15, lw=0)
    a1.axhline(1, color=MUTED, lw=0.6)
    a1.set_ylabel("950 Hz voltage\n(relative to PV off)")
    a1.set_ylim(0.38, 1.15)
    a1.legend(loc="lower right", ncol=3, handlelength=1.8, columnspacing=0.9, handletextpad=0.35, fontsize=6.8)
    a1.text(-5.8, 1.08, "PV off", color=MUTED, fontsize=7)
    a1.annotate(r"relay closed, $P \approx 0$", xy=(1.1, 1.03), xytext=(3.2, 1.08), fontsize=7, color=INK,
                va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    a1.text(14, 1.08, "feeding", color=MUTED, fontsize=7)
    a2.plot(t, np.median(I1, 0), color=INK, lw=1.2)
    a2.set_ylabel("inverter-3\noutput (p.u.)")
    a2.set_xlabel("time after relay closing (s)")
    a2.set_ylim(-0.05, 1.15)
    a2.set_xlim(t[0], t[-1])
    save(fig, "fig1_relay_close")


def fig2():
    on = pd.read_csv(RESULTS / "switching_on_events.csv")
    off = pd.read_csv(RESULTS / "switching_off_events.csv")
    on = on[on.cls == "whole"]
    g = lambda d, col: d.groupby(["hour", "t_s"]).agg(I=(col[0], "mean"), r=(col[1], lambda x: np.exp(np.log(x).mean())))
    p0, tot, stp = g(on, ("I1_full_A", "ratio_p0")), g(on, ("I1_full_A", "ratio_total")), g(off, ("I1_A", "ratio_total"))
    fig, ax = plt.subplots(figsize=(W1, 2.0))
    ax.axhline(1, color=MUTED, lw=0.6)
    ax.plot(p0.I, p0.r, "o", mfc="white", mec="#2a78d6", mew=1.2, ms=5, label="relay closed, P ≈ 0 (ON)")
    ax.plot(tot.I, tot.r, "s", color="#eb6834", ms=4.5, label="feeding (ON, 10–20 s after ramp)")
    ax.plot(stp.I, stp.r, "^", color="#1baf7a", ms=4.5, label="feeding → off (OFF step)")
    ax.set_xlabel("inverter-3 fundamental current at full output (A)")
    ax.set_ylabel("950 Hz voltage ratio\nPV on / PV off")
    ax.set_ylim(0.4, 1.05)
    ax.set_xlim(0, 12)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    save(fig, "fig2_power")


def fig3(c):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    f, Z, sd, rel = c.fz, c.Zc, c.Zsd, c.rel
    fig, (a1, a2, a3) = plt.subplots(
        3, 1, figsize=(W1, 2.95), sharex=True,
        gridspec_kw=dict(height_ratios=[1.12, 1.0, 0.88], hspace=0.30),
    )
    # Visual hierarchy: phase a (primary analysis phase, matched by injection) is foreground;
    # phases b and c stay fully plotted as a calmer secondary layer so the curves stay readable.
    dx_map = {0: 0, 1: -7, 2: 7}
    for p, ph in ((1, "b"), (2, "c"), (0, "a")):
        k, st = rel[:, p], PHASE[ph]
        dx = dx_map[p]
        is_a = (p == 0)
        alp = 1.0 if is_a else 0.45
        alp_y = 1.0 if is_a else 0.52
        lw = 1.30 if is_a else 0.72
        ms = 3.9 if is_a else 2.7
        zo = 6 if is_a else 3
        ev = k & (an.HARM % 2 == 0)        # even harmonics: background fluctuations lower |Z| there (paper III-C, post hoc)
        odd = k & ~ev
        a1.plot(f[k] + dx, np.abs(Z[k, p]), color=st["color"], ls=st["ls"], lw=lw, alpha=alp, zorder=zo)
        a2.plot(f[k] + dx, np.degrees(np.angle(Z[k, p])), color=st["color"], ls=st["ls"], lw=lw, alpha=alp, zorder=zo)
        a1.errorbar(f[odd] + dx, np.abs(Z[odd, p]), yerr=sd[odd, p], fmt=st["marker"], color=st["color"],
                    ms=ms, mfc=st["color"], mec="white" if is_a else st["color"], mew=0.45 if is_a else 0.3,
                    elinewidth=0.85 if is_a else 0.55, capsize=0, alpha=alp, zorder=zo + 1)
        a2.plot(f[odd] + dx, np.degrees(np.angle(Z[odd, p])), st["marker"], color=st["color"],
                ms=ms, mfc=st["color"], mec="white" if is_a else st["color"], mew=0.45 if is_a else 0.3,
                alpha=alp, zorder=zo + 1)
        a1.errorbar(f[ev] + dx, np.abs(Z[ev, p]), yerr=sd[ev, p], fmt=st["marker"], color=st["color"],
                    ms=ms, mfc="white", mec=st["color"], mew=0.95 if is_a else 0.75,
                    elinewidth=0.85 if is_a else 0.55, capsize=0, alpha=alp, zorder=zo + 1)
        a2.plot(f[ev] + dx, np.degrees(np.angle(Z[ev, p])), st["marker"], color=st["color"],
                ms=ms, mfc="white", mec=st["color"], mew=0.95 if is_a else 0.75, alpha=alp, zorder=zo + 1)
        ym = c.Ym[:, p]; F = an.F_ALL
        a3.plot(F, 1000 * np.abs(ym), color=st["color"], ls=st["ls"], lw=1.25 if is_a else 0.82,
                alpha=alp_y, zorder=zo)
        u = c.y_used[:, p]
        a3.plot(F[u] + dx, 1000 * np.abs(c.Yols[u, p]), st["marker"], color=st["color"],
                ms=ms - 0.2, mfc=st["color"], mec="white" if is_a else st["color"],
                mew=0.4 if is_a else 0.3, alpha=alp_y, zorder=zo + 1)
    # KIT's injection measurement at the same point, phase a, plant off (16 Dec 2024; kit_reference.py)
    ref = RESULTS / "kit_reference.csv"
    if ref.exists():
        k = pd.read_csv(ref)
        k = k[(k.f_hz >= 200) & (k.f_hz <= 1500)]
        a1.plot(k.f_hz, k.Zoff_kit_ohm, color="#22252A", lw=1.05, marker=".", ms=2.5, zorder=5)
        a2.plot(k.f_hz, k.Zoff_kit_deg, color="#22252A", lw=1.05, marker=".", ms=2.5, zorder=5)
    for ax in (a1, a2, a3):
        ax.axvspan(700, 1250, color="#F0EEE8", lw=0, zorder=0)
        ax.grid(True, axis="y", color="#E2E0DA", lw=0.5)
        ax.grid(True, axis="x", color="#ECEAE4", lw=0.4)
    a1.set_title("(a) Grid impedance magnitude", loc="left", fontsize=7.5, pad=2.5, color=INK)
    a1.set_ylabel(r"$|Z|$ ($\Omega$)")
    a1.set_ylim(0, 1.58)
    a1.set_yticks([0, 0.5, 1.0, 1.5])
    # Single symmetric 2x3 legend above Panel (a) (column-major order for ncol=3)
    handles = [
        Line2D([0], [0], color=PHASE["a"]["color"], ls="-", lw=1.3, marker="o", ms=3.8, label="phase a"),
        Line2D([0], [0], color="#22252A", ls="-", lw=1.05, marker=".", ms=3.0, label="injection (a)"),
        Line2D([0], [0], color=PHASE["b"]["color"], ls="--", lw=0.85, marker="s", ms=3.0, alpha=0.65, label="phase b"),
        Line2D([0], [0], color=PHASE["a"]["color"], ls="none", marker="o", ms=3.6, mfc="white", mew=0.95, label="even harm."),
        Line2D([0], [0], color=PHASE["c"]["color"], ls=":", lw=0.85, marker="^", ms=3.0, alpha=0.65, label="phase c"),
        Patch(facecolor="#F0EEE8", edgecolor="#D8D5CC", lw=0.5, label="700–1250 Hz"),
    ]
    a1.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.15), ncol=3,
              fontsize=6.8, handlelength=1.5, handletextpad=0.35, columnspacing=1.0, labelspacing=0.25)
    a2.set_title("(b) Grid impedance phase", loc="left", fontsize=7.5, pad=2.5, color=INK)
    a2.axhline(0, color=MUTED, lw=0.65, ls="--", zorder=1)
    a2.set_ylabel(r"$\angle Z$ ($^\circ$)")
    a2.set_ylim(-108, 108)
    a2.set_yticks([-90, 0, 90])
    a3.set_title("(c) Inverter-3 admittance", loc="left", fontsize=7.5, pad=2.5, color=INK)
    a3.set_title("lines: model; markers: OLS", loc="right", fontsize=6.6, pad=2.5, color=MUTED)
    a3.set_ylabel(r"$|Y|$ (mS)")
    a3.set_ylim(0, 200)
    a3.set_yticks([0, 100, 200])
    a3.set_xlabel("frequency (Hz)")
    a3.set_xlim(200, 1500)
    save(fig, "fig3_z_y")


def fig4(c):
    F, pred, kit = an.F_ALL, c.pred[:, 0], c.kit
    sel = (F >= 500) & (F <= 1500)
    ih, h = sel & (F % 50 != 0), sel & (F % 50 == 0)
    fig, ax = plt.subplots(figsize=(W1, 1.82))  # 1.72 in until 30 Oct, 1.62 until 16 Nov, 1.5 until 4 Dec 2026
    ax.axvspan(700, 1250, color="#eceae4", lw=0, zorder=0)
    ax.axhline(1, color=MUTED, lw=0.6)
    band = pd.read_csv(RESULTS / "prediction_band.csv")
    assert np.allclose(band.f_hz, F)
    ax.fill_between(F[sel], band.band_lo[sel], band.band_hi[sel], color="#2a78d6", alpha=0.22, lw=0,
                    label="90 % band (bootstrap over hours)")
    ax.plot(F[sel], pred[sel], color="#2a78d6", lw=1.4, label="predicted (no fit to ratio)")
    ax.errorbar(F[ih], kit[ih], yerr=[kit[ih] - band.kit_lo.to_numpy()[ih], band.kit_hi.to_numpy()[ih] - kit[ih]], fmt="o", mfc="white",
                mec=INK, ecolor=INK, mew=1.0, ms=4.5, elinewidth=0.8, capsize=0, label="measured, interharmonics (90 %)")
    ax.plot(F[h], kit[h], "x", color=MUTED, ms=4, mew=1.0, label="measured, harmonics")
    s = an.score(c.pred[:, 0], kit, c.ih)
    ax.text(1492, 0.47, ha="right", s=f"interharmonics 700–1250 Hz:\ncorr. = {s['corr']:.2f}, R² = {s['r2']:.2f}, med. |err.| = {s['med_abs_err']:.3f}",
            fontsize=6.5, color=INK)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel(f"ratio PV on / PV off\n(phase a, {c.n_ev} events)")
    ax.set_xlim(500, 1500)
    ax.set_ylim(0.45, 1.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2, fontsize=7, columnspacing=1.0,
              handletextpad=0.5)
    save(fig, "fig4_prediction")


def fig_ml(c):
    summ = pd.read_csv(RESULTS / "plant_state_ml_summary.csv")
    lodo = summ[summ.scheme == "LODO"].set_index(["model", "set"])["bal_acc"]
    bars = [("THD threshold", lodo[("T2-THD", "-")], MUTED),
            ("band-level threshold", lodo[("T1", "-")], MUTED),
            ("GB, spectrum without band", lodo[("GB", "BANTSIZ")], "#9fb8d8"),
            ("LR, spectrum without band", lodo[("LR", "BANTSIZ")], "#9fb8d8"),
            ("GB, full spectrum", lodo[("GB", "TAM")], "#6f9bd0"),
            ("GB, 33 interharmonics in band", lodo[("GB", "IH-BANT")], PHASE["a"]["color"]),
            ("LR, 33 interharmonics in band", lodo[("LR", "IH-BANT")], PHASE["a"]["color"])]
    fp = pd.read_csv(RESULTS / "plant_state_fingerprint.csv")
    fp = fp[fp.day == "pooled"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W1, 3.6), gridspec_kw=dict(height_ratios=[1, 1.25], hspace=0.6))
    y = np.arange(len(bars))
    a1.barh(y, [b[1] for b in bars], color=[b[2] for b in bars], height=0.62)
    for yi, b in zip(y, bars):
        inside = b[1] > 0.6
        a1.text(b[1] - 0.01 if inside else b[1] + 0.01, yi, f"{b[1]:.3f}".rstrip("0"), va="center",
                ha="right" if inside else "left", fontsize=6.5, color="white" if inside else INK)
    a1.set_yticks(y, [b[0] for b in bars], fontsize=6.5)
    a1.set_xlim(0.5, 1.0); a1.grid(axis="y", visible=False)
    a1.set_xlabel("balanced accuracy on the held-out day (off vs. feeding, 10 s of voltage)")
    a1.set_title("(a) voltage-only detection", loc="left", fontsize=7.5)
    F, pred, kit = an.F_ALL, c.pred[:, 0], c.kit
    sel = (F >= 700) & (F <= 1250) & (F % 50 != 0)
    a2.axhline(1, color=MUTED, lw=0.6)
    for ph in "abc":
        d = fp[fp.phase == ph]
        a2.plot(d.f_hz, d.ratio, marker=PHASE[ph]["marker"], color=PHASE[ph]["color"], ls="none", ms=3.5,
                mfc="white", mew=0.9, label=f"feeding/off, phase {ph} (10 s segments)")
    a2.plot(F[sel], pred[sel], color=PHASE["a"]["color"], lw=1.3, label="Switch & Listen prediction, phase a")
    a2.plot(F[sel], kit[sel], "x", color=INK, ms=4, mew=0.9, label="measured on/off ratio, phase a (80 events)")
    a2.set_xlim(700, 1250); a2.set_ylim(0.5, 1.02)
    a2.set_xlabel("frequency (Hz)"); a2.set_ylabel("voltage ratio")
    a2.set_title("(b) what the classifier sees: the damped resonance", loc="left", fontsize=7.5)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=5.8, handletextpad=0.3,
              labelspacing=0.25, columnspacing=0.8)
    save(fig, "fig5_ml")


if __name__ == "__main__":
    fig_model()
    fig1()
    fig2()
    c = an.compute(verbose=False)
    fig3(c)
    fig4(c)
    fig_ml(c)
