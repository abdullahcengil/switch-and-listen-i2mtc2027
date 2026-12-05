"""Post hoc checks prompted by internal draft reviews: NOT pre-registered.

The plan (H1-H10) was written and committed before any of these numbers were computed:
preregistrations/INDEX.md. The main chain, its rules, the budget rows and E_n are unchanged;
every result is reported whatever it is.

    .venv/Scripts/python src/posthoc_checks.py              # all checks
    .venv/Scripts/python src/posthoc_checks.py H3 H5 H10    # selected checks (results are merged)

H1  OFF events sorted by the 15 s power logs like the ON events (mirrored rule).
H2  expanded uncertainty of angle(Z) at 950 Hz, phase a, with an ON/OFF row as for |Z|.
H3  prediction with the lagged-voltage instrumental admittance at every frequency; |Y| at 950 and 975 Hz.
H4  spread of the measured ratio over the 11 interharmonics (to read R^2).
H5  missing scores of the existing post hoc variants (constant 7.3 Ohm; spline interpolation of Z).
H6  current noise and background fluctuations in the step least squares (pseudo-steps without switching).
H7  sub-LSB currents: residual noise, AC rms and codes used in 200 ms of raw samples, three states.
H8  statistical interval of the pre-control capacitor angle at 950 Hz.
H9  paired hour bootstrap of r_pred - r_meas.
H1b Z(950 Hz, a) from the OFF steps whose inverters stop in the same 15 s sample vs the others (added after H1).
H6b method-of-moments correction of the step least squares and its effect on the prediction (added after H6).
H10 theory: order of the |Z| peak and the angle zero crossing of (R + jwL) || C with a shunt conductance
    or with a resistance in series with the capacitance.
Outputs: results/posthoc_checks.csv (check, name, value), results/posthoc_checks_variants.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_notch as an  # noqa: E402
import kit_data  # noqa: E402
import raw_access as ra  # noqa: E402
import switching as sw  # noqa: E402
import uncertainty_budget as ub  # noqa: E402

RESULTS = sw.ROOT / "results"
OUT = RESULTS / "posthoc_checks.csv"
VAR_OUT = RESULTS / "posthoc_checks_variants.csv"
F950, F975 = an.F_ALL == 950, an.F_ALL == 975
K950 = list(an.HARM).index(19)
FS = 25_000
rows, variants = [], []
OFF_SAME = []                                          # (hour, all four stop in the same 15 s sample) per OFF event
MOMENTS = sw.PROCESSED / "posthoc_pseudo_moments.npz"


def put(check, name, value):
    rows.append(dict(check=check, name=name, value=float(value)))
    print(f"{check} {name}: {value:.6g}" if np.isfinite(value) else f"{check} {name}: {value}", flush=True)


def add_variant(c, name, pred):
    s = an.score(pred[:, 0], c.kit, c.ih)
    variants.append(dict(variant=name, r2_log=s["r2"], corr=s["corr"], med_abs_err=s["med_abs_err"],
                         notch_hz=int(an.F_ALL[c.ih][np.argmin(pred[c.ih, 0])]), r975=float(pred[F975, 0][0])))
    print(f"variant {name}: " + ", ".join(f"{k} {v:.4g}" for k, v in variants[-1].items() if k != "variant"), flush=True)


# ---------------------------------------------------------------------------------------------- H1
def h1_off_sorting():
    """Each inverter's first 15 s sample < 100 W that follows a sample >= 100 W, within +-150 s of inverter 3's
    OFF window; 'same sample' if all four coincide (mirror of analysis_switching.first_samples/classify)."""
    power = kit_data.load_power()
    n = same = missing = 0
    lags = []
    OFF_SAME.clear()
    for path in sw.hour_files():
        P = np.load(path)
        hr = sw.Hour(sw.hour_label(path), P["t_ms"], P["X"])
        for i in hr.off:
            t = pd.Timestamp(int(hr.t_ms[i]), unit="ms", tz="UTC")
            win = power[(power.utc >= t - pd.Timedelta(seconds=150)) & (power.utc <= t + pd.Timedelta(seconds=150))]
            first = {}
            for w in kit_data.INVERTERS:
                v = (win[w] >= 100).to_numpy()
                k = np.flatnonzero(v[:-1] & ~v[1:])
                first[w] = win.utc.iloc[k[0] + 1] if len(k) else pd.NaT
            n += 1
            ok = not any(pd.isna(x) for x in first.values()) and all(first[w] == first["WR03"] for w in kit_data.INVERTERS)
            OFF_SAME.append((hr.label, ok))
            if any(pd.isna(x) for x in first.values()):
                missing += 1
            elif ok:
                same += 1
            else:
                lags.append(max(abs((first[w] - first["WR03"]).total_seconds()) for w in kit_data.INVERTERS))
        del hr, P
    put("H1", "off_events", n)
    put("H1", "off_same_sample", same)
    put("H1", "off_missing", missing)
    put("H1", "off_max_lag_s", max(lags) if lags else 0.0)


def h1b_off_subsets(c, n_boot=1000, seed=2030):
    """Z(950 Hz, a) from the OFF steps whose four inverters stop in the same 15 s sample vs the others
    (added after H1, before computing; preregistrations/INDEX.md)."""
    if not OFF_SAME:
        h1_off_sorting()
    kinds, hours = c.D["kinds"], c.D["step_hour"]
    flags = np.zeros(len(kinds), bool)
    off_idx = np.flatnonzero(kinds == "OFF")
    per_hour = {}
    for lab, ok in OFF_SAME:
        per_hour.setdefault(lab, []).append(ok)
    for lab, oks in per_hour.items():
        idx = off_idx[hours[off_idx] == lab]
        assert len(idx) == len(oks), lab
        flags[idx] = oks
    rng = np.random.default_rng(seed)
    for name, m in (("same", (kinds == "OFF") & flags), ("other", (kinds == "OFF") & ~flags)):
        dV, NI = c.D["dV"][m], c.D["NI"][m]
        z = sw.z_ls(dV, NI)[K950, 0]
        b = np.array([sw.z_ls(dV[j], NI[j])[K950, 0] for j in (rng.integers(0, len(dV), len(dV)) for _ in range(n_boot))])
        put("H1b", f"n_{name}", int(m.sum()))
        put("H1b", f"Z950a_{name}_ohm", abs(z)); put("H1b", f"Zang950a_{name}_deg", np.degrees(np.angle(z)))
        put("H1b", f"Z950a_{name}_sd_ohm", float(np.std(np.abs(b), ddof=1)))
        put("H1b", f"Zang950a_{name}_sd_deg", float(np.std(np.degrees(np.angle(b)), ddof=1)))


# ---------------------------------------------------------------------------------------------- H2
def h2_angle_budget(c):
    on = ub.quantities(ub.chain(c, kinds="ON0"))["Zang_a"]
    off = ub.quantities(ub.chain(c, kinds="OFF"))["Zang_a"]
    bud = pd.read_csv(RESULTS / "uncertainty_budget.csv")
    za = bud[(bud.quantity == "Zang_a") & bud.added]
    u_pre = float(np.sqrt((za.u ** 2).sum()))
    a = abs(on - off) / 2
    u_c = float(np.hypot(u_pre, a / np.sqrt(3)))
    put("H2", "Zang_on_deg", on)
    put("H2", "Zang_off_deg", off)
    put("H2", "U_pre_registered_deg", 2 * u_pre)
    put("H2", "U_with_onoff_deg", 2 * u_c)


# ---------------------------------------------------------------------------------------------- H3
def h3_instrumental(c):
    S = c.D["sums"].sum(0)
    Yols = -S[0] / S[1].real
    Yiv = {1: -S[2] / S[3], 2: -S[4] / S[5]}
    for f, m in ((950, F950), (975, F975)):
        for name, Y in (("ols", Yols), ("iv1", Yiv[1]), ("iv2", Yiv[2]), ("model", c.Ym)):
            put("H3", f"Y{f}_{name}_mS", 1e3 * abs(Y[m, 0][0]))
            put("H3", f"Y{f}_{name}_deg", np.degrees(np.angle(Y[m, 0][0])))
    add_variant(c, "main chain (least squares, non-triplen / model)", c.pred)
    add_variant(c, "raw OLS at every frequency", sw.ratio_prediction(c.Zi, Yols, c.Yc))
    for L in (1, 2):
        add_variant(c, f"instrumental, lag {L} window(s), at every frequency", sw.ratio_prediction(c.Zi, Yiv[L], c.Yc))


# ---------------------------------------------------------------------------------------------- H4
def h4_spread(c):
    k = c.kit[c.ih]
    lk = np.log(k)
    put("H4", "n_interharmonics", np.isfinite(lk).sum())
    put("H4", "log_ratio_sd", float(np.std(lk[np.isfinite(lk)])))
    put("H4", "ratio_min", float(np.nanmin(k)))
    put("H4", "ratio_max", float(np.nanmax(k)))


# ---------------------------------------------------------------------------------------------- H5
def h5_existing_variants(c):
    R_CONST = 7.3
    rres = sw.ratio_prediction(c.Zi, np.full_like(c.Ym, 1 / R_CONST), c.Yc)
    add_variant(c, "constant 7.3 Ohm instead of the admittance model", rres)
    Zs = np.stack([CubicSpline(c.fz[c.rel[:, p]], c.Zc[c.rel[:, p], p].real, bc_type="natural")(an.F_ALL)
                   + 1j * CubicSpline(c.fz[c.rel[:, p]], c.Zc[c.rel[:, p], p].imag, bc_type="natural")(an.F_ALL)
                   for p in range(3)], 1)
    ps = sw.ratio_prediction(Zs, c.Ym, c.Yc)
    add_variant(c, "spline instead of linear interpolation of Z", ps)
    for f in (975, 1025, 1075):
        m = an.F_ALL == f
        put("H5", f"Z{f}_linear_ohm", abs(c.Zi[m, 0][0])); put("H5", f"Z{f}_spline_ohm", abs(Zs[m, 0][0]))
        put("H5", f"Zang{f}_linear_deg", np.degrees(np.angle(c.Zi[m, 0][0])))
        put("H5", f"Zang{f}_spline_deg", np.degrees(np.angle(Zs[m, 0][0])))
        put("H5", f"r{f}_linear", c.pred[m, 0][0]); put("H5", f"r{f}_spline", ps[m, 0][0])


# ---------------------------------------------------------------------------------------------- H6
def pseudo_moments(every=50):
    """Pseudo-steps with the real OFF-step window layout (W windows, 3-window gap, W windows) inside steady
    feeding and steady relay-open stretches, source frame as the real steps. Moments A = mean dV (N dI)*,
    B = mean |N dI|^2 per harmonic and phase; a real step has one side in each state, so its noise moments are
    the mean of the two states' pseudo-step moments (approximately also for the ON steps). Cached on D:."""
    if MOMENTS.exists():
        d = np.load(MOMENTS)
        return d["A"], d["B"], {"feed": int(d["n_feed"]), "off": int(d["n_off"])}
    W = sw.W
    nh = len(an.HARM)
    accA = {k: np.zeros((nh, 3), complex) for k in ("feed", "off")}
    accB = {k: np.zeros((nh, 3)) for k in ("feed", "off")}
    cnt = {"feed": 0, "off": 0}
    for path in sw.hour_files():
        P = np.load(path)
        hr = sw.Hour(sw.hour_label(path), P["t_ms"], P["X"])
        masks = {"feed": hr.steady_on(), "off": hr.steady_off()}
        rot = [hr.rotated(10 * h, sw.STEP_Z1) for h in an.HARM]
        n = len(hr.I1)
        for key, m in masks.items():
            for i in range(W + 1, n - W - 2, every):
                if not m[i - W - 1:i + 2 + W].all():
                    continue
                for j, (V, I) in enumerate(rot):
                    dV = V[i - W - 1:i - 1].mean(0) - V[i + 2:i + 2 + W].mean(0)
                    dI = sw.N_INV * (I[i - W - 1:i - 1].mean(0) - I[i + 2:i + 2 + W].mean(0))
                    accA[key][j] += dV * dI.conj()
                    accB[key][j] += np.abs(dI) ** 2
                cnt[key] += 1
        del hr, P, rot
    A = (accA["feed"] / cnt["feed"] + accA["off"] / cnt["off"]) / 2
    B = (accB["feed"] / cnt["feed"] + accB["off"] / cnt["off"]) / 2
    np.savez(MOMENTS, A=A, B=B, n_feed=cnt["feed"], n_off=cnt["off"])
    return A, B, cnt


def h6_step_noise(c):
    A, B, cnt = pseudo_moments()
    NI = c.D["NI"]
    n = len(NI)
    power = (np.abs(NI) ** 2).sum(0)
    S = power - n * B
    Z = c.Zc
    ratio = (Z * S + n * A) / (Z * (S + n * B))
    put("H6", "pseudo_steps_feed", cnt["feed"]); put("H6", "pseudo_steps_off", cnt["off"])
    put("H6", "noise_share_950a", float(n * B[K950, 0] / power[K950, 0]))
    put("H6", "Zmag_change_950a", float(abs(ratio[K950, 0]) - 1))
    put("H6", "Zang_change_950a_deg", float(np.degrees(np.angle(ratio[K950, 0]))))
    rel = c.rel
    odd = (an.HARM % 2 == 1)[:, None] & rel
    even = (an.HARM % 2 == 0)[:, None] & rel
    share = n * B / power
    put("H6", "Zmag_change_median_abs_reliable", float(np.median(np.abs(np.abs(ratio[rel]) - 1))))
    put("H6", "Zmag_change_max_abs_reliable", float(np.max(np.abs(np.abs(ratio[rel]) - 1))))
    put("H6", "noise_share_median_reliable", float(np.median(share[rel])))
    put("H6", "noise_share_max_odd_reliable", float(np.max(share[odd])))
    put("H6", "Zmag_change_max_abs_odd_reliable", float(np.max(np.abs(np.abs(ratio[odd]) - 1))))
    put("H6", "noise_share_min_even_reliable", float(np.min(share[even])))
    put("H6", "noise_share_max_even_reliable", float(np.max(share[even])))
    put("H6", "Zmag_change_max_abs_even_reliable", float(np.max(np.abs(np.abs(ratio[even]) - 1))))
    put("H6", "n_even_reliable_a", int(even[:, 0].sum()))


def h6b_corrected(c):
    """Method-of-moments correction of the step least squares (added after H6, before computing)."""
    A, B, _ = pseudo_moments()
    dV, NI = c.D["dV"], c.D["NI"]
    n = len(NI)
    Zk = ((dV * NI.conj()).sum(0) - n * A) / ((np.abs(NI) ** 2).sum(0) - n * B)
    fz, rel = c.fz, c.rel
    for f in (950, 1000):
        j = list(an.HARM).index(f // 50)
        put("H6b", f"Z{f}a_main_ohm", abs(c.Zc[j, 0])); put("H6b", f"Zang{f}a_main_deg", np.degrees(np.angle(c.Zc[j, 0])))
        put("H6b", f"Z{f}a_corr_ohm", abs(Zk[j, 0])); put("H6b", f"Zang{f}a_corr_deg", np.degrees(np.angle(Zk[j, 0])))
    for p, ph in enumerate("abc"):
        sel = rel[:, p] & (fz >= 850) & (fz <= 1050)
        put("H6b", f"peak_hz_{ph}_main", int(fz[sel][np.abs(c.Zc[sel, p]).argmax()]))
        put("H6b", f"peak_hz_{ph}_corr", int(fz[sel][np.abs(Zk[sel, p]).argmax()]))
        put("H6b", f"peak_ohm_{ph}_corr", float(np.abs(Zk[sel, p]).max()))
    for name, Z in (("main", c.Zc), ("corr", Zk)):
        k = rel[:, 0]
        f, ang = fz[k], np.degrees(np.angle(Z[k, 0]))
        j = next((i for i in range(len(f) - 1) if f[i] >= 850 and ang[i] > 0 >= ang[i + 1]), None)
        f0 = np.nan if j is None else f[j] + (f[j + 1] - f[j]) * ang[j] / (ang[j] - ang[j + 1])
        put("H6b", f"crossing_hz_a_{name}", f0)
    Zi = np.stack([sw.interp_complex(an.F_ALL, fz[rel[:, p]], Zk[rel[:, p], p]) for p in range(3)], 1)
    add_variant(c, "moment-corrected step least squares / model", sw.ratio_prediction(Zi, c.Ym, c.Yc))


# ---------------------------------------------------------------------------------------------- H7
def _f1(v):
    t = np.arange(len(v)) / FS

    def cost(f):
        M = np.column_stack([np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t), np.ones_like(t)])
        r = v - M @ np.linalg.lstsq(M, v, rcond=None)[0]
        return float((r ** 2).sum())
    return minimize_scalar(cost, bounds=(49.8, 50.2), method="bounded").x


def _residual_rms(x, f1, K=100):
    n = x.shape[1]
    tau = (np.arange(n) - (n - 1) / 2) / FS
    u = tau / np.abs(tau).max()
    cols = [np.ones(n), u, u ** 2]
    for k in range(1, K + 1):
        cols += [np.cos(2 * np.pi * k * f1 * tau), np.sin(2 * np.pi * k * f1 * tau)]
    M = np.array(cols).T
    beta = np.linalg.lstsq(M, x.T, rcond=None)[0]
    return np.sqrt(((x.T - M @ beta) ** 2).mean(0))


def h7_sub_lsb():
    lsb = float(pd.read_csv(RESULTS / "uncertainty_extra.csv").set_index("quantity").value["lsb_A"])
    ev = pd.read_csv(RESULTS / "switching_on_events.csv")
    ev = ev[(ev.cls == "whole") & (ev.phase == "a")]
    n_win = FS // 5
    out = {s: {"res": [], "ac": [], "codes": []} for s in ("open", "zero_power", "feeding")}
    for _, e in ev.iterrows():
        t, x = ra.read_around(e.hour, float(e.t_s), 4500, 1200)
        spans = {"open": -4200.0, "zero_power": 600.0}
        t_feed = float(e.t_s) + float(e.zp_s) + 0.4 + 20.0
        tf, xf = ra.read_around(e.hour, t_feed, 100, 400)
        for state, (tt, xx, a) in {"open": (t, x, spans["open"]), "zero_power": (t, x, spans["zero_power"]),
                                   "feeding": (tf, xf, 0.0)}.items():
            i0 = int(np.searchsorted(tt, a))
            seg = xx[:6, i0:i0 + n_win]
            f1 = _f1(seg[0])
            I = seg[3:6]
            out[state]["res"] += list(_residual_rms(I, f1) / lsb)
            out[state]["ac"] += list(I.std(1) / lsb)
            out[state]["codes"] += [len(np.unique(r)) for r in I]
    put("H7", "lsb_A", lsb)
    put("H7", "events", len(ev))
    for state, d in out.items():
        for key in ("res", "ac", "codes"):
            v = np.array(d[key], float)
            put("H7", f"{state}_{key}_median", float(np.median(v)))
            put("H7", f"{state}_{key}_min", float(np.min(v)))


# ---------------------------------------------------------------------------------------------- H8
def h8_capacitor_interval():
    pw = pd.read_csv(RESULTS / "passive_window.csv")
    p = pw[(pw.state == "passive") & (pw.f_hz == 950)]
    put("H8", "max_dev_point_deg", float(np.max(np.abs(p.Yang_deg - 90))))
    edges = np.concatenate([p.Yang_lo.to_numpy(), p.Yang_hi.to_numpy()])
    put("H8", "max_dev_interval_edge_deg", float(np.max(np.abs(edges - 90))))
    put("H8", "max_halfwidth_deg", float(np.max((p.Yang_hi - p.Yang_lo) / 2)))


# ---------------------------------------------------------------------------------------------- H9
def h9_paired(c, B=2000, seed=2029):
    LR, hours = an.kit_event_logratios()
    labels = list(c.D["labels"])
    idx = {lab: np.flatnonzero(hours == lab) for lab in labels}
    assert sum(len(v) for v in idx.values()) == len(LR), "every measured event lies in one of the 16 hours"
    rng = np.random.default_rng(seed)
    d = {"r975": [], "rband": []}
    for b in range(B):
        hs = rng.integers(0, len(labels), len(labels))
        o = ub.chain(c, hours=hs)
        ev = np.concatenate([idx[labels[h]] for h in hs])
        m = np.exp(np.nanmedian(LR[ev], 0))
        d["r975"].append(o["r975"] - m[F975][0])
        d["rband"].append(o["rband"] - float(np.nanmedian(m[c.ih])))
        if (b + 1) % 200 == 0:
            print(f"  paired bootstrap {b + 1}/{B}", flush=True)
    ci = pd.read_csv(RESULTS / "uncertainty_ci.csv")
    bud = pd.read_csv(RESULTS / "uncertainty_budget.csv")
    val = pd.read_csv(RESULTS / "uncertainty_validation.csv").set_index("quantity")
    for q in ("r975", "rband"):
        sd_pair = float(np.std(d[q], ddof=1))
        sp = float(ci[(ci.quantity == q) & (ci.source == "pred")].sd.iloc[0])
        sm = float(ci[(ci.quantity == q) & (ci.source == "kit")].sd.iloc[0])
        put("H9", f"{q}_sd_diff_paired", sd_pair)
        put("H9", f"{q}_sd_diff_unpaired", float(np.hypot(sp, sm)))
        uq = bud[(bud.quantity == q) & bud.added].set_index("row").u
        u_b = float(np.sqrt((uq ** 2).sum() - uq["statistical"] ** 2))
        u_b_nomodel = float(np.sqrt(u_b ** 2 - uq["model: admittance"] ** 2 - uq["model: interpolation"] ** 2))
        diff = abs(float(val.loc[q, "diff"]))
        put("H9", f"{q}_En_paired", diff / (2 * np.hypot(sd_pair, u_b)))
        put("H9", f"{q}_En_paired_without_model_rows", diff / (2 * np.hypot(sd_pair, u_b_nomodel)))


# ---------------------------------------------------------------------------------------------- H10
def h10_theory():
    """|Z| peak vs angle zero crossing for a grid-like (R + jwL) || C (L = 0.11 mH, crossing near 1.08 kHz)."""
    L, R, f0 = 0.11e-3, 0.08, 1080.0
    C = 1 / ((2 * np.pi * f0) ** 2 * L)
    f = np.linspace(300, 3000, 270001)
    w = 2 * np.pi * f
    yl = 1 / (R + 1j * w * L)

    def order(Y):
        Z = 1 / Y
        ang = np.angle(Z)
        k = np.flatnonzero((ang[:-1] > 0) & (ang[1:] <= 0))
        return f[np.argmax(np.abs(Z))], f[k[0]] if len(k) else np.nan
    for name, Y in [("plain", yl + 1j * w * C)] + \
            [(f"shunt_G_{G:g}S", yl + 1j * w * C + G) for G in (0.1, 0.5, 2.0)] + \
            [(f"series_Rc_{Rc:g}ohm", yl + 1 / (Rc + 1 / (1j * w * C))) for Rc in (0.05, 0.1, 0.2)]:
        pk, zc = order(Y)
        put("H10", f"{name}_peak_hz", pk)
        put("H10", f"{name}_crossing_hz", zc)


CHECKS = {"H1": lambda c: h1_off_sorting(), "H1b": h1b_off_subsets, "H2": h2_angle_budget, "H3": h3_instrumental, "H4": h4_spread,
          "H5": h5_existing_variants, "H6": h6_step_noise, "H6b": h6b_corrected, "H7": lambda c: h7_sub_lsb(),
          "H8": lambda c: h8_capacitor_interval(), "H9": h9_paired, "H10": lambda c: h10_theory()}


def main(selected):
    c = an.compute(verbose=False)
    for k in selected:
        print(f"--- {k}", flush=True)
        CHECKS[k](c)
    new = pd.DataFrame(rows)
    if OUT.exists():
        old = pd.read_csv(OUT)
        new = pd.concat([old[~old.check.isin(selected)], new], ignore_index=True)
    new = new.drop_duplicates(['check', 'name'], keep='last')       # H1b reruns H1 when needed
    new.sort_values("check", key=lambda s: s.str[1:].str.rstrip("b").astype(int), kind="stable").to_csv(OUT, index=False, float_format="%.6g")
    if variants:
        nv = pd.DataFrame(variants)
        if VAR_OUT.exists():
            old = pd.read_csv(VAR_OUT)
            nv = pd.concat([old[~old.variant.isin(nv.variant)], nv], ignore_index=True)
        nv.to_csv(VAR_OUT, index=False, float_format="%.5g")


if __name__ == "__main__":
    main(sys.argv[1:] or list(CHECKS))
