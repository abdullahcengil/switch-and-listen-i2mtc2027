"""Our passive grid impedance against KIT's injection measurement (ONIS 7.11) at the same point.

Rules, all written and committed before any KIT impedance value was seen:
  preregistrations/INDEX.md   P1, P2 (primary), S1, S2
  preregistrations/INDEX.md         P3 (2050-4850 Hz)
  preregistrations/INDEX.md        PV-off data for P1-P3, S1, S2; new S3
  preregistrations/INDEX.md           format: time zones, phase, N, variants
Nothing here is fitted to KIT's values; our Z, Y and prediction come unchanged from analysis_notch.py and
high_band.py. Rows marked "post hoc" or "deviation" are descriptive only.

Data (read only): data/kit_reference/raw/ = Zenodo preview of record 23761404 (Förstner et al., not yet
published), md5 checked against the record on 29 Oct 2026. KIT's Matlab scripts are read as text, never run.
Outputs: results/kit_reference.csv (per harmonic), results/kit_reference_summary.csv (rows and verdicts).
"""
from __future__ import annotations

import csv
import io
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_notch as an  # noqa: E402
import switching as sw  # noqa: E402

RAW = sw.ROOT / "data" / "kit_reference" / "raw"
RESULTS = sw.ROOT / "results"
F_MAX = 5000                         # P3 goes to 4850 Hz; KIT's file reaches 500 kHz
U_REL_Z950 = 0.04                    # our expanded uncertainty of |Z| at 950 Hz, k = 2 (macro ZUrelPct)
LOCAL = ZoneInfo("Europe/Zurich")    # impedance column times (KIT's script); state windows are UTC


# ------------------------------------------------------------------ reading KIT's files
def read_impedance(path=RAW / "Data_Impedance.csv"):
    """Frequencies (Hz) and, per phase 1-3, column times (UTC), |Z| (ohm) and angle (deg), f <= F_MAX."""
    text = path.read_text(encoding="utf-8-sig")
    rows = csv.reader(io.StringIO(text))
    for row in rows:                                   # the header block has a multi-line quoted comment
        if row and row[0].strip() == "freq_hz":
            header = row
            break
    body = []
    for row in rows:
        f = float(row[0])
        if f > F_MAX:
            break
        body.append([float(x) if x.strip() else np.nan for x in row])
    body = np.array(body)
    freq = body[:, 0]
    assert np.allclose(np.diff(freq), 50), "KIT frequency grid is not 50 Hz"
    out = {}
    for ph in (1, 2, 3):
        cols = {}
        for j, name in enumerate(header[1:], start=1):
            kind, stamp = name.split("@")
            if f"_l{ph}n_" not in kind:
                continue
            t = datetime.fromisoformat(stamp).replace(tzinfo=LOCAL).astimezone(timezone.utc)
            cols.setdefault(t, {})["mag" if kind.startswith("magnitude") else "pha"] = j
        times = sorted(cols)
        assert all({"mag", "pha"} <= set(cols[t]) for t in times), "magnitude/phase columns do not pair up"
        mag = body[:, [cols[t]["mag"] for t in times]]
        pha = body[:, [cols[t]["pha"] for t in times]]
        assert "ohm" in header[cols[times[0]]["mag"]] and "deg" in header[cols[times[0]]["pha"]]
        out[ph] = dict(times=np.array(times), mag=mag, pha=pha)
    return freq, out


def read_windows(path):
    """Analysis windows [start, end] in UTC (KIT's script sets TimeZone 'utc')."""
    win = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = [p.strip() for p in line.split(";") if p.strip()]
        if len(parts) >= 2:
            win.append(tuple(datetime.fromisoformat(p).replace(tzinfo=timezone.utc) for p in parts[:2]))
    return win


def read_power(path=RAW / "Data_Impedance_Power.csv"):
    P = pd.read_csv(path, na_values=["undefined"])
    P["t"] = pd.to_datetime(P["Time"], unit="ms", utc=True)
    return P


def in_windows(times, windows):
    return np.array([any(a <= t <= b for a, b in windows) for t in times])


# ------------------------------------------------------------------ helpers
def state_mean(ph, sel):
    """Complex mean over the selected measurements (Ek2 (a)3) and KIT's own mean of |Z| and angle."""
    Z = ph["mag"][:, sel] * np.exp(1j * np.radians(ph["pha"][:, sel]))
    zc = np.nanmean(Z, axis=1)
    zk = np.nanmean(ph["mag"][:, sel], 1) * np.exp(1j * np.radians(np.nanmean(ph["pha"][:, sel], 1)))
    sd = np.nanstd(np.abs(Z), axis=1, ddof=1)
    return zc, zk, sd, int(sel.sum())


def zero_crossing(f, ang, f_lo, f_hi):
    """First positive-to-negative angle crossing in [f_lo, f_hi], linear between the bracketing points."""
    for i in range(len(f) - 1):
        if f_lo <= f[i] and f[i + 1] <= f_hi and ang[i] > 0 >= ang[i + 1]:
            return f[i] + (f[i + 1] - f[i]) * ang[i] / (ang[i] - ang[i + 1])
    return np.nan


def at(freq, f):
    """Index of the KIT frequency nearest to f, within +-12.5 Hz (rule 3), else None."""
    k = int(np.argmin(np.abs(freq - f)))
    return k if abs(freq[k] - f) <= 12.5 else None


def main():
    rows = []                                           # summary rows: name, value, verdict, note

    def put(name, value, verdict="", note=""):
        rows.append(dict(name=name, value=value, verdict=verdict, note=note))
        print(f"  {name:38s} {value if isinstance(value, str) else f'{value:.4g}':>12s}  {verdict}  {note}")

    # --- KIT data, states, power
    freq, kit = read_impedance()
    off_w = read_windows(RAW / "Data_Impedance_PVOffTimes.txt")
    on_w = read_windows(RAW / "Data_Impedance_PVOnTimes.txt")
    P = read_power()
    inv = ["WR01", "WR02", "WR03", "WR04"]
    P["sum_kw"] = P[inv].sum(axis=1, min_count=4) / 1000
    print("Power per window (sum of four inverters, kW; label check, reading note 1):")
    for lab, wins in (("off", off_w), ("on", on_w)):
        for a, b in wins:
            m = P[(P.t >= a) & (P.t <= b)]
            print(f"  {lab:3s} {a:%H:%M:%S}-{b:%H:%M:%S} UTC  mean {m.sum_kw.mean():6.2f} kW  "
                  f"min {m.sum_kw.min():6.2f}  n {len(m)}")
    p_off = pd.concat([P[(P.t >= a) & (P.t <= b)] for a, b in off_w])
    p_on = pd.concat([P[(P.t >= a) & (P.t <= b)] for a, b in on_w])
    assert p_off.sum_kw.max() < 0.5 and p_on.sum_kw.min() > 0.5, "on/off labels do not match the power log"
    med = p_on[inv].median() / 1000
    feeding = med > 0.05 * med.max()
    N_on = int(feeding.sum())
    print(f"  median power per inverter in the on windows (kW): {med.round(2).to_dict()} -> N_on = {N_on}")

    pa = kit[1]                                          # phase a = l1n (reading note 2)
    off, on = in_windows(pa["times"], off_w), in_windows(pa["times"], on_w)
    z_off, zk_off, sd_off, n_off = state_mean(pa, off)
    z_on, zk_on, sd_on, n_on = state_mean(pa, on)
    print(f"  phase a: {n_off} measurements in off windows, {n_on} in on windows")
    put("n_off_measurements_a", n_off); put("n_on_measurements_a", n_on); put("N_on", N_on)
    put("kit_power_on_median_kw", float(p_on.sum_kw.median()))

    # --- our side (unchanged main chain)
    c = an.compute(verbose=False)
    F, Zc, fz, Ym, Yc, pred = an.F_ALL, c.Zc, c.fz, c.Ym, c.Yc, c.pred
    k950 = int(np.flatnonzero(fz == 950)[0])
    z950 = Zc[k950, 0]
    assert abs(abs(z950) - 1.329) < 0.002, "our frozen Z(950, a) changed"
    w = 2 * np.pi * F

    print("\nP1, 950 Hz, PV off (primary):")
    i950 = at(freq, 950)
    zk = z_off[i950]
    U = U_REL_Z950 * abs(z950)
    En = abs(abs(z950) - abs(zk)) / U                     # KIT gives no uncertainty: our U only (rule 4)
    put("P1_Z950_ours_ohm", abs(z950)); put("P1_Z950_ours_deg", np.degrees(np.angle(z950)))
    put("P1_Z950_kit_ohm", abs(zk)); put("P1_Z950_kit_deg", np.degrees(np.angle(zk)))
    put("P1_Z950_kit_sd_ohm", sd_off[i950], note=f"scatter of {n_off} KIT measurements, not in E_n")
    put("P1_En", En, "consistent" if En <= 1 else "inconsistent",
        "our U only (KIT gives none), so E_n is strict")
    dang = (np.degrees(np.angle(zk)) - np.degrees(np.angle(z950)) + 180) % 360 - 180
    put("P1_angle_diff_deg", dang, "angle within 15 deg" if abs(dang) <= 15 else "angle off by > 15 deg")
    p1 = En <= 1

    print("\nP2, resonance shape, PV off (primary):")
    band = (freq >= 700) & (freq <= 1300)
    f_pk = freq[band][np.argmax(np.abs(z_off[band]))]
    f_x = zero_crossing(freq[band], np.degrees(np.angle(z_off[band])), 700, 1300)
    put("P2_peak_hz_kit", f_pk, "consistent" if 800 <= f_pk <= 1000 else "inconsistent", "rule 800-1000 Hz")
    put("P2_crossing_hz_kit", f_x, "consistent" if 980 <= f_x <= 1180 else "inconsistent", "rule 980-1180 Hz")
    # P2 counts as consistent only if both of its parts hold; P1 and P2 consistent -> consistent,
    # one of them -> partly consistent, none -> inconsistent (12 Oct pre-registration)
    p2_ok = (800 <= f_pk <= 1000) and (980 <= f_x <= 1180)
    overall = "consistent" if (p1 and p2_ok) else ("inconsistent" if not (p1 or p2_ok) else "partly consistent")
    put("P1P2_overall", overall, overall)

    print("\nS2, 1150 Hz angle, PV off:")
    a1150 = np.degrees(np.angle(z_off[at(freq, 1150)]))
    put("S2_angle1150_kit_deg", a1150,
        "capacitive, consistent with ours" if a1150 < -45 else
        ("our 1150 Hz angle may be wrong" if a1150 <= 45 else "inductive"))

    print("\nS1, KIT's Z (PV off) with our Y in the paper's ratio formula, interharmonics 700-1250 Hz:")
    fit_band = (freq >= 50) & (freq <= 2100)
    s1 = {}
    for lab, sel in (("all", fit_band), ("nontriplen", fit_band & ((freq / 50) % 3 != 0))):
        Zk = sw.interp_complex(F, freq[sel], z_off[sel])
        pr = sw.ratio_prediction(Zk, Ym[:, 0], Yc[:, 0])
        s = an.score(pr, c.kit, c.ih)
        f_min = F[c.ih][np.argmin(pr[c.ih])]
        s1[lab] = (s, f_min, pr)
        tag = "" if lab == "all" else " (descriptive)"
        put(f"S1_{lab}_corr", s["corr"], note=tag); put(f"S1_{lab}_R2", s["r2"], note=tag)
        put(f"S1_{lab}_med_abs_err", s["med_abs_err"], note=tag); put(f"S1_{lab}_min_hz", f_min, note=tag)
    s, f_min, pred_s1 = s1["all"]
    put("S1_reading", "holds" if (s["corr"] >= 0.8 and 925 <= f_min <= 1025) else "does not hold",
        "ratio prediction with independent Z holds" if (s["corr"] >= 0.8 and 925 <= f_min <= 1025)
        else "ratio prediction with independent Z does not hold", "pre-set: corr >= 0.8 and min 925-1025 Hz")
    s_ours = an.score(pred[:, 0], c.kit, c.ih)
    put("S1_reference_ours_corr", s_ours["corr"], note="paper's main chain, for comparison")
    put("S1_reference_ours_R2", s_ours["r2"], note="paper's main chain, for comparison")

    print("\nS3, |Z_on| / |Z_off| (injection) against our predicted ratio, harmonics 700-1250 Hz:")
    hs = np.arange(700, 1251, 50)
    idx = [at(freq, f) for f in hs]
    d_kit = np.abs(z_on[idx]) / np.abs(z_off[idx])
    d_kitk = np.abs(zk_on[idx]) / np.abs(zk_off[idx])
    if N_on == 4:
        r_pred = np.array([pred[F == f, 0][0] for f in hs])
    else:                                               # reading note 6
        Zh = np.array([c.Zi[F == f, 0][0] for f in hs]); Yh = np.array([Ym[F == f, 0][0] for f in hs])
        Ych = np.array([Yc[F == f, 0][0] for f in hs])
        r_pred = np.abs((1 + 4 * Zh * Ych) / (1 + Zh * (N_on * Yh + (4 - N_on) * Ych)))
    corr3 = np.corrcoef(np.log(d_kit), np.log(r_pred))[0, 1]
    f_min3 = hs[np.argmin(d_kit)]
    put("S3_corr_log", corr3); put("S3_med_abs_diff", float(np.median(np.abs(d_kit - r_pred))))
    put("S3_min_hz_kit", f_min3); put("S3_min_hz_ours", hs[np.argmin(r_pred)])
    ok3 = corr3 >= 0.8 and 925 <= f_min3 <= 1025
    put("S3_reading", "consistent" if ok3 else "inconsistent",
        "damping measured by injection consistent with passive prediction" if ok3 else
        "damping measured by injection not consistent with passive prediction",
        "pre-set: corr >= 0.8 and KIT minimum 925-1025 Hz")
    put("S3_corr_log_kitmean", np.corrcoef(np.log(d_kitk), np.log(r_pred))[0, 1],
        note="KIT's own averaging (|Z| and angle separately), descriptive")
    v_h = np.array([c.kit[F == f][0] for f in hs])
    put("S3_dev_voltage_over_impedance_ratio_median", float(np.nanmedian(v_h / d_kit)),
        note="deviation: at harmonics, since KIT has no interharmonic values (reading note 3)")

    print("\nDescriptive (Ek2 (a)5, reading notes 7-8, post hoc):")
    i950 = at(freq, 950)
    k = int(np.flatnonzero(F == 950)[0])
    zp = z950 / (1 + z950 * 4 * Ym[k, 0])
    put("D_PVon_Z950_kit_ohm", abs(z_on[i950])); put("D_PVon_Zp950_ours_ohm", abs(zp),
        note="our Z/(1+ZNY) with the branch model")
    zc = z950 / (1 + z950 * 4 * Yc[k, 0])
    put("D_Yc_corrected_Z950_ours_ohm", abs(zc), note="post hoc: our Z with the relay-open capacitance in parallel")
    put("D_Yc_corrected_En", abs(abs(zc) - abs(z_off[i950])) / U, note="post hoc")
    off2 = off & np.array([t >= off_w[1][0] for t in pa["times"]])
    z_off2 = state_mean(pa, off2)[0]
    put("D_nobattery_Z950_kit_ohm", abs(z_off2[i950]), note=f"post hoc: off windows 2-6 only (n {int(off2.sum())})")
    put("D_nobattery_S3_corr", np.corrcoef(np.log(np.abs(z_on[idx]) / np.abs(z_off2[idx])), np.log(r_pred))[0, 1],
        note="post hoc")
    band = (freq >= 700) & (freq <= 1300)
    for ph, lab in ((1, "a"), (2, "b"), (3, "c")):                  # post hoc: all phases, PV off, 950 Hz
        p = kit[ph]
        zph = state_mean(p, in_windows(p["times"], off_w))[0]
        put(f"D_phase_{lab}_Z950_kit_ohm", abs(zph[i950]), note="post hoc, all phases")
        put(f"D_phase_{lab}_Z950_kit_deg", np.degrees(np.angle(zph[i950])), note="post hoc")
        put(f"D_phase_{lab}_peak_hz_kit", freq[band][np.argmax(np.abs(zph[band]))], note="post hoc")
        put(f"D_phase_{lab}_crossing_hz_kit",
            zero_crossing(freq[band], np.degrees(np.angle(zph[band])), 700, 1300), note="post hoc")
        put(f"D_phase_{lab}_Z950_ours_ohm", abs(Zc[k950, ph - 1]), note="post hoc")
        put(f"D_phase_{lab}_Z950_ours_deg", np.degrees(np.angle(Zc[k950, ph - 1])), note="post hoc")

    print("\nP3, 2050-4850 Hz, PV off (primary of the 14 Oct addendum):")
    hb = pd.read_csv(RESULTS / "high_band_harmonics.csv")
    hb = hb[hb.rel_a]
    En3, ratio3, dang3 = [], [], []
    for _, r in hb.iterrows():
        i = at(freq, r.f_hz)
        if i is None or not np.isfinite(z_off[i]):
            continue
        zb = r.Z_a_ohm * np.exp(1j * np.radians(r.Zang_a_deg))
        En3.append(abs(abs(zb) - abs(z_off[i])) / (2 * r.Zrelsd_a * abs(zb)))
        ratio3.append(abs(zb) / abs(z_off[i]))
        dang3.append((np.degrees(np.angle(zb)) - np.degrees(np.angle(z_off[i])) + 180) % 360 - 180)
    En3 = np.array(En3); n3 = len(En3)
    if n3 < 6:
        v3 = "not testable"
    else:
        share = np.mean(En3 <= 1)
        v3 = "consistent" if share >= 2 / 3 else ("partly consistent" if share >= 1 / 3 else "inconsistent")
    put("P3_n_compared", n3); put("P3_share_En_le_1", float(np.mean(En3 <= 1)) if n3 else np.nan, v3)
    put("P3_median_ratio_ours_over_kit", float(np.median(ratio3)) if n3 else np.nan)
    put("P3_median_angle_diff_deg", float(np.median(dang3)) if n3 else np.nan)
    put("P3_second_paper", "yes" if n3 >= 10 else "no", note="pre-set: >= 10 comparable harmonics")

    # --- per-harmonic table
    tab = pd.DataFrame({"f_hz": freq, "Zoff_kit_ohm": np.abs(z_off), "Zoff_kit_deg": np.degrees(np.angle(z_off)),
                        "Zoff_kit_sd_ohm": sd_off, "Zon_kit_ohm": np.abs(z_on), "Zon_kit_deg": np.degrees(np.angle(z_on)),
                        "Zon_kit_sd_ohm": sd_on})
    ours = pd.DataFrame({"f_hz": fz, "Z_ours_ohm": np.abs(Zc[:, 0]), "Z_ours_deg": np.degrees(np.angle(Zc[:, 0])),
                         "ours_reliable": c.rel[:, 0]})
    tab = tab.merge(ours, on="f_hz", how="left")
    tab = tab.merge(pd.DataFrame({"f_hz": F, "pred_ours_a": pred[:, 0], "pred_S1_a": pred_s1, "kit_voltage_ratio_a": c.kit}),
                    on="f_hz", how="left")
    hbx = hb[["f_hz", "Z_a_ohm", "Zang_a_deg", "Zrelsd_a"]].rename(
        columns={"Z_a_ohm": "Z_high_ours_ohm", "Zang_a_deg": "Z_high_ours_deg", "Zrelsd_a": "Z_high_ours_relsd"})
    tab = tab.merge(hbx, on="f_hz", how="left")
    tab[tab.f_hz > 0].to_csv(RESULTS / "kit_reference.csv", index=False, float_format="%.5g")
    pd.DataFrame(rows).to_csv(RESULTS / "kit_reference_summary.csv", index=False)
    print(f"\nwrote {RESULTS / 'kit_reference.csv'} and kit_reference_summary.csv")


if __name__ == "__main__":
    main()
