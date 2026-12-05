"""Switch & Listen in the 2-9 kHz band: why the PV plant raises the voltage distortion above 3.4 kHz.

Pre-registration (written and committed before this code): preregistrations/INDEX.md
Everything follows the main chain (switching.py, analysis_notch.py); only the frequencies differ.

Stage 1 (cache data/processed/high_band_inputs.npz): every processed hour is streamed again from its raw
EDR XML hour; 200 ms rectangular spectra for bins 400-1800 (2000-9000 Hz), window times must match the
processed phasors. Per hour only the statistics the pre-registration needs are kept (~300 MB of memory):
  * step dV and N dI at the harmonic bins 10 h, h = 41..180, source frame (item 4), and at the
    three-bin harmonic subgroups (S4);
  * admittance sums (OLS, IV lag 1 and 2) per 200 Hz band and phase, V_1 frame (item 6), and the
    centred current power for the emission indicator (S3);
  * the ON/OFF band-energy ratio per switching cycle, geometric mean over the hour's cycles (item 10).
Stage 2: gate G0, P1, P2 and S1-S6; printed and written to results/high_band_*.csv.
Run:  .venv/Scripts/python src/high_band.py        (stage 1 only once; delete the cache to redo it)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import switching as sw  # noqa: E402
from edr_reader import FS, iter_blocks  # noqa: E402

RAW = sw.ROOT / "data" / "raw"
RESULTS = sw.ROOT / "results"
CACHE = sw.PROCESSED / "high_band_inputs.npz"
HOUR_DIR = sw.PROCESSED / "high_band"                     # per-hour stage-1 results
WINDOW = FS // 5                                   # 200 ms, 5 Hz bins
B0, B1_HI = 400, 1800                              # bins kept: 2000-9000 Hz
HARM = np.arange(41, 181)                          # 2050-9000 Hz
N_BANDS = 35                                       # 200 Hz bands (2000+200k, 2200+200k]
BAND_C = 2100 + 200 * np.arange(N_BANDS)           # band centres, Hz
KIT_BANDS = [7, 8, 9]                              # 3400-4000 Hz
LAGS = (1, 2)


def npz_member_memmap(path: Path, name: str) -> np.ndarray:
    """Memory-map one array of an uncompressed .npz (np.savez) instead of loading it (the phasors of an
    hour are ~350 MB; this machine may have far less free memory)."""
    import struct
    import zipfile
    info = zipfile.ZipFile(path).getinfo(name + ".npy")
    assert info.compress_type == zipfile.ZIP_STORED, path
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        n_name, n_extra = struct.unpack("<HH", f.read(30)[26:30])
        f.seek(info.header_offset + 30 + n_name + n_extra)
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(f)
        offset = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=offset, order="F" if fortran else "C")


def band_bins(k: int) -> np.ndarray:
    """Absolute 5 Hz bins of band k: (2000+200k, 2200+200k] Hz."""
    return np.arange(B0 + 40 * k + 1, B0 + 40 * k + 41)


def raw_path(processed: Path) -> Path:
    return RAW / processed.name.replace("_phasors.npz", ".xml")


def hour_stats(path: Path, hr: sw.Hour, on_ok: set) -> dict:
    """The pre-registered statistics of one hour, streamed block by block from its raw XML hour
    (the whole-hour high-band spectra would need ~1.2 GB). Window spectra as compute_phasors.py
    (rectangular 200 ms, peak amplitude); window times must equal the processed phasors.
    Centred sums use sum (x - mean x)(y - mean y)* = sum x y* - (sum x)(sum y)* / n, per bin."""
    n = len(hr.t_ms)
    V1, I1 = hr.X[:, 0:3, sw.B1], hr.X[:, 3:6, sw.B1]
    phi_src = np.angle(V1 - sw.STEP_Z1[None, :] * sw.N_INV * I1)       # source frame (steps)
    phi_v1 = np.angle(V1)                                               # V_1 frame (admittance)
    steps = hr.steps(on_ok)
    ns, nh = len(steps), len(HARM)
    member: dict[int, list] = {}
    for s, (_, w_pv, w_no) in enumerate(steps):
        for role, w in ((0, w_pv), (1, w_no)):
            for i in range(w.start, w.stop):
                member.setdefault(i, []).append((s, role))
    sub = np.stack([10 * HARM - 1, 10 * HARM, 10 * HARM + 1], 1)        # (h, offset) absolute bins
    sub_ok = sub <= B1_HI
    sub = np.minimum(sub, B1_HI)
    accV = np.zeros((ns, 2, nh, 3, 3), complex)                         # (step, role, h, offset, phase)
    accI = np.zeros_like(accV)
    cnt = np.zeros((ns, 2))
    bb = np.arange(B0 + 1, B1_HI + 1)                                   # the 35 bands' 1400 bins
    steady = hr.steady_on()
    z = lambda: np.zeros((3, len(bb)), complex)
    ols = {"n": 0, "V": z(), "I": z(), "IV": z(), "VV": np.zeros((3, len(bb))), "II": np.zeros((3, len(bb)))}
    iv = {L: {"n": 0, "It": z(), "Vt": z(), "Vl": z(), "ItVl": z(), "VtVl": z()} for L in LAGS}
    ring: dict[int, np.ndarray] = {}
    G = np.zeros((n, N_BANDS, 3))
    i = 0
    for block in iter_blocks(path):
        frames = block.data[:6].reshape(6, 5, WINDOW).transpose(1, 0, 2)
        spec = np.fft.rfft(frames, axis=-1)[..., B0:B1_HI + 1] * (2.0 / WINDOW)       # (5, 6, 1401)
        for q in range(5):
            assert i < n and block.t0_ms + 200 * q == hr.t_ms[i], f"{hr.label}: window times differ at {i}"
            X = spec[q]
            Vb, Ib = X[0:3, 1:], X[3:6, 1:]
            G[i] = ((np.abs(Vb) ** 2).reshape(3, N_BANDS, 40).sum(-1) / 2).T
            if i in member:
                r = np.exp(-1j * (sub[None] / 10) * phi_src[i][:, None, None])         # (phase, h, offset)
                Vh = (X[0:3][:, sub - B0] * r).transpose(1, 2, 0)
                Ih = (X[3:6][:, sub - B0] * r).transpose(1, 2, 0)
                for s, role in member[i]:
                    accV[s, role] += Vh
                    accI[s, role] += Ih
                    cnt[s, role] += 1
            if steady[i]:
                r = np.exp(-1j * (bb[None] / 10) * phi_v1[i][:, None])
                Vr, Ir = Vb * r, Ib * r
                ols["n"] += 1; ols["V"] += Vr; ols["I"] += Ir; ols["IV"] += Ir * Vr.conj()
                ols["VV"] += np.abs(Vr) ** 2; ols["II"] += np.abs(Ir) ** 2
                for L in LAGS:
                    if i - L in ring:                                   # steady[i - L]
                        Vl, a = ring[i - L], iv[L]
                        a["n"] += 1; a["It"] += Ir; a["Vt"] += Vr; a["Vl"] += Vl
                        a["ItVl"] += Ir * Vl.conj(); a["VtVl"] += Vr * Vl.conj()
                ring[i] = Vr
            ring.pop(i - max(LAGS), None)
            i += 1
    assert i == n, f"{hr.label}: {i} windows read, {n} expected"
    expected = np.array([[len(range(w.start, w.stop)) for w in (w_pv, w_no)] for _, w_pv, w_no in steps])
    assert (cnt == expected).all() and (cnt > 0).all(), f"{hr.label}: step windows {cnt.tolist()}"

    # --- steps: harmonic bin (item 4) and the three-bin subgroup (S4)
    mean = lambda A, role: A[:, role] / cnt[:, role][:, None, None, None]
    dVs = mean(accV, 0) - mean(accV, 1)
    NIs = sw.N_INV * (mean(accI, 0) - mean(accI, 1))
    dVs[:, ~sub_ok], NIs[:, ~sub_ok] = 0, 0
    dV, NI = dVs[:, :, 1, :], NIs[:, :, 1, :]

    # --- admittance sums per band, V_1 frame, as switching.admittance_sums (item 6) + S3 current power
    band = lambda A: A.reshape(3, N_BANDS, 40).sum(-1).T                     # (35, 3)
    m = ols["n"]
    sums = {"ols_num": band(ols["IV"] - ols["I"] * ols["V"].conj() / m),
            "ols_den": band(ols["VV"] - np.abs(ols["V"]) ** 2 / m),
            "ipow": band(ols["II"] - np.abs(ols["I"]) ** 2 / m)}
    for L, a in iv.items():
        sums[f"iv{L}_num"] = band(a["ItVl"] - a["It"] * a["Vl"].conj() / a["n"])
        sums[f"iv{L}_den"] = band(a["VtVl"] - a["Vt"] * a["Vl"].conj() / a["n"])

    # --- ON/OFF band-energy ratio per switching cycle, as analysis_notch.on_off_ratio (item 10)
    off = hr.I1 < 0.3
    ons = sorted(i for i, _ in hr.on)
    R = []
    for i in sorted(hr.off):
        on_w = np.flatnonzero(steady[:i]); on_w = on_w[on_w > i - 2000]
        nxt = [j for j in ons if j > i]
        off_w = np.arange(i + 10, nxt[0] - 50 if nxt else len(off)); off_w = off_w[off[off_w]]
        if len(on_w) >= 100 and len(off_w) >= 100:
            R.append(np.sqrt(G[on_w].mean(0) / G[off_w].mean(0)))
    cycle_ratio = np.exp(np.log(R).mean(0))                                # (35, 3)
    return dict(dV=dV, NI=NI, dVs=dVs, NIs=NIs, kinds=np.array([k for k, _, _ in steps]),
                cycle_ratio=cycle_ratio, n_cycles=len(R), **sums)


def gather() -> dict:
    if CACHE.exists():
        return dict(np.load(CACHE, allow_pickle=True))
    assert sw.STEP_Z1 is not None, "results/source_frame_z1.json is needed (source frame of the steps)"
    ev = pd.read_csv(RESULTS / "switching_on_events.csv")
    whole = ev[ev.cls == "whole"].groupby("hour").t_s.apply(set).to_dict()
    per_hour = []
    HOUR_DIR.mkdir(exist_ok=True)
    for path in sw.hour_files():
        part = HOUR_DIR / path.name.replace("_phasors.npz", "_high.npz")
        if part.exists():                                        # each hour is cached: a crash loses one hour only
            per_hour.append(dict(np.load(part, allow_pickle=True)))
            continue
        X = npz_member_memmap(path, "X")
        Xmin = np.zeros((X.shape[0], 6, 191), np.complex64)     # Hour needs only bins 10 (50 Hz) and 190
        Xmin[:, :, sw.B1], Xmin[:, :, 190] = X[:, :, sw.B1], X[:, :, 190]
        del X
        hr = sw.Hour(sw.hour_label(path), np.load(path)["t_ms"], Xmin)
        on_ok = {hr.close_index(x) for x in whole.get(hr.label, set())}
        st = hour_stats(raw_path(path), hr, on_ok)
        st["label"] = hr.label
        np.savez(part, **st)
        per_hour.append(st)
        print(f"{hr.label}: {len(st['kinds'])} steps, {st['n_cycles']} cycles", flush=True)
        del hr, Xmin
    out = {"labels": np.array([d["label"] for d in per_hour])}
    for key in ("dV", "NI", "dVs", "NIs", "kinds"):
        out[key] = np.concatenate([d[key] for d in per_hour])
    for key in ("ols_num", "ols_den", "iv1_num", "iv1_den", "iv2_num", "iv2_den", "ipow", "cycle_ratio"):
        out[key] = np.stack([d[key] for d in per_hour])
    out["n_cycles"] = np.array([d["n_cycles"] for d in per_hour])
    np.savez(CACHE, **out)
    return out


# ---------------------------------------------------------------- stage 2
def z_sub(dVs, NIs):
    """Least-squares Z over steps and the three bins of each harmonic subgroup (S4)."""
    return (dVs * NIs.conj()).sum((0, 2)) / (np.abs(NIs) ** 2).sum((0, 2))


def z_sub_sd(dVs, NIs, n=500, seed=1):
    rng = np.random.default_rng(seed)
    b = np.array([z_sub(dVs[j], NIs[j]) for j in (rng.integers(0, len(dVs), len(dVs)) for _ in range(n))])
    return np.sqrt(b.real.var(0) + b.imag.var(0))


def band_z(Z, rel):
    """Z at the band centres from the reliable harmonics (complex linear interpolation, no extrapolation)."""
    Zb = np.full((N_BANDS, 3), np.nan + 0j)
    for p in range(3):
        fz = 50 * HARM[rel[:, p]]
        if len(fz) < 2:
            continue
        ok = (BAND_C >= fz.min()) & (BAND_C <= fz.max())
        Zb[ok, p] = sw.interp_complex(BAND_C[ok], fz, Z[rel[:, p], p])
    return Zb


def verdicts(pred, meas, usable):
    """P1 (direction in 3.4-4 kHz) and P2 (shape over all usable bands) for one phase."""
    kb = [k for k in KIT_BANDS if usable[k]]
    m = float(np.median(meas[KIT_BANDS]))
    if kb:
        p = float(np.median(pred[kb]))
        p1 = "yon tutuyor" if (m > 1 and p > 1) or (m < 1 and p < 1) else "yon tutmuyor"
        gap = abs(np.log(p) - np.log(m))
    else:
        p, p1, gap = np.nan, "test edilemedi", np.nan
    lp, lm = np.log(pred[usable]), np.log(meas[usable])
    corr = float(np.corrcoef(lp, lm)[0, 1]) if usable.sum() >= 3 else np.nan
    sign = float(np.mean(np.sign(lp) == np.sign(lm))) if usable.sum() else np.nan
    p2 = ("destekleniyor" if corr >= 0.5 and sign >= 0.7 else "kismen" if corr >= 0.2 else "desteklenmiyor")
    return dict(meas_kit_band=m, pred_kit_band=p, P1=p1, P1_log_gap=gap, kit_bands_used=len(kb),
                n_bands=int(usable.sum()), corr=corr, sign_share=sign, P2=p2)


def main():
    D = gather()
    import analysis_notch as an
    C = an.capacitance(an.gather()["caps"].sum(0))                       # main-chain capacitance per phase
    w_c = 2 * np.pi * BAND_C
    Yc = 1j * w_c[:, None] * C[None, :]

    # --- Z (Switch), item 4
    Z, Zsd = sw.z_ls(D["dV"], D["NI"]), sw.z_ls_sd(D["dV"], D["NI"])
    rel = (Zsd / np.abs(Z) < 0.3) & (HARM % 3 != 0)[:, None]
    Zb = band_z(Z, rel)

    # --- Y (Listen), item 6
    S = {k: D[k].sum(0) for k in ("ols_num", "ols_den", "iv1_num", "iv1_den", "iv2_num", "iv2_den", "ipow")}
    Y = -S["ols_num"] / S["ols_den"]
    Yiv = {L: -S[f"iv{L}_num"] / S[f"iv{L}_den"] for L in LAGS}
    yrel = np.ones_like(Y, bool)
    for Yl in Yiv.values():
        yrel &= np.abs(Yl - Y) / np.abs(Y) < 0.1
    u = 1 - np.abs(Y) ** 2 * S["ols_den"] / S["ipow"]                     # S3

    # --- prediction and measurement, items 9-10
    pred = sw.ratio_prediction(Zb, Y, Yc)
    meas = np.exp(np.log(D["cycle_ratio"]).mean(0))                     # (35, 3)
    usable = yrel & np.isfinite(Zb)

    n_rel = rel.sum(0)
    G0 = bool(n_rel[0] >= 15 and usable[:, 0].sum() >= 8)
    print(f"steps {len(D['kinds'])} (OFF {np.sum(D['kinds'] == 'OFF')}, ON0 {np.sum(D['kinds'] == 'ON0')}), "
          f"cycles {int(D['n_cycles'].sum())}")
    print(f"reliable harmonics 2050-9000 Hz per phase: {n_rel.tolist()} of {int((HARM % 3 != 0).sum())} non-triplen")
    print(f"bands with reliable Y and defined Z per phase: {usable.sum(0).tolist()} of {N_BANDS}")
    print(f"G0 (phase a: >= 15 harmonics and >= 8 bands): {'GECER' if G0 else 'GECMEZ'}")

    rows = [dict(f_hz=50 * h, h=h, **{f"Z_{ph}_ohm": abs(Z[k, p]) for p, ph in enumerate("abc")},
                 **{f"Zang_{ph}_deg": np.degrees(np.angle(Z[k, p])) for p, ph in enumerate("abc")},
                 **{f"Zrelsd_{ph}": Zsd[k, p] / abs(Z[k, p]) for p, ph in enumerate("abc")},
                 **{f"rel_{ph}": bool(rel[k, p]) for p, ph in enumerate("abc")}) for k, h in enumerate(HARM)]
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "high_band_harmonics.csv", index=False, float_format="%.4g")
    bands = pd.DataFrame({"f_center_hz": BAND_C,
                          **{f"Y_{ph}_mS": 1000 * np.abs(Y[:, p]) for p, ph in enumerate("abc")},
                          **{f"Yang_{ph}_deg": np.degrees(np.angle(Y[:, p])) for p, ph in enumerate("abc")},
                          **{f"yrel_{ph}": yrel[:, p] for p, ph in enumerate("abc")},
                          **{f"Zb_{ph}_ohm": np.abs(Zb[:, p]) for p, ph in enumerate("abc")},
                          **{f"Zbang_{ph}_deg": np.degrees(np.angle(Zb[:, p])) for p, ph in enumerate("abc")},
                          **{f"ZNY_dist_{ph}": np.abs(1 + Zb[:, p] * sw.N_INV * Y[:, p]) for p, ph in enumerate("abc")},
                          **{f"pred_{ph}": np.where(usable[:, p], pred[:, p], np.nan) for p, ph in enumerate("abc")},
                          **{f"meas_{ph}": meas[:, p] for p, ph in enumerate("abc")},
                          **{f"u_{ph}": u[:, p] for p, ph in enumerate("abc")}})
    bands.to_csv(RESULTS / "high_band_bands.csv", index=False, float_format="%.4g")

    summary = [dict(row="G0", value="GECER" if G0 else "GECMEZ", n_rel_harm_a=int(n_rel[0]),
                    n_bands_a=int(usable[:, 0].sum()))]
    print("\nmeasured ON/OFF ratio, phase a, 3.4-4 kHz bands:", np.round(meas[KIT_BANDS, 0], 3).tolist())
    if G0:
        for p, ph in enumerate("abc"):
            v = verdicts(pred[:, p], meas[:, p], usable[:, p])
            tag = "P1/P2" if p == 0 else "S1"
            print(f"{tag} phase {ph}: {v}")
            summary.append(dict(row=f"{tag}_{ph}", **v))
        # S2 mechanism at 3.4-4 kHz, phase a
        for k in KIT_BANDS:
            print(f"S2 {BAND_C[k]} Hz phase a: Z {np.abs(Zb[k, 0]):.3f} Ohm {np.degrees(np.angle(Zb[k, 0])):+.0f} deg, "
                  f"Y {1000*np.abs(Y[k, 0]):.1f} mS {np.degrees(np.angle(Y[k, 0])):+.0f} deg (reliable {yrel[k, 0]}), "
                  f"|1+ZNY| {np.abs(1 + Zb[k, 0] * sw.N_INV * Y[k, 0]):.3f}, u {u[k, 0]:.2f}")
        ok = usable[:, 0]
        if ok.any():
            kmin = np.flatnonzero(ok)[np.argmin(np.abs(1 + Zb[ok, 0] * sw.N_INV * Y[ok, 0]))]
            print(f"S2 closest approach of ZNY to -1 (phase a): {BAND_C[kmin]} Hz, "
                  f"|1+ZNY| {np.abs(1 + Zb[kmin, 0] * sw.N_INV * Y[kmin, 0]):.3f}")
            summary.append(dict(row="S2_min_dist_a", value=BAND_C[kmin]))
        # S4 subgroup sensitivity
        Zs, Zssd = z_sub(D["dVs"], D["NIs"]), z_sub_sd(D["dVs"], D["NIs"])
        rels = (Zssd / np.abs(Zs) < 0.3) & (HARM % 3 != 0)[:, None]
        Zbs = band_z(Zs, rels)
        preds = sw.ratio_prediction(Zbs, Y, Yc)
        v = verdicts(preds[:, 0], meas[:, 0], yrel[:, 0] & np.isfinite(Zbs[:, 0]))
        print(f"S4 subgroup Z, phase a: reliable harmonics {int(rels[:, 0].sum())}; {v}")
        summary.append(dict(row="S4_a", **v))
        # S5 step kind
        for kind in ("OFF", "ON0"):
            m = D["kinds"] == kind
            Zk = band_z(sw.z_ls(D["dV"][m], D["NI"][m]), rel)
            print(f"S5 {kind} steps, phase a, 3.4-4 kHz: " + ", ".join(
                f"{BAND_C[k]} Hz {np.abs(Zk[k, 0]):.3f} Ohm {np.degrees(np.angle(Zk[k, 0])):+.0f} deg" for k in KIT_BANDS))
    # S6 below 350 Hz (computed earlier by the main chain; information only)
    nb = pd.read_csv(RESULTS / "notch_pooled.csv")
    low = nb[nb.f_hz <= 350]
    print(f"S6 (precomputed main chain, f <= 350 Hz, phase a): median pred {low.pred_a.median():.3f}, "
          f"median KIT {low.kit_a.median():.3f}")
    summary.append(dict(row="S6_a", value=f"pred {low.pred_a.median():.3f} KIT {low.kit_a.median():.3f}"))
    pd.DataFrame(summary).to_csv(RESULTS / "high_band_summary.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    if sys.platform == "win32":                                  # stage 1 reads 26 GB: stay out of the user's way
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    main()
