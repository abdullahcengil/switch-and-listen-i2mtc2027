"""Physics-structured Gaussian-process identification of the grid impedance Z(f) and the inverter admittance Y(f).

Pre-registered in preregistrations/INDEX.md (rules G1-G10 frozen with this code in commit 26c9fc3; decision
K0 = A, the GP chain is the paper's main estimator, committed before the first --run on field data).

Model (one per side and phase): a Bayesian linear model over a dictionary of causal circuit responses
    X(f) = a + j (f / 1 kHz) b + sum_k w_k / (1 + j Q (f / f_k - f_k / f)),   f_k = 300, 325, ..., 3000 Hz,
with real weights a ~ N(0, s_a^2), b ~ N(0, s_b^2), w_k ~ N(0, s^2). The resonance term is a parallel R-L-C tank
when X is an impedance and a series R-L-C branch when X is an admittance, so both sides share one prior family and
every sample is a sum of causal (Kramers-Kronig consistent) circuit responses. Equivalently: a Gaussian process
with the kernel k(f, f') = s_a^2 + s_b^2 f f' + s^2 sum_k phi_k(f) phi_k(f')* ("Bayesian vector fitting" with fixed
poles). Hyperparameters (s_a, s_b, s, Q and a jitter s_j added to the measurement covariance) by type-II maximum
likelihood on the Z (or Y) points only; never on a voltage ratio.

Data: Z = least-squares impedance at the 17 non-triplen harmonics 250-1450 Hz from the 128 whole-plant steps,
each with its 2x2 (Re, Im) bootstrap covariance over steps; Y = lag-1 instrumental-variable admittance at every
non-triplen 25 Hz frequency 250-1500 Hz (harmonics and interharmonic groups), with its 2x2 bootstrap covariance
over the 16 hours.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))

FK = np.arange(300, 3001, 25, dtype=float)       # fixed resonance frequencies of the dictionary
F_REF = 1000.0
BOUNDS = {"log_sa": (-9, 3), "log_sb": (-9, 3), "log_s": (-9, 3), "log_Q": (np.log(0.5), np.log(20)),
          "log_sj": (-12, 1)}                  # log of (scale-normalised) hyperparameters
N_STARTS = 24


def basis(f, Q):
    """Complex design matrix (n_f, 2 + n_k): [1, j f/F_REF, phi_k(f)]."""
    f = np.asarray(f, float)[:, None]
    phi = 1.0 / (1.0 + 1j * Q * (f / FK[None, :] - FK[None, :] / f))
    return np.hstack([np.ones((len(f), 1)), 1j * f / F_REF, phi])


def _real_rows(B):
    """Stack real and imaginary parts: (2 n, D) for real weights."""
    return np.vstack([B.real, B.imag])


def _stack(y):
    return np.concatenate([y.real, y.imag])


def _noise(cov):
    """cov: (n, 2, 2) covariance of (Re, Im) per point -> (2n, 2n) in the stacked order [Re..., Im...]."""
    n = len(cov)
    S = np.zeros((2 * n, 2 * n))
    i = np.arange(n)
    S[i, i] = cov[:, 0, 0]; S[i + n, i + n] = cov[:, 1, 1]
    S[i, i + n] = cov[:, 0, 1]; S[i + n, i] = cov[:, 1, 0]
    return S


class Side:
    """Bayesian linear model of one complex frequency response (Z or Y) of one phase."""

    def __init__(self, f, y, cov, scale=None):
        self.f, self.y, self.cov = np.asarray(f, float), np.asarray(y, complex), np.asarray(cov, float)
        self.scale = float(np.median(np.abs(self.y))) if scale is None else scale
        self.yr = _stack(self.y) / self.scale
        self.Sn = _noise(self.cov) / self.scale ** 2

    # ---------------------------------------------------------------- marginal likelihood
    def _prior_var(self, th):
        sa, sb, s = np.exp(th[0]), np.exp(th[1]), np.exp(th[2])
        return np.r_[sa ** 2, sb ** 2, np.full(len(FK), s ** 2)]

    def neg_log_ml(self, th, rows=None):
        Q, sj = np.exp(th[3]), np.exp(th[4])
        P = _real_rows(basis(self.f, Q))
        y, Sn = self.yr, self.Sn
        if rows is not None:
            P, y, Sn = P[rows], y[rows], Sn[np.ix_(rows, rows)]
        K = (P * self._prior_var(th)) @ P.T + Sn + sj ** 2 * np.eye(len(y))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10
        a = np.linalg.solve(L, y)
        return 0.5 * a @ a + np.log(np.diag(L)).sum() + 0.5 * len(y) * np.log(2 * np.pi)

    def fit(self, rows=None, seed=0):
        rng = np.random.default_rng(seed)
        lo = np.array([b[0] for b in BOUNDS.values()]); hi = np.array([b[1] for b in BOUNDS.values()])
        best = None
        for k in range(N_STARTS):
            x0 = lo + (hi - lo) * rng.uniform(0.2, 0.8, len(lo))
            r = minimize(self.neg_log_ml, x0, args=(rows,), method="L-BFGS-B", bounds=list(zip(lo, hi)))
            if best is None or r.fun < best.fun:
                best = r
        self.th = best.x
        self.at_bound = [name for name, v, (l, h) in zip(BOUNDS, best.x, BOUNDS.values())
                         if min(v - l, h - v) < 1e-3]
        self.nlml = float(best.fun)
        return self

    # ---------------------------------------------------------------- posterior
    def posterior(self, rows=None, sj_in_noise=True):
        """Posterior mean and covariance of the real weights (scale-normalised)."""
        Q, sj = np.exp(self.th[3]), np.exp(self.th[4])
        P = _real_rows(basis(self.f, Q))
        y, Sn = self.yr, self.Sn
        if rows is not None:
            P, y, Sn = P[rows], y[rows], Sn[np.ix_(rows, rows)]
        Sn = Sn + (sj ** 2 * np.eye(len(y)) if sj_in_noise else 0)
        Sw = self._prior_var(self.th)
        Kinv = np.linalg.inv(Sn)
        A = P.T @ Kinv @ P + np.diag(1 / Sw)
        C = np.linalg.inv(A)
        C = 0.5 * (C + C.T)
        m = C @ P.T @ Kinv @ y
        return m, C

    def predict(self, f_new, n_samples=0, rows=None, seed=1):
        """Posterior mean (complex) at f_new and optionally samples (n_samples, len(f_new))."""
        m, C = self.posterior(rows)
        B = basis(f_new, np.exp(self.th[3]))
        mean = self.scale * (B @ m)
        if not n_samples:
            return mean
        rng = np.random.default_rng(seed)
        W = rng.multivariate_normal(m, C, size=n_samples, method="cholesky")
        return mean, self.scale * (W @ B.T)

    def predict_cov(self, f_new, rows=None):
        """(Re, Im) 2x2 posterior covariance of X(f) at each f_new."""
        m, C = self.posterior(rows)
        R = _real_rows(basis(f_new, np.exp(self.th[3])))
        n = len(f_new)
        V = R @ C @ R.T * self.scale ** 2
        out = np.zeros((n, 2, 2))
        i = np.arange(n)
        out[:, 0, 0] = V[i, i]; out[:, 1, 1] = V[i + n, i + n]; out[:, 0, 1] = V[i, i + n]; out[:, 1, 0] = V[i + n, i]
        return out


def loho(side: Side):
    """Leave-one-harmonic-out with hyperparameters fixed: standardized squared error (chi-square, 2 dof) and
    |error| of the GP; |error| of linear interpolation between the remaining points (inner points only)."""
    n = len(side.f)
    out = []
    for i in range(1, n - 1):
        keep = np.r_[np.arange(i), np.arange(i + 1, n)]
        rows = np.r_[keep, keep + n]
        mu = side.predict(side.f[[i]], rows=rows)[0]
        V = side.predict_cov(side.f[[i]], rows=rows)[0] + side.cov[i] + np.exp(side.th[4]) ** 2 * side.scale ** 2 * np.eye(2)
        e = np.array([side.y[i].real - mu.real, side.y[i].imag - mu.imag])
        chi2 = float(e @ np.linalg.solve(V, e))
        lin = np.interp(side.f[i], side.f[keep], side.y[keep].real) + 1j * np.interp(side.f[i], side.f[keep], side.y[keep].imag)
        out.append(dict(f=side.f[i], chi2=chi2, inside90=chi2 < 4.605, err_gp=abs(side.y[i] - mu),
                        err_lin=abs(side.y[i] - lin)))
    return out


# ---------------------------------------------------------------------------------------------- self-test
def _selftest():
    """Synthetic known answer: a grid (R + jwL) || C with a resonance near 1.1 kHz, observed at the 17
    non-triplen harmonics with realistic noise; the GP must recover the curve between the harmonics."""
    rng = np.random.default_rng(3)
    f = np.array([250, 350, 400, 500, 550, 650, 700, 800, 850, 950, 1000, 1100, 1150, 1250, 1300, 1400, 1450], float)
    w = 2 * np.pi
    Rg, Lg, Cg = 0.10, 0.125e-3, 165e-6
    Ztrue = lambda ff: 1 / (1 / (Rg + 1j * w * ff * Lg) + 1j * w * ff * Cg)
    sd = 0.03 + 0.05 * np.abs(Ztrue(f))
    cov = np.zeros((len(f), 2, 2)); cov[:, 0, 0] = cov[:, 1, 1] = (sd / np.sqrt(2)) ** 2
    y = Ztrue(f) + (rng.normal(0, 1, len(f)) + 1j * rng.normal(0, 1, len(f))) * sd / np.sqrt(2)
    side = Side(f, y, cov).fit()
    fg = np.arange(250, 1451, 25.0)
    mean, S = side.predict(fg, n_samples=500)
    lo, hi = np.percentile(np.abs(S), [5, 95], axis=0)
    inside = np.mean((np.abs(Ztrue(fg)) >= lo) & (np.abs(Ztrue(fg)) <= hi))
    lin = np.interp(fg, f, y.real) + 1j * np.interp(fg, f, y.imag)
    fres = fg[np.argmax(np.abs(S), axis=1)]
    print(f"self-test: hyper {np.round(np.exp(side.th), 4).tolist()} at bound {side.at_bound}")
    print(f"  |Z| 90 % band covers truth at {inside:.0%} of 25-Hz points; mean |err| GP "
          f"{np.mean(np.abs(mean - Ztrue(fg))):.4f} vs linear {np.mean(np.abs(lin - Ztrue(fg))):.4f} ohm")
    print(f"  resonance (max |Z|) median {np.median(fres):.0f} Hz, 90 % [{np.percentile(fres, 5):.0f}, "
          f"{np.percentile(fres, 95):.0f}]; true {fg[np.argmax(np.abs(Ztrue(fg)))]:.0f} Hz")
    L = loho(side)
    print(f"  LOHO: inside 90 % {np.mean([r['inside90'] for r in L]):.0%}, mean |err| GP "
          f"{np.mean([r['err_gp'] for r in L]):.4f} vs linear {np.mean([r['err_lin'] for r in L]):.4f}")


# ---------------------------------------------------------------------------------------------- field data
N_SAMPLES, B_BOOT, SEED = 1000, 500, 1
ALPHA = 0.10                                     # 90 % intervals


def field_inputs(c):
    """Z points (17 non-triplen harmonics 250-1450 Hz, LS over the 128 steps, bootstrap 2x2 covariance over steps)
    and Y points (lag-1 IV at non-triplen 25-Hz frequencies 250-1500 Hz, bootstrap 2x2 covariance over hours)."""
    import analysis_notch as an
    import switching as sw
    h = np.array(an.HARM)
    kz = (h % 3 != 0) & (50 * h >= 250) & (50 * h <= 1450)
    fz = 50.0 * h[kz]
    dV, NI = c.D["dV"][:, kz], c.D["NI"][:, kz]
    Z = sw.z_ls(dV, NI)
    rng = np.random.default_rng(SEED)
    bz = np.array([sw.z_ls(dV[j], NI[j]) for j in (rng.integers(0, len(dV), len(dV)) for _ in range(B_BOOT))])
    F = an.F_ALL
    ky = (F >= 250) & (F <= 1500) & ~((F % 50 == 0) & ((F // 50) % 3 == 0))
    fy = F[ky].astype(float)
    S = c.D["sums"][:, :, ky]                                   # (hours, 6, nf, 3): ols_num, ols_den, iv1_num, iv1_den, ...
    Yiv = lambda s: -s[:, 2].sum(0) / s[:, 3].sum(0)
    Y = Yiv(S)
    rng = np.random.default_rng(SEED)
    by = np.array([Yiv(S[rng.integers(0, len(S), len(S))]) for _ in range(B_BOOT)])

    def cov2(b):                                                # (B, n, 3) complex -> (n, 3, 2, 2)
        re, im = b.real, b.imag
        out = np.empty(b.shape[1:] + (2, 2))
        out[..., 0, 0] = re.var(0); out[..., 1, 1] = im.var(0)
        out[..., 0, 1] = out[..., 1, 0] = ((re - re.mean(0)) * (im - im.mean(0))).mean(0)
        return out
    return fz, Z, cov2(bz), fy, Y, cov2(by)


def main(dry=False):
    import analysis_notch as an
    c = an.compute(verbose=False)
    fz, Z, Zcov, fy, Y, Ycov = field_inputs(c)
    print(f"inputs: Z at {len(fz)} harmonics {fz.astype(int).tolist()}; Y at {len(fy)} frequencies "
          f"({int((fy % 50 == 0).sum())} harmonics, {int((fy % 50 != 0).sum())} interharmonic groups)")
    if dry:
        return
    import pandas as pd
    import switching as sw
    RES = sw.ROOT / "results"
    F = an.F_ALL.astype(float)
    grid = (F >= 250) & (F <= 1500)
    fg = F[grid]
    Yc = 1j * 2 * np.pi * fg[:, None] * c.C[None, :]
    N = sw.N_INV
    ratio = lambda Zx, Yx, Ycx: np.abs((1 + Zx * N * Ycx) / (1 + Zx * N * Yx))

    sides, rows_h = {}, []
    for p in range(3):
        sz = Side(fz, Z[:, p], Zcov[:, p]).fit(seed=p)
        sy = Side(fy, Y[:, p], Ycov[:, p]).fit(seed=10 + p)
        hy = fy % 50 == 0                                         # named sensitivity: Y from harmonics only
        syh = Side(fy[hy], Y[hy, p], Ycov[hy, p]).fit(seed=20 + p)
        sides[p] = (sz, sy, syh)
        for name, s in (("Z", sz), ("Y", sy), ("Y_harmonics_only", syh)):
            rows_h.append(dict(side=name, phase="abc"[p], **{k: float(np.exp(v)) for k, v in zip(
                ("s_a", "s_b", "s", "Q", "s_j"), s.th)}, scale=s.scale, at_bound=";".join(s.at_bound), nlml=s.nlml))
    Zm = np.stack([sides[p][0].predict(fg) for p in range(3)], 1)
    Ym = np.stack([sides[p][1].predict(fg) for p in range(3)], 1)
    Ymh = np.stack([sides[p][2].predict(fg) for p in range(3)], 1)
    Zs = np.stack([sides[p][0].predict(fg, N_SAMPLES, seed=100 + p)[1] for p in range(3)], 2)   # (S, nf, 3)
    Ys = np.stack([sides[p][1].predict(fg, N_SAMPLES, seed=200 + p)[1] for p in range(3)], 2)
    pred = ratio(Zm, Ym, Yc)                                      # point prediction from the posterior means
    ps = ratio(Zs, Ys, Yc[None])
    lo, hi = np.percentile(ps, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)], axis=0)

    # ---- comparison with KIT (phase a), exactly as the paper scores it
    kit = c.kit[grid]
    ih = (fg >= 700) & (fg <= 1250) & (fg % 50 != 0)
    hb = (fg >= 700) & (fg <= 1250) & (fg % 50 == 0)
    s_ih, s_h = an.score(pred[:, 0], kit, ih), an.score(pred[:, 0], kit, hb)
    notch_meas = fg[ih][np.nanargmin(kit[ih])]
    notch_s = fg[ih][np.argmin(ps[:, ih, 0], axis=1)]
    corr_s = np.array([np.corrcoef(np.log(ps[k, ih, 0]), np.log(kit[ih]))[0, 1] for k in range(N_SAMPLES)])
    inside = (kit[ih] >= lo[ih, 0]) & (kit[ih] <= hi[ih, 0])
    pb = pd.read_csv(RES / "prediction_band.csv").set_index("f_hz")
    pb.index = pb.index.astype(float)
    pbi = pb.loc[fg[ih]]
    overlap_gp = (pbi.kit_hi.values >= lo[ih, 0]) & (pbi.kit_lo.values <= hi[ih, 0])
    overlap_old = (pbi.kit_hi.values >= pbi.band_lo.values) & (pbi.kit_lo.values <= pbi.band_hi.values)

    def interval_score(l, u, y):
        return np.mean((u - l) + 2 / ALPHA * (l - y) * (y < l) + 2 / ALPHA * (y - u) * (y > u))
    is_gp = interval_score(lo[ih, 0], hi[ih, 0], kit[ih])
    is_old = interval_score(pbi.band_lo.values, pbi.band_hi.values, kit[ih])
    flank = "kept" if inside.sum() >= 9 else "dropped" if inside.sum() <= 6 else "partly"

    # ---- Table I rows (same scoring)
    lin_Z, rlc_Y = c.Zi[grid], c.Ym[grid]
    variants = [("GP Z / GP Y (main candidate)", pred[:, 0]),
                ("linear Z / RLC Y (paper chain)", c.pred[grid][:, 0]),
                ("GP Z / RLC Y", ratio(Zm, rlc_Y, Yc)[:, 0]),
                ("linear Z / GP Y", ratio(lin_Z, Ym, Yc)[:, 0]),
                ("GP Z / GP Y from harmonics only (sensitivity)", ratio(Zm, Ymh, Yc)[:, 0])]
    trows = []
    for name, pr in variants:
        s = an.score(pr, kit, ih)
        trows.append(dict(variant=name, r2_log=s["r2"], corr=s["corr"], median_abs_err=s["med_abs_err"],
                          notch_min_hz=int(fg[ih][np.argmin(pr[ih])]), pred_975=float(pr[fg == 975][0])))

    # ---- diagnostics that use no ratio
    L = [dict(phase="abc"[p], **r) for p in range(3) for r in loho(sides[p][0])]
    fr = np.arange(800, 1401, 5.0)
    fres = {}
    npass_z, npass_y, npass_band = [], [], []
    for p in range(3):
        _, S5 = sides[p][0].predict(fr, N_SAMPLES, seed=300 + p)
        fres[p] = fr[np.argmax(np.abs(S5), axis=1)]
        npass_z.append(float(np.mean((Zs[:, (fg <= 1450), p].real < 0).any(axis=1))))
        npass_band.append(float(np.mean(Zs[:, (fg >= 700) & (fg <= 1250), p].real < 0)))
        npass_y.append(float(np.mean((Ys[:, :, p].real < 0).any(axis=1))))
    sz = sides[0][0]                                              # Kramers-Kronig check, phase a: fit Re Z, predict Im Z
    n = len(fz)
    m_re = sz.predict(fz, rows=np.arange(n))
    V_re = sz.predict_cov(fz, rows=np.arange(n))
    zim = (Z[:, 0].imag - m_re.imag) / np.sqrt(V_re[:, 1, 1] + Zcov[:, 0, 1, 1])
    kk_inside = float(np.mean(np.abs(zim) < 1.645))

    summ = [("corr_ih", s_ih["corr"]), ("r2_ih", s_ih["r2"]), ("med_err_ih", s_ih["med_abs_err"]),
            ("log_bias_ih", s_ih["log_bias"]), ("r2_h", s_h["r2"]), ("corr_h", s_h["corr"]),
            ("notch_pred_hz", float(fg[ih][np.argmin(pred[ih, 0])])), ("notch_meas_hz", float(notch_meas)),
            ("notch_share", float(np.mean(notch_s == notch_meas))),
            ("corr_lo", float(np.percentile(corr_s, 5))), ("corr_hi", float(np.percentile(corr_s, 95))),
            ("band_median_pred", float(np.median(pred[ih, 0]))), ("band_median_meas", float(np.nanmedian(kit[ih]))),
            ("coverage_ih", int(inside.sum())), ("n_ih", int(ih.sum())), ("overlap_gp", int(overlap_gp.sum())),
            ("overlap_old", int(overlap_old.sum())), ("interval_score_gp", is_gp), ("interval_score_old", is_old),
            ("band_width_median", float(np.median(hi[ih, 0] - lo[ih, 0]))), ("flank_explanation", flank),
            ("loho_inside90", float(np.mean([r["inside90"] for r in L]))),
            ("loho_err_gp", float(np.mean([r["err_gp"] for r in L]))),
            ("loho_err_lin", float(np.mean([r["err_lin"] for r in L]))), ("kk_inside90_a", kk_inside)]
    for p in range(3):
        summ += [(f"fres_med_{'abc'[p]}", float(np.median(fres[p]))), (f"fres_lo_{'abc'[p]}", float(np.percentile(fres[p], 5))),
                 (f"fres_hi_{'abc'[p]}", float(np.percentile(fres[p], 95))),
                 (f"nonpassive_Z_{'abc'[p]}", npass_z[p]), (f"nonpassive_Y_{'abc'[p]}", npass_y[p]),
                 (f"nonpassive_Z_band_{'abc'[p]}", npass_band[p])]
    pd.DataFrame(summ, columns=["quantity", "value"]).to_csv(RES / "gp_summary.csv", index=False)
    pd.DataFrame(trows).to_csv(RES / "gp_variants.csv", index=False, float_format="%.4f")
    pd.DataFrame(L).to_csv(RES / "gp_loho.csv", index=False, float_format="%.4g")
    pd.DataFrame(rows_h).to_csv(RES / "gp_hyper.csv", index=False, float_format="%.4g")
    out = {"f_hz": fg, "kit_a": kit}
    for p, ph in enumerate("abc"):
        Zlo, Zhi = np.percentile(np.abs(Zs[:, :, p]), [5, 95], axis=0)
        Ylo, Yhi = np.percentile(np.abs(Ys[:, :, p]), [5, 95], axis=0)
        out.update({f"Z_{ph}_ohm": np.abs(Zm[:, p]), f"Zang_{ph}_deg": np.degrees(np.angle(Zm[:, p])),
                    f"Z_{ph}_lo": Zlo, f"Z_{ph}_hi": Zhi, f"Y_{ph}_mS": 1e3 * np.abs(Ym[:, p]),
                    f"Yang_{ph}_deg": np.degrees(np.angle(Ym[:, p])), f"Y_{ph}_lo": 1e3 * Ylo, f"Y_{ph}_hi": 1e3 * Yhi,
                    f"pred_{ph}": pred[:, p], f"pred_{ph}_lo": lo[:, p], f"pred_{ph}_hi": hi[:, p]})
    pd.DataFrame(out).to_csv(RES / "gp_identification.csv", index=False, float_format="%.4g")
    for k, v in summ:
        print(f"  {k:22s} {v}")
    print(pd.DataFrame(trows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    elif "--dry" in sys.argv:
        main(dry=True)
    elif "--run" in sys.argv:                  # only after preregistrations/INDEX.md is committed
        main()
    else:
        print("usage: --selftest | --dry | --run")
