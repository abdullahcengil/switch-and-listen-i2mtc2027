"""Switching-experiment toolkit on the raw 200 ms phasors (data/processed/*_phasors.npz).

KIT switches the PV plant on a fixed 12-minute schedule. Inverter 3 is measured (V and I);
the other three inverters are not measured and do not always switch together with it (their
15 s power logs decide which ON events are whole-plant steps, see analysis_switching.py).

Conventions
  * Phasors are peak-amplitude complex spectra, 5 Hz bins (bin b = 5 b Hz), channels
    0-2 = phase voltages a, b, c; 3-5 = inverter-3 currents (generator convention).
  * `rotated` expresses bin b of every window in its own phase's fundamental frame,
    multiplying by exp(-j (b/10) phi_1). This cancels window-timing jitter, so harmonic
    phasors are comparable across windows; V and I get the same rotation, so I/V is unaffected.
  * Switching steps (`step_dv_i`) use the source frame instead: phi = angle(V_1 - Z_1 N_INV I_1),
    Z_1 per phase from results/source_frame_z1.json (written by source_frame.py). A step that
    changes the fundamental current moves phi_1 by about Im(Z_1 N dI_1)/|V_1|, h times as much at
    harmonic h; the source phase does not move (pre-registration
    preregistrations/INDEX.md). Admittance sums keep the V_1 frame.
  * Thevenin grid at the point of connection: V = V_s + Z I_pv, I_pv ~= N_INV I_3.
  * Admittance in load convention: I_3 = E - Y V.
  * With the relay open the sensor still carries a small capacitive current (about 1.5 uF per
    phase, 0.1 A at 50 Hz: the inverter's grid-side filter capacitors, admittance Y_c). It is
    present in both states, so a step changes the plant current by N_INV (I_with - I_without)
    and V_on / V_off = (1 + Z N_INV Y_c) / (1 + Z N_INV Y).
"""
from __future__ import annotations

import glob
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
N_INV = 4
B1 = 10                        # 50 Hz bin
W = 10                         # 2 s averaging on each side of a switching step
PERIOD_S = 720                 # KIT on/off schedule
STEP_Z1_FILE = ROOT / "results" / "source_frame_z1.json"


def _load_step_z1():
    """Z_1 per phase for the source frame of the switching steps, or None (V_1 frame)."""
    if not STEP_Z1_FILE.exists():
        return None
    import json
    d = json.loads(STEP_Z1_FILE.read_text())
    return np.array([complex(d[f"R1_{ph}"], d[f"X1_{ph}"]) for ph in "abc"])


STEP_Z1 = _load_step_z1()      # source_frame.py sets it to None for the V_1-frame baseline


def hour_files() -> list[Path]:
    return [Path(p) for p in sorted(glob.glob(str(PROCESSED / "*_phasors.npz")))]


def hour_label(path: Path) -> str:
    stem = path.name.split("_T")[1][:13]            # 20240920-1100
    return f"{stem[:4]}-{stem[4:6]}-{stem[6:8]} {stem[9:11]}:00"


def bins_for(f: int) -> list[int]:
    """Harmonic bin, or the interharmonic group without the bins next to the harmonics."""
    return [f // 5] if f % 50 == 0 else list(range((f - 25) // 5 + 2, (f + 25) // 5 - 1))


@dataclass
class Hour:
    label: str
    t_ms: np.ndarray
    X: np.ndarray
    I1: np.ndarray = field(init=False)                        # mean fundamental current, A rms
    I950: np.ndarray = field(init=False)                      # mean 950 Hz current, A rms
    on: list = field(init=False)                              # (i_close, i_ramp)
    off: list = field(init=False)                             # i

    def __post_init__(self):
        A = np.abs(self.X) / np.sqrt(2)
        self.I1 = A[:, 3:6, B1].mean(1)
        self.I950 = A[:, 3:6, 190].mean(1)
        n = len(self.I1)
        self.on, self.off = [], []
        for i in range(60, n - 120):
            if self.I950[i] > 0.03 and (self.I950[i - 50:i] < 0.03).all():
                self.on.append((i, i + 2 + int(np.argmax(self.I1[i + 2:] > 0.3))))
            if self.I1[i] < 0.5 and (self.I1[i - 50:i] > 0.5).all() and (self.I1[i + 1:i + 50] < 0.5).all():
                self.off.append(i)

    @property
    def s(self) -> np.ndarray:
        return (self.t_ms - self.t_ms[0]) / 1000

    def relay_open(self) -> np.ndarray:
        """No output and no 950 Hz inverter current: the relay is open (not the P~0 state)."""
        return (self.I1 < 0.3) & (self.I950 < 0.03)

    def steady_on(self) -> np.ndarray:
        """Inverter feeding, at least 20 s after any off window."""
        on = self.I1 > 0.5
        return on & (np.convolve(~on, np.ones(100), "full")[:len(on)] == 0)

    def steady_off(self) -> np.ndarray:
        """Relay open for at least the last 20 s."""
        off = self.relay_open()
        return off & (np.convolve(~off, np.ones(100), "full")[:len(off)] == 0)

    def rotated(self, b: int, Z1=None) -> tuple[np.ndarray, np.ndarray]:
        """Bin b in the V_1 frame, or with Z1 (per phase) in the source frame V_1 - Z1 N_INV I_1."""
        V1 = self.X[:, 0:3, B1]
        phi = np.angle(V1 if Z1 is None else V1 - Z1[None, :] * N_INV * self.X[:, 3:6, B1])
        r = np.exp(-1j * (b / 10) * phi)
        return self.X[:, 0:3, b] * r, self.X[:, 3:6, b] * r

    def group_rms(self, f: int) -> np.ndarray:
        """Voltage RMS of the harmonic bin or interharmonic group, (n, 3)."""
        return np.sqrt((np.abs(self.X[:, 0:3, bins_for(f)]) ** 2).sum(-1) / 2)

    def steps(self, on_ok=None) -> list[tuple[str, slice, slice]]:
        """(kind, windows with PV, windows without PV) for every whole-plant switching step.
        OFF: feeding -> off in one window. ON0: off -> relay closed at P~0 (before the ramp), only
        for the ON events whose close index is in `on_ok` (whole-plant events), if given."""
        out = [("OFF", slice(i - W - 1, i - 1), slice(i + 2, i + 2 + W)) for i in self.off]
        out += [("ON0", slice(i + 1, ip - 1), slice(i - W - 1, i - 1)) for i, ip in self.on
                if on_ok is None or i in on_ok]
        return out

    def close_index(self, t_s: float) -> int:
        """Index of the ON event closing at t_s (s after the hour's first window, as in the results
        CSV, which keeps four significant digits)."""
        i = min((i for i, _ in self.on), key=lambda i: abs(self.s[i] - t_s))
        assert abs(self.s[i] - t_s) < 1, (self.label, t_s)
        return i


def load_hours() -> list[Hour]:
    out = []
    for p in hour_files():
        P = np.load(p)
        out.append(Hour(hour_label(p), P["t_ms"], P["X"]))
    return out


# ---------------------------------------------------------------- grid impedance
def step_dv_i(hour: Hour, harmonics, on_ok=None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Per step, harmonic and phase: dV = V_with - V_without and the plant current change
    N_INV (I_with - I_without), each (n_steps, nh, 3). V = V_s + Z I_pv gives dV = Z N_INV dI_3.
    I_without is not zero: with the relay open the sensor still sees the filter capacitors.
    Source frame with STEP_Z1 (V_1 frame if it is None)."""
    steps = hour.steps(on_ok)
    dV = np.zeros((len(steps), len(harmonics), 3), complex)
    NI = np.zeros_like(dV)
    for k, h in enumerate(harmonics):
        V, I = hour.rotated(10 * h, STEP_Z1)
        for s, (_, w_pv, w_no) in enumerate(steps):
            dV[s, k] = V[w_pv].mean(0) - V[w_no].mean(0)
            NI[s, k] = N_INV * (I[w_pv].mean(0) - I[w_no].mean(0))
    return dV, NI, [k for k, _, _ in steps]


def cap_sums(hour: Hour, harmonics) -> tuple[np.ndarray, np.ndarray]:
    """Sums for the off-state admittance over steady relay-open windows, per harmonic and phase:
    no emission there, so I_3 = -Y_c V (regression through the origin): Y_c = -num / den."""
    s = hour.steady_off()
    num = np.zeros((len(harmonics), 3), complex)
    den = np.zeros((len(harmonics), 3))
    for k, h in enumerate(harmonics):
        V, I = hour.rotated(10 * h)
        num[k] = (I[s] * V[s].conj()).sum(0)
        den[k] = (np.abs(V[s]) ** 2).sum(0)
    return num, den


def fit_cap(f, Yc) -> np.ndarray:
    """Capacitance per phase from Y_c ~ j w C, least squares over the given frequencies."""
    w = 2 * np.pi * np.asarray(f, float)
    return (w[:, None] * Yc.imag).sum(0) / (w ** 2).sum()


def z_ls(dV: np.ndarray, NI: np.ndarray) -> np.ndarray:
    """Least-squares Z over steps (weights steps by their current, unlike a median of ratios)."""
    return (dV * NI.conj()).sum(0) / (np.abs(NI) ** 2).sum(0)


def z_ls_sd(dV: np.ndarray, NI: np.ndarray, n=500, seed=1) -> np.ndarray:
    """Bootstrap (over steps) standard deviation of the complex LS impedance."""
    rng = np.random.default_rng(seed)
    b = np.array([z_ls(dV[j], NI[j]) for j in (rng.integers(0, len(dV), len(dV)) for _ in range(n))])
    return np.sqrt(b.real.var(0) + b.imag.var(0))


def interp_complex(f_new, f, z) -> np.ndarray:
    return np.interp(f_new, f, z.real) + 1j * np.interp(f_new, f, z.imag)


# ---------------------------------------------------------------- inverter admittance
def admittance_sums(hour: Hour, freqs, lags=(1, 2)) -> dict:
    """Sufficient statistics for the regression I = E - Y V over steady ON windows:
    ordinary least squares and lagged-voltage instrumental variables (per frequency, phase)."""
    steady = hour.steady_on()
    s = np.flatnonzero(steady)
    out = {"ols_num": np.zeros((len(freqs), 3), complex), "ols_den": np.zeros((len(freqs), 3))}
    for L in lags:
        out[f"iv{L}_num"] = np.zeros((len(freqs), 3), complex)
        out[f"iv{L}_den"] = np.zeros((len(freqs), 3), complex)
    for k, f in enumerate(freqs):
        for b in bins_for(f):
            V, I = hour.rotated(b)
            Vc, Ic = V[s] - V[s].mean(0), I[s] - I[s].mean(0)
            out["ols_num"][k] += (Ic * Vc.conj()).sum(0)
            out["ols_den"][k] += (np.abs(Vc) ** 2).sum(0)
            for L in lags:
                s2 = s[s >= L]
                s2 = s2[steady[s2 - L]]
                Vt, It, Vl = (A - A.mean(0) for A in (V[s2], I[s2], V[s2 - L]))
                out[f"iv{L}_num"][k] += (It * Vl.conj()).sum(0)
                out[f"iv{L}_den"][k] += (Vt * Vl.conj()).sum(0)
    return out


def admittance_from_sums(sums: dict, lags=(1, 2)) -> tuple[np.ndarray, dict]:
    Y = -sums["ols_num"] / sums["ols_den"]
    return Y, {L: -sums[f"iv{L}_num"] / sums[f"iv{L}_den"] for L in lags}


def y_branch(q, w):
    """Series R-L-C branch plus shunt conductance G (q = log parameters)."""
    R, L, C, G = np.exp(q)
    return 1 / (R + 1j * w * L + 1 / (1j * w * C)) + G


def fit_y_branch(f, Y, Yiv: dict, agree=0.1):
    """Fit y_branch to robust harmonics only: non-triplen (the inverter carries no zero-sequence
    current, src/check_zero_sequence.py), 250-1500 Hz, OLS within `agree` of every IV estimate
    (weak components suffer regression dilution). Returns (log params, used mask, rms rel. residual)."""
    h = f / 50
    ok = (f % 50 == 0) & (f >= 250) & (f <= 1500) & (h % 3 != 0)
    for Yl in Yiv.values():
        ok &= np.abs(Yl - Y) / np.abs(Y) < agree
    w = 2 * np.pi * f[ok]

    def res(q):
        r = (y_branch(q, w) - Y[ok]) / np.abs(Y[ok])
        return np.concatenate([r.real, r.imag])

    best = min((least_squares(res, np.log([3, L0, 1 / ((2 * np.pi * 950) ** 2 * L0), 0.01]))
                for L0 in (1e-4, 1e-3, 1e-2)), key=lambda r: r.cost)
    return best.x, ok, float(np.sqrt(2 * best.cost / ok.sum()))


def ratio_prediction(Z, Y, Yc=0.0) -> np.ndarray:
    """|V_on / V_off| = |(1 + Z N_INV Y_c) / (1 + Z N_INV Y)|: Y measured with the plant on, Y_c the
    capacitance that stays connected with the relay open (N_INV cancels against Z = dV / (N_INV dI_3))."""
    return np.abs((1 + Z * N_INV * Yc) / (1 + Z * N_INV * Y))
