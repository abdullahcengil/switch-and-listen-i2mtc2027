"""Shared loaders for the KIT PV dataset (Zenodo 10.5281/zenodo.16306034).

Event reconstruction follows the published MATLAB analysis and was verified to
give the paper's 80 paired PV shutdown events (40 per day). Ported from the
earlier Codex analysis (analyze_reporting.py).
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
INVERTERS = ["WR01", "WR02", "WR03", "WR04"]
DAYS = ["2024-09-20", "2024-09-21"]


def _decode_char(file: h5py.File, ref) -> str:
    values = np.asarray(file[ref][()]).reshape(-1)
    return "".join(chr(int(v)) for v in values if int(v) != 0)


def _extract_table(file: h5py.File, prefix: str) -> tuple[list[str], np.ndarray]:
    for _, item in file["#refs#"].items():
        if not isinstance(item, h5py.Group) or "varNames" not in item or "data" not in item:
            continue
        names = [_decode_char(file, ref) for ref in item["varNames"][()].reshape(-1)]
        if names and names[0].startswith(prefix):
            refs = item["data"][()].reshape(-1)
            return names, np.column_stack([np.asarray(file[r][()]).reshape(-1) for r in refs])
    raise RuntimeError(f"Table not found: {prefix}")


def load_grouped_spectra() -> dict[str, np.ndarray]:
    """Phase-A voltage subgroup spectra at 200 ms (cached after first call).

    Returns t_ms, h (40 harmonic subgroups, h1 = fundamental), ih (39 valid
    interharmonic subgroups; subgroup k lies between harmonics k and k+1).
    """
    cache = PROCESSED / "grouped_spectra.npz"
    if cache.exists():
        return dict(np.load(cache))
    with h5py.File(RAW / "GroupedSpectralDataA.mat", "r") as file:
        times = []
        for _, item in file["#refs#"].items():
            if isinstance(item, h5py.Dataset) and item.size == 288000:
                values = np.asarray(item[()]).reshape(-1)
                if np.isfinite(values).any() and np.nanmedian(values) > 1e12:
                    times.append(values.astype(np.int64))
        _, h = _extract_table(file, "harmonicSubgroups")
        _, ih = _extract_table(file, "interharmonicSubgroups")
    out = {"t_ms": times[0], "h": h, "ih": ih[:, :39]}
    np.savez_compressed(cache, **out)
    return out


def load_power() -> pd.DataFrame:
    power = pd.read_csv(RAW / "PVPower.csv", skiprows=[1], na_values=["undefined"])
    power["Time"] = pd.to_numeric(power["Time"]).astype("int64")   # epoch ms
    power["utc"] = pd.to_datetime(power["Time"], unit="ms", utc=True)
    return power.dropna(subset=INVERTERS).reset_index(drop=True)


def _runs(mask: np.ndarray) -> list[np.ndarray]:
    rows = np.flatnonzero(mask)
    if len(rows) == 0:
        return []
    return [p for p in np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1) if len(p)]


def build_events() -> list[dict]:
    """80 paired (PV on -> PV off) events with guarded start/end times in ms.

    Guards follow the paper text: 10 s after power-up and 2 s before shutdown
    for PV-on; 2 s after shutdown and 10 s before power-up for PV-off.
    """
    power = load_power()
    events: list[dict] = []
    for date in DAYS:
        lo = pd.Timestamp(date + " 07:00:00", tz="UTC")
        hi = pd.Timestamp(date + " 15:00:00", tz="UTC")
        day = power[(power["utc"] >= lo) & (power["utc"] < hi)].reset_index(drop=True)
        readings = day[INVERTERS].to_numpy()
        intervals = []
        for state, mask in [("on", (readings >= 100).all(1)), ("off", (readings < 100).all(1))]:
            for run in _runs(mask):
                start = int(day.loc[int(run[0]), "Time"])
                end = int(day.loc[int(run[-1]), "Time"])
                head, tail = (10_000, 2_000) if state == "on" else (2_000, 10_000)
                intervals.append({"state": state, "start_ms": start + head, "end_ms": end - tail,
                                  "power_kw": float(day.loc[run, INVERTERS].sum(1).mean() / 1000)})
        intervals.sort(key=lambda x: x["start_ms"])
        for a, b in zip(intervals, intervals[1:]):
            if a["state"] == "on" and b["state"] == "off" and b["start_ms"] - a["start_ms"] < 50 * 60_000:
                events.append({"event_id": len(events), "day": date, "on": a, "off": b})
    if len(events) != 80:
        raise RuntimeError(f"Expected the published 80 events, found {len(events)}")
    return events
