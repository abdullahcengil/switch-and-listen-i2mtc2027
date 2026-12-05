"""Random access to the raw EDR XML hours (1 s blocks of ~470 kB): read any time span without parsing the whole
hour. Same conversion as edr_reader.py; read-only. Ported from the 28 Sep feasibility probe (scratch rawseek.py).
"""
from __future__ import annotations

import base64
import re
from pathlib import Path

import numpy as np

from edr_reader import FS, _DATA_RE, _parse_time

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
BLOCK_BYTES = 469_892           # typical block size; the reader resynchronises on the block tag
FIRST = 322                     # header bytes before the first block


def stem(label: str) -> str:
    """'2024-09-20 07:00' -> 'KIT-EDR-RAWLOG_EDR0002_T20240920-0700_20240920-0759'"""
    d, h = label.split()
    d = d.replace("-", "")
    return f"KIT-EDR-RAWLOG_EDR0002_T{d}-{h[:2]}00_{d}-{h[:2]}59"


def hour_start_ms(label: str) -> int:
    """UTC epoch ms of the first 200 ms window of the hour (same time base as the phasor files)."""
    return int(np.load(PROCESSED / f"{stem(label)}_phasors.npz")["t_ms"][0])


def _parse_blocks(text: str):
    out, pos = [], 0
    while True:
        a = text.find("<EDR_RAW_DATA>", pos)
        if a < 0:
            break
        b = text.find("</EDR_RAW_DATA>", a)
        if b < 0:
            break
        blk, pos = text[a:b], b + 1
        m1 = re.search(r"<real_datetime>([^<]*)<", blk)
        m2 = re.search(r"<real_datetime_ms>([^<]*)<", blk)
        if not (m1 and m2):
            continue
        ch = {}
        for m in _DATA_RE.finditer(blk):
            scale, offset, rng = (float(m.group(i)) for i in (4, 5, 6))
            raw = np.frombuffer(base64.b64decode(m.group(8)), dtype="<u2")
            ch[int(m.group(1))] = ((raw / 0xFFFF) * rng - offset) * scale
        if all(k in ch for k in range(1, 8)) and min(len(ch[k]) for k in range(1, 8)) >= FS:
            out.append((_parse_time(m1.group(1), m2.group(1)), np.vstack([ch[k][:FS] for k in range(1, 8)])))
    return out


def read_span(label: str, t_start_ms: int, t_end_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """Blocks overlapping [t_start_ms, t_end_ms): (block start times in ms, samples (7, n_blocks * FS))."""
    t0h = hour_start_ms(label)
    k0 = int((t_start_ms - t0h) / 1000) - 3
    k1 = int((t_end_ms - t0h) / 1000) + 3
    with open(RAW / f"{stem(label)}.xml", "rb") as fh:
        fh.seek(max(0, FIRST + k0 * BLOCK_BYTES))
        text = fh.read((k1 - k0 + 2) * BLOCK_BYTES).decode("utf-8", errors="ignore")
    blocks = [b for b in _parse_blocks(text) if b[0] + 1000 > t_start_ms and b[0] < t_end_ms]
    if not blocks:
        raise RuntimeError(f"no blocks for {label} at {t_start_ms}")
    t0 = np.array([b[0] for b in blocks])
    assert np.all((np.diff(t0) > 900) & (np.diff(t0) < 1100)), np.diff(t0)
    return t0, np.concatenate([b[1] for b in blocks], axis=1)


def read_around(label: str, t_s: float, pre_ms: int, post_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """Samples around second t_s of the hour: (t in ms relative to that instant, samples (7, n))."""
    tc = hour_start_ms(label) + int(round(t_s * 1000))
    tb, x = read_span(label, tc - pre_ms, tc + post_ms)
    k = int(np.argmin(np.abs(tb - tc)))          # contiguous samples, anchored at the block nearest the instant
    t = (tb[k] - tc) + (np.arange(x.shape[1]) - k * FS) / (FS / 1000)
    return t, x
