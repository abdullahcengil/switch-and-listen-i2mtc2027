"""Streaming reader for KIT EDR raw XML waveform files.

Each file holds one hour as consecutive 1 s <EDR_RAW_DATA> blocks. Every block
contains 25 000 samples per channel, stored as base64-encoded little-endian
uint16. The file itself documents the conversion:
    value = ((raw / 0xffff) * voltageRange - offset) * scaleFactor
Channels: 1-3 phase voltages La/Lb/Lc [V], 4-6 phase currents LA/LB/LC [A],
7 neutral current N [A]. The recorder sits between inverter 3 and the busbar
(Foerstner et al. 2026, Sec. 2), so channels 4-6 are inverter-3 currents.
"""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

FS = 25_000
CHANNEL_NAMES = ["La", "Lb", "Lc", "LA", "LB", "LC", "N"]

_DATA_RE = re.compile(
    r'<data chnr="(\d+)" name="([^"]*)" samples="(\d+)" scaleFactor="([^"]*)" '
    r'offset="([^"]*)" voltageRange="([^"]*)" unit="([^"]*)"><!\[CDATA\[([^\]]*)\]\]>'
)


@dataclass
class Block:
    t0_ms: int              # UTC epoch milliseconds of the first sample
    data: np.ndarray        # shape (7, 25000), physical units


def _parse_time(date_text: str, ms_text: str) -> int:
    # "2024-09-20ZT11:00:00" and "032,960" (milliseconds with a decimal comma)
    stamp = datetime.strptime(date_text.replace("ZT", "T"), "%Y-%m-%dT%H:%M:%S")
    stamp = stamp.replace(tzinfo=timezone.utc)
    return int(round(stamp.timestamp() * 1000 + float(ms_text.replace(",", "."))))


def iter_blocks(path: Path) -> Iterator[Block]:
    date_text = ms_text = None
    channels: dict[int, np.ndarray] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("<real_datetime>"):
                date_text = line[len("<real_datetime>"):].split("<", 1)[0]
            elif line.startswith("<real_datetime_ms>"):
                ms_text = line[len("<real_datetime_ms>"):].split("<", 1)[0]
            elif line.startswith("<data chnr="):
                match = _DATA_RE.match(line)
                if match is None:
                    continue
                number = int(match.group(1))
                scale, offset, value_range = (float(match.group(i)) for i in (4, 5, 6))
                raw = np.frombuffer(base64.b64decode(match.group(8)), dtype="<u2")
                channels[number] = ((raw / 0xFFFF) * value_range - offset) * scale
            elif line.startswith("</EDR_RAW_DATA>"):
                if date_text and ms_text and all(k in channels for k in range(1, 8)):
                    # The GPS/PPS-disciplined recorder occasionally writes
                    # 25 001 (rarely 24 999) samples to keep 1 s blocks aligned.
                    # Truncate to 25 000; one sample (40 us) is negligible.
                    lengths = {len(channels[k]) for k in range(1, 8)}
                    if len(lengths) == 1 and min(lengths) >= FS - 1:
                        data = np.vstack([channels[k][:FS] for k in range(1, 8)])
                        if data.shape[1] == FS:
                            yield Block(t0_ms=_parse_time(date_text, ms_text), data=data)
                date_text = ms_text = None
                channels = {}
