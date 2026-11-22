from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class WindowSpec:
    fs: int = 250
    half_window: int = 160
    use_rr: bool = True

    @property
    def length(self) -> int:
        return 2 * self.half_window

    @property
    def n_channels(self) -> int:
        return 3 if self.use_rr else 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "WindowSpec":
        raw = dict(raw or {})
        unknown = set(raw) - {"fs", "half_window", "use_rr"}
        if unknown:
            raise ValueError(f"window: unknown key(s) {sorted(unknown)}")
        return cls(**raw)


def slice_padded(
    values: np.ndarray, left: int, right: int, fill: float | None = None
) -> np.ndarray:
    lo, hi = max(left, 0), min(right, len(values))
    core = values[lo:hi]
    pad = (lo - left, right - hi)
    if fill is None:
        return np.pad(core, pad, mode="edge")
    return np.pad(core, pad, mode="constant", constant_values=fill)


def normalize_window(window: np.ndarray) -> np.ndarray:
    centred = window - np.median(window)
    scale = float(centred.std())
    return (centred / (scale if scale > 1e-8 else 1.0)).astype(np.float32)


def rr_context(r_peaks: np.ndarray, index: int, fs: int) -> tuple[float, float]:
    prev = (r_peaks[index] - r_peaks[index - 1]) / fs if index > 0 else None
    nxt = (
        (r_peaks[index + 1] - r_peaks[index]) / fs if index + 1 < len(r_peaks) else None
    )
    if prev is None:
        prev = nxt if nxt is not None else 0.8
    if nxt is None:
        nxt = prev
    return float(np.clip(prev, 0.2, 3.0)), float(np.clip(nxt, 0.2, 3.0))


def make_input(
    values: np.ndarray,
    r_peaks: np.ndarray,
    index: int,
    spec: WindowSpec,
    center: int | None = None,
) -> np.ndarray:
    c = int(r_peaks[index]) if center is None else int(center)
    window = slice_padded(values, c - spec.half_window, c + spec.half_window)
    channels = [normalize_window(window)]
    if spec.use_rr:
        prev, nxt = rr_context(r_peaks, index, spec.fs)
        channels += [
            np.full(spec.length, prev, dtype=np.float32),
            np.full(spec.length, nxt, dtype=np.float32),
        ]
    return np.stack(channels)
