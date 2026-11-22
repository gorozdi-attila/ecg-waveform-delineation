import numpy as np

from ecg_waveform.core import Fiducials

from .labels import P_WAVE, QRS_WAVE, T_WAVE


def runs(classes: np.ndarray, cls: int) -> list[tuple[int, int]]:
    hit = np.concatenate(([0], (classes == cls).astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(hit))
    return [(int(s), int(e) - 1) for s, e in zip(edges[::2], edges[1::2])]


def _peak(values: np.ndarray, start: int, end: int) -> int:
    segment = values[start : end + 1]
    baseline = np.linspace(segment[0], segment[-1], len(segment))
    return start + int(np.argmax(np.abs(segment - baseline)))


def decode_beat(
    classes: np.ndarray, values: np.ndarray, half_window: int, min_len: int
) -> dict[Fiducials, int]:
    found: dict[Fiducials, int] = {}

    qrs = [r for r in runs(classes, QRS_WAVE) if r[1] - r[0] + 1 >= min_len]
    if qrs:
        on, off = min(
            qrs,
            key=lambda r: (
                0
                if r[0] <= half_window <= r[1]
                else min(abs(r[0] - half_window), abs(r[1] - half_window))
            ),
        )
        found[Fiducials.QRS_ONSET], found[Fiducials.QRS_OFFSET] = on, off
        before, after = on, off
    else:
        before = after = half_window

    p_runs = [
        r for r in runs(classes, P_WAVE) if r[1] < before and r[1] - r[0] + 1 >= min_len
    ]
    if p_runs:
        on, off = max(p_runs, key=lambda r: (r[1] - r[0], r[1]))
        found[Fiducials.P_ONSET], found[Fiducials.P_OFFSET] = on, off
        found[Fiducials.P_PEAK] = _peak(values, on, off)

    t_runs = [
        r for r in runs(classes, T_WAVE) if r[0] > after and r[1] - r[0] + 1 >= min_len
    ]
    if t_runs:
        on, off = max(t_runs, key=lambda r: (r[1] - r[0], -r[0]))
        found[Fiducials.T_ONSET], found[Fiducials.T_OFFSET] = on, off
        found[Fiducials.T_PEAK] = _peak(values, on, off)

    return found
