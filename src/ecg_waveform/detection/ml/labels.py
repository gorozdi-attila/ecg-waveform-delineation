import numpy as np

from ecg_waveform.core import ECGAnnotation, Fiducials

BACKGROUND, P_WAVE, QRS_WAVE, T_WAVE = 0, 1, 2, 3
CLASS_NAMES = ("background", "P", "QRS", "T")
IGNORE = -100

_SPANS = (
    (Fiducials.P_ONSET, Fiducials.P_OFFSET, P_WAVE),
    (Fiducials.T_ONSET, Fiducials.T_OFFSET, T_WAVE),
    (Fiducials.QRS_ONSET, Fiducials.QRS_OFFSET, QRS_WAVE),
)


def wave_spans(
    annotation: ECGAnnotation, onset: Fiducials, offset: Fiducials
) -> np.ndarray:
    on = annotation.filter(onset).sample
    off = annotation.filter(offset).sample
    if len(on) == 0 or len(off) == 0:
        return np.empty((0, 2), dtype=np.int64)

    nxt = np.searchsorted(off, on, side="right")
    valid = nxt < len(off)
    on, nxt = on[valid], nxt[valid]

    following_onset = np.append(on[1:], np.iinfo(np.int64).max)
    valid = following_onset > off[nxt]
    return np.stack([on[valid], off[nxt[valid]]], axis=1).astype(np.int64)


def make_mask(annotation: ECGAnnotation, n_samples: int) -> np.ndarray:
    mask = np.full(n_samples, IGNORE, dtype=np.int8)
    spans = [(wave_spans(annotation, on, off), cls) for on, off, cls in _SPANS]
    if not any(len(s) for s, _ in spans):
        return mask

    lo = min(int(s[:, 0].min()) for s, _ in spans if len(s))
    hi = max(int(s[:, 1].max()) for s, _ in spans if len(s))
    mask[max(lo, 0) : min(hi, n_samples - 1) + 1] = BACKGROUND
    for pairs, cls in spans:
        for start, end in pairs:
            mask[max(int(start), 0) : min(int(end), n_samples - 1) + 1] = cls
    return mask
