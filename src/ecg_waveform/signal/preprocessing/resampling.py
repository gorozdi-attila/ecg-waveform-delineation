from math import gcd

import numpy as np
from scipy.signal import resample_poly

from ecg_waveform.core import ECGAnnotation, ECGSignal


def _resample_annotation(
    annotation: ECGAnnotation,
    old_sample_rate: int,
    new_sample_rate: int,
    n_samples_new: int,
) -> ECGAnnotation:
    if len(annotation) == 0:
        return annotation

    new_sample = np.rint(
        annotation.sample * (new_sample_rate / old_sample_rate)
    ).astype(np.int64)

    mask = new_sample < n_samples_new

    return ECGAnnotation(
        symbol=annotation.symbol[mask],
        sample=new_sample[mask],
    )


def resample(signal: ECGSignal, new_sample_rate: int) -> ECGSignal:
    if new_sample_rate <= 0:
        raise ValueError(f"new_sample_rate must be positive, got {new_sample_rate}")

    if new_sample_rate == signal.sample_rate:
        return signal

    g = gcd(new_sample_rate, signal.sample_rate)
    up, down = new_sample_rate // g, signal.sample_rate // g
    new_values = resample_poly(signal.sample, up, down, padtype="line")

    new_annotation = None
    if signal.annotation is not None:
        new_annotation = _resample_annotation(
            signal.annotation,
            old_sample_rate=signal.sample_rate,
            new_sample_rate=new_sample_rate,
            n_samples_new=len(new_values),
        )

    return ECGSignal(
        sample=new_values,
        sample_rate=new_sample_rate,
        channel=signal.channel,
        lead_name=signal.lead_name,
        annotation=new_annotation,
    )
