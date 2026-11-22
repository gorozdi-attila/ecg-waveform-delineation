from scipy.signal import (
    butter,
    iirnotch,
    sosfiltfilt,
    tf2sos,
)

from ecg_waveform.core import ECGSignal
from ecg_waveform.utils import compute_baseline


def median_baseline_filter(
    signal: ECGSignal,
    window1_ms: int = 200,
    window2_ms: int = 600,
) -> ECGSignal:
    baseline = compute_baseline(
        signal,
        window1_ms=window1_ms,
        window2_ms=window2_ms,
    )

    return signal.with_sample(signal.sample - baseline)


def notch_filter(
    signal: ECGSignal,
    freq: float = 50.0,
    quality_factor: float = 30.0,
) -> ECGSignal:
    b, a = iirnotch(freq, quality_factor, signal.sample_rate)
    sos = tf2sos(b, a)
    filtered = sosfiltfilt(sos, signal.sample)

    return signal.with_sample(filtered)


def butter_filter(
    signal: ECGSignal,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
    order: int = 4,
) -> ECGSignal:
    if low_cutoff is None and high_cutoff is None:
        raise ValueError("Specify low_cutoff and/or high_cutoff.")

    if not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer.")

    nyquist = signal.sample_rate / 2

    if low_cutoff is not None and high_cutoff is not None:
        if not 0 < low_cutoff < high_cutoff < nyquist:
            raise ValueError(
                "Cutoffs must satisfy 0 < low_cutoff < high_cutoff < Nyquist frequency."
            )
        btype = "bandpass"
        wn = [low_cutoff, high_cutoff]

    elif low_cutoff is not None:
        if not 0 < low_cutoff < nyquist:
            raise ValueError("Invalid low_cutoff frequency.")
        btype = "highpass"
        wn = low_cutoff

    else:
        if not 0 < high_cutoff < nyquist:
            raise ValueError("Invalid high_cutoff frequency.")
        btype = "lowpass"
        wn = high_cutoff

    sos = butter(
        order,
        wn,
        btype=btype,
        fs=signal.sample_rate,
        output="sos",
    )

    filtered = sosfiltfilt(sos, signal.sample, padtype=None)

    return signal.with_sample(filtered)
