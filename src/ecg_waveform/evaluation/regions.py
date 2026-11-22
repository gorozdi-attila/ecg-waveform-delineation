from ecg_waveform.core import ECGAnnotation


def annotated_region(
    reference: ECGAnnotation, *, start_sample: int = 0
) -> tuple[int, int] | None:
    if len(reference) == 0:
        return None
    start = max(int(reference.sample.min()), int(start_sample))
    end = int(reference.sample.max()) + 1
    return (start, end) if end > start else None
