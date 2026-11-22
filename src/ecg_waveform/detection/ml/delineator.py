from math import gcd

import numpy as np
from scipy.signal import resample_poly

from ecg_waveform.core import ECGAnnotation, ECGSignal, Fiducials

from ..base_detector import BasePQRSTDelineator, prepare_r_peaks
from ..registry import register_delineator
from .decode import decode_beat
from .windows import make_input


@register_delineator("cnn_window")
class CNNWindowDelineator(BasePQRSTDelineator):
    def __init__(
        self,
        checkpoint: str,
        min_wave_s: float = 0.04,
        batch_size: int = 256,
        device: str = "cpu",
    ) -> None:
        self.checkpoint = str(checkpoint)
        self.min_wave_s = min_wave_s
        self.batch_size = batch_size
        self.device = device
        self._bundle = None

    @property
    def supported_points(self) -> frozenset[Fiducials]:
        return frozenset(
            {
                Fiducials.P_ONSET,
                Fiducials.P_PEAK,
                Fiducials.P_OFFSET,
                Fiducials.QRS_ONSET,
                Fiducials.QRS_OFFSET,
                Fiducials.T_ONSET,
                Fiducials.T_PEAK,
                Fiducials.T_OFFSET,
            }
        )

    def _load(self):
        if self._bundle is None:
            from .model import load_bundle

            self._bundle = load_bundle(self.checkpoint, self.device)
        return self._bundle

    def _predict(self, model, inputs: np.ndarray) -> np.ndarray:
        import torch

        out = []
        with torch.no_grad():
            for start in range(0, len(inputs), self.batch_size):
                batch = torch.from_numpy(inputs[start : start + self.batch_size])
                out.append(model(batch.to(self.device)).argmax(1).cpu().numpy())
        return np.concatenate(out)

    def delineate(
        self, signal: ECGSignal, r_peaks: np.ndarray | ECGAnnotation
    ) -> ECGAnnotation:
        r = prepare_r_peaks(signal, r_peaks)
        if len(r) == 0:
            return ECGAnnotation.from_points({})

        model, spec, _ = self._load()
        fs, n = signal.sample_rate, signal.n_samples
        values = np.asarray(signal.sample, dtype=np.float64)

        if fs != spec.fs:
            g = gcd(spec.fs, fs)
            values = resample_poly(values, spec.fs // g, fs // g, padtype="line")
            r = np.unique(np.clip(np.rint(r * spec.fs / fs), 0, len(values) - 1))
            r = r.astype(np.int64)

        inputs = np.stack([make_input(values, r, i, spec) for i in range(len(r))])
        classes = self._predict(model, inputs)

        min_len = max(1, round(self.min_wave_s * spec.fs))
        points: dict[Fiducials, list[int]] = {f: [] for f in self.supported_points}
        for i, beat_classes in enumerate(classes):
            window = inputs[i, 0]
            origin = int(r[i]) - spec.half_window
            for fiducial, local in decode_beat(
                beat_classes, window, spec.half_window, min_len
            ).items():
                sample = round((origin + local) * fs / spec.fs)
                points[fiducial].append(min(max(sample, 0), n - 1))

        return ECGAnnotation.from_points(
            {f: np.asarray(v, dtype=np.int64) for f, v in points.items()}
        )
