from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks, windows

from ecg_waveform.core import ECGAnnotation, ECGSignal, Fiducials
from ecg_waveform.signal.preprocessing import butter_filter

from ..base_detector import BasePQRSTDetector
from ..registry import register_detector


@dataclass
class _Preprocessing:
    bandpassed: ECGSignal
    derivative: ECGSignal
    squared: ECGSignal
    smoothed: ECGSignal
    integrated: ECGSignal


@register_detector("pan_tompkins_plus_plus")
@dataclass(repr=False, slots=True)
class PanTompkinsPlusPlusDetector(BasePQRSTDetector):
    low_cutoff: float = 5.0
    high_cutoff: float = 18.0
    order: int = 2

    smoothing_window_s: float = 0.06
    integration_window_s: float = 0.15
    refractory_period_s: float = 0.231

    close_beat_period_s: float = 0.36
    slope_window_s: float = 0.07
    slope_ratio_threshold: float = 0.6

    searchback_gap_period_s: float = 1.0
    searchback_gap_ratio: float = 1.66
    weak_searchback_gap_period_s: float = 1.4
    weak_searchback_threshold_ratio: float = 0.2

    min_beats_for_rr_check: int = 8
    rr_history_size: int = 8
    threshold2_ratio: float = 0.4
    init_window_s: float = 2.0

    refine_window_s: float = 0.075

    @property
    def supported_points(self) -> frozenset[Fiducials]:
        return frozenset({Fiducials.R_PEAK})

    def bandpass(self, signal: ECGSignal) -> ECGSignal:
        return butter_filter(
            signal=signal,
            low_cutoff=self.low_cutoff,
            high_cutoff=self.high_cutoff,
            order=self.order,
        )

    def derivative(self, signal: ECGSignal) -> ECGSignal:
        kernel = np.array([-1, -2, 0, 2, 1]) * (signal.sample_rate / 8)
        return signal.with_sample(np.convolve(signal.sample, kernel[::-1], mode="same"))

    def square(self, signal: ECGSignal) -> ECGSignal:
        return signal.with_sample(np.square(signal.sample))

    def smooth(self, signal: ECGSignal) -> ECGSignal:
        n_samples = max(3, int(self.smoothing_window_s * signal.sample_rate))
        if n_samples % 2 == 0:
            n_samples += 1

        window = windows.flattop(n_samples)
        window = window / np.sum(window)

        return signal.with_sample(np.convolve(signal.sample, window, mode="same"))

    def moving_window_integration(self, signal: ECGSignal) -> ECGSignal:
        n_samples = max(1, int(self.integration_window_s * signal.sample_rate))
        window = np.ones(n_samples) / n_samples

        return signal.with_sample(np.convolve(signal.sample, window, mode="same"))

    def preprocess(self, signal: ECGSignal) -> _Preprocessing:
        bandpassed = self.bandpass(signal)
        derivative = self.derivative(bandpassed)
        squared = self.square(derivative)
        smoothed = self.smooth(squared)
        integrated = self.moving_window_integration(smoothed)

        return _Preprocessing(
            bandpassed=bandpassed,
            derivative=derivative,
            squared=squared,
            smoothed=smoothed,
            integrated=integrated,
        )

    def _max_slope(self, signal: np.ndarray, sample_rate: int, index: int) -> float:
        window = max(1, int(self.slope_window_s * sample_rate))
        left = max(0, index - window)
        segment = signal[left : index + 1]
        if len(segment) < 2:
            return 0.0
        return float(np.max(np.abs(np.diff(segment))))

    def _mean_searchback(
        self,
        amplitudes: np.ndarray,
        qrs_candidates: list[int],
        current_index: int,
    ) -> float:
        preceding = amplitudes[qrs_candidates[-3:]]
        following = amplitudes[current_index : current_index + 3]
        values = np.concatenate([preceding, following])
        if len(values) == 0:
            return 0.0
        return float(np.mean(values))

    @staticmethod
    def _searchback(
        candidate_peaks: np.ndarray,
        amplitudes: np.ndarray,
        start: int,
        stop: int,
        threshold: float,
    ) -> int | None:
        first = int(np.searchsorted(candidate_peaks, start, side="right"))
        last = int(np.searchsorted(candidate_peaks, stop, side="left"))
        if last <= first:
            return None

        best = first + int(np.argmax(amplitudes[first:last]))
        return best if amplitudes[best] > threshold else None

    def _refine_r_peaks(
        self,
        bandpassed: np.ndarray,
        sample_rate: int,
        candidates: np.ndarray,
    ) -> np.ndarray:
        half_window = max(1, int(self.refine_window_s * sample_rate))

        windows: list[tuple[int, int]] = []
        for candidate in candidates:
            left = max(0, int(candidate) - half_window)
            right = min(len(bandpassed), int(candidate) + half_window)
            windows.append((left, right))

        valid = [(l, r) for l, r in windows if r > l]
        polarity = 1.0
        if valid:
            maxima = np.median([bandpassed[l:r].max() for l, r in valid])
            minima = np.median([bandpassed[l:r].min() for l, r in valid])
            if abs(minima) > maxima:
                polarity = -1.0

        refined: list[int] = []
        for candidate, (left, right) in zip(candidates, windows):
            if right <= left:
                refined.append(int(candidate))
                continue
            refined.append(left + int(np.argmax(polarity * bandpassed[left:right])))

        return np.unique(np.array(refined, dtype=np.int64))

    def _detect_r_samples(
        self,
        bandpassed: np.ndarray,
        integrated: np.ndarray,
        sample_rate: int,
    ) -> np.ndarray:
        refractory_period = max(1, int(self.refractory_period_s * sample_rate))
        candidate_peaks, _ = find_peaks(integrated, distance=refractory_period)

        if len(candidate_peaks) == 0:
            return np.array([], dtype=np.int64)

        amplitudes = integrated[candidate_peaks]

        init_samples = max(1, int(self.init_window_s * sample_rate))
        init_segment = integrated[:init_samples]

        MAXF = float(np.max(init_segment))
        MEANF = float(np.mean(init_segment))

        THR1 = MAXF / 3
        THR2 = 0.5 * MEANF
        SPKI = THR1
        NPKI = THR2

        qrs_candidates: list[int] = []
        rr_intervals: list[int] = []

        close_beat_samples = int(self.close_beat_period_s * sample_rate)
        searchback_gap_samples = int(self.searchback_gap_period_s * sample_rate)
        weak_searchback_gap_samples = int(
            self.weak_searchback_gap_period_s * sample_rate
        )

        for idx, peak in enumerate(candidate_peaks):
            value = float(amplitudes[idx])
            hits: list[tuple[int, int]] = []

            last_qrs = (
                int(candidate_peaks[qrs_candidates[-1]]) if qrs_candidates else None
            )
            recent_rr = rr_intervals[-self.rr_history_size :]
            mean_rr = float(np.mean(recent_rr)) if recent_rr else None

            accept = False
            if value > THR1:
                accept = True

                if (
                    len(qrs_candidates) > self.min_beats_for_rr_check
                    and last_qrs is not None
                    and mean_rr is not None
                ):
                    current_rr = int(peak) - last_qrs

                    if current_rr < close_beat_samples or current_rr < 0.5 * mean_rr:
                        curr_slope = self._max_slope(bandpassed, sample_rate, int(peak))
                        prev_slope = self._max_slope(bandpassed, sample_rate, last_qrs)
                        is_t_wave = (
                            prev_slope > 0
                            and curr_slope < self.slope_ratio_threshold * prev_slope
                        )
                        accept = not is_t_wave

            if accept:
                hits.append((idx, 1))
            else:
                NPKI = 0.125 * value + 0.875 * NPKI

                if last_qrs is not None:
                    search_start = last_qrs + close_beat_samples
                    current_gap = int(peak) - last_qrs

                    if current_gap > searchback_gap_samples or (
                        mean_rr is not None
                        and current_gap > self.searchback_gap_ratio * mean_rr
                    ):
                        MEANSB = self._mean_searchback(amplitudes, qrs_candidates, idx)
                        THR3 = 0.5 * THR2 + 0.5 * MEANSB
                        hit = self._searchback(
                            candidate_peaks, amplitudes, search_start, int(peak), THR3
                        )
                        if hit is not None:
                            hits.append((hit, 2))

                    last_hit = int(candidate_peaks[hits[-1][0]]) if hits else last_qrs
                    if int(peak) - last_hit > weak_searchback_gap_samples:
                        hit = self._searchback(
                            candidate_peaks,
                            amplitudes,
                            last_hit + close_beat_samples,
                            int(peak),
                            self.weak_searchback_threshold_ratio * THR2,
                        )
                        if hit is not None:
                            hits.append((hit, 2))

            for hit_index, rule in hits:
                hit_value = float(amplitudes[hit_index])

                if rule == 1:
                    SPKI = 0.125 * hit_value + 0.875 * SPKI
                else:
                    SPKI = 0.75 * hit_value + 0.25 * SPKI
                    NPKI = 0.75 * hit_value + 0.25 * NPKI

                if qrs_candidates:
                    rr_intervals.append(
                        int(candidate_peaks[hit_index])
                        - int(candidate_peaks[qrs_candidates[-1]])
                    )
                    if len(rr_intervals) > self.rr_history_size:
                        rr_intervals.pop(0)

                qrs_candidates.append(hit_index)

            THR1 = NPKI + 0.25 * (SPKI - NPKI)
            THR2 = self.threshold2_ratio * THR1

        return self._refine_r_peaks(
            bandpassed, sample_rate, candidate_peaks[sorted(set(qrs_candidates))]
        )

    def detect(self, signal: ECGSignal) -> ECGAnnotation:
        preprocessed = self.preprocess(signal)
        bandpassed = preprocessed.bandpassed.sample
        integrated = preprocessed.integrated.sample

        r_samples = self._detect_r_samples(bandpassed, integrated, signal.sample_rate)
        return ECGAnnotation(
            symbol=np.array([Fiducials.R_PEAK.value] * len(r_samples), dtype=str),
            sample=r_samples,
        )
