from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from ecg_waveform.core import ECGSignal, Fiducials

from .labels import IGNORE, make_mask
from .windows import WindowSpec, make_input, slice_padded


@dataclass(frozen=True, eq=False)
class PreparedLead:
    name: str
    values: np.ndarray
    mask: np.ndarray
    r_peaks: np.ndarray


def prepare_leads(signals: Iterable[ECGSignal], spec: WindowSpec) -> list[PreparedLead]:
    leads = []
    for signal in signals:
        if signal.annotation is None:
            continue
        if signal.sample_rate != spec.fs:
            raise ValueError(
                f"signal at {signal.sample_rate} Hz but the model works at "
                f"{spec.fs} Hz: add a `resample` step to the preprocessing"
            )
        r_peaks = signal.annotation.filter(Fiducials.R_PEAK).sample
        mask = make_mask(signal.annotation, signal.n_samples)
        if len(r_peaks) == 0 or not np.any(mask > 0):
            continue
        leads.append(
            PreparedLead(
                name=f"{signal.lead_name}",
                values=np.asarray(signal.sample, dtype=np.float64),
                mask=mask,
                r_peaks=np.asarray(r_peaks, dtype=np.int64),
            )
        )
    return leads


class BeatWindowDataset(Dataset):
    def __init__(
        self,
        leads: list[PreparedLead],
        spec: WindowSpec,
        *,
        augment: bool = False,
        jitter_samples: int = 0,
        noise_std: float = 0.0,
        wander_amplitude: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.leads, self.spec, self.augment = leads, spec, augment
        self.jitter_samples = jitter_samples
        self.noise_std, self.wander_amplitude = noise_std, wander_amplitude
        self.seed, self.epoch = seed, 0
        self.index = [
            (i, j) for i, lead in enumerate(leads) for j in range(len(lead.r_peaks))
        ]

    def __len__(self) -> int:
        return len(self.index)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        lead_idx, beat = self.index[item]
        lead, spec = self.leads[lead_idx], self.spec
        center = int(lead.r_peaks[beat])
        rng = np.random.default_rng([self.seed, self.epoch, item])

        if self.augment and self.jitter_samples > 0:
            center += int(rng.integers(-self.jitter_samples, self.jitter_samples + 1))
            center = min(max(center, 0), len(lead.values) - 1)

        x = make_input(lead.values, lead.r_peaks, beat, spec, center=center)
        y = slice_padded(
            lead.mask, center - spec.half_window, center + spec.half_window, fill=IGNORE
        )

        if self.augment:
            t = np.arange(spec.length) / spec.fs
            if self.noise_std > 0:
                x[0] += rng.normal(0.0, rng.uniform(0, self.noise_std), spec.length)
            if self.wander_amplitude > 0:
                f, phase = rng.uniform(0.1, 0.6), rng.uniform(0, 2 * np.pi)
                x[0] += rng.uniform(0, self.wander_amplitude) * np.sin(
                    2 * np.pi * f * t + phase
                )

        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(
            y.astype(np.int64)
        )
