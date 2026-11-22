from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from ecg_waveform.config import load_yaml
from ecg_waveform.core import ECGAnnotation, Fiducials


class GenericMarker(str, Enum):
    ONSET = "generic_onset"
    OFFSET = "generic_offset"


GROUP_TO_FIDUCIAL: dict[str, Fiducials | GenericMarker] = {
    "p_peaks": Fiducials.P_PEAK,
    "q_peaks": Fiducials.Q_PEAK,
    "r_peaks": Fiducials.R_PEAK,
    "s_peaks": Fiducials.S_PEAK,
    "t_peaks": Fiducials.T_PEAK,
    "wave_onset": GenericMarker.ONSET,
    "wave_offset": GenericMarker.OFFSET,
}

PEAK_TO_WAVE: dict[Fiducials, str] = {
    Fiducials.P_PEAK: "P",
    Fiducials.Q_PEAK: "QRS",
    Fiducials.R_PEAK: "QRS",
    Fiducials.S_PEAK: "QRS",
    Fiducials.T_PEAK: "T",
}

WAVE_ONSET: dict[str, Fiducials] = {
    "P": Fiducials.P_ONSET,
    "QRS": Fiducials.QRS_ONSET,
    "T": Fiducials.T_ONSET,
}

WAVE_OFFSET: dict[str, Fiducials] = {
    "P": Fiducials.P_OFFSET,
    "QRS": Fiducials.QRS_OFFSET,
    "T": Fiducials.T_OFFSET,
}


@dataclass(frozen=True, slots=True)
class MappingReport:
    n_input: int
    n_kept: int
    n_ignored: int
    n_orphan_boundaries: int


@dataclass(frozen=True, slots=True)
class FiducialMapper:
    symbol_to_fiducial: dict[str, Fiducials | GenericMarker] = field(
        default_factory=dict
    )

    def __repr__(self) -> str:
        per_fiducial: dict[str, int] = {}
        for fiducial in self.symbol_to_fiducial.values():
            per_fiducial[fiducial.value] = per_fiducial.get(fiducial.value, 0) + 1

        return (
            f"FiducialMapper(n_symbols={len(self.symbol_to_fiducial)}, "
            f"per_fiducial={per_fiducial})"
        )

    def __len__(self) -> int:
        return len(self.symbol_to_fiducial)

    def translate(self, annotation: ECGAnnotation) -> ECGAnnotation:
        return self.translate_with_report(annotation)[0]

    def translate_with_report(
        self, annotation: ECGAnnotation
    ) -> tuple[ECGAnnotation, "MappingReport"]:
        n = len(annotation)
        if n == 0:
            return annotation, MappingReport(0, 0, 0, 0)

        kinds = [self.symbol_to_fiducial.get(str(s)) for s in annotation.symbol]
        relevant = [i for i, kind in enumerate(kinds) if kind is not None]

        resolved: dict[int, Fiducials] = {}
        n_orphans = 0

        for pos, idx in enumerate(relevant):
            kind = kinds[idx]

            if isinstance(kind, Fiducials):
                resolved[idx] = kind
            elif kind is GenericMarker.ONSET:
                neighbour = (
                    kinds[relevant[pos + 1]] if pos + 1 < len(relevant) else None
                )
                wave = (
                    PEAK_TO_WAVE.get(neighbour)
                    if isinstance(neighbour, Fiducials)
                    else None
                )
                if wave is None:
                    n_orphans += 1
                else:
                    resolved[idx] = WAVE_ONSET[wave]
            elif kind is GenericMarker.OFFSET:
                neighbour = kinds[relevant[pos - 1]] if pos > 0 else None
                wave = (
                    PEAK_TO_WAVE.get(neighbour)
                    if isinstance(neighbour, Fiducials)
                    else None
                )
                if wave is None:
                    n_orphans += 1
                else:
                    resolved[idx] = WAVE_OFFSET[wave]

        kept = sorted(resolved)
        report = MappingReport(
            n_input=n,
            n_kept=len(kept),
            n_ignored=n - len(relevant),
            n_orphan_boundaries=n_orphans,
        )

        if not kept:
            empty = ECGAnnotation(
                symbol=np.array([], dtype=str),
                sample=np.array([], dtype=annotation.sample.dtype),
            )
            return empty, report

        return (
            ECGAnnotation(
                symbol=np.array([resolved[i].value for i in kept], dtype=str),
                sample=annotation.sample[np.array(kept, dtype=np.int64)],
            ),
            report,
        )

    def __call__(self, annotation: ECGAnnotation) -> ECGAnnotation:
        return self.translate(annotation)

    @classmethod
    def from_dict(cls, mapping: dict[str, Any]) -> "FiducialMapper":
        symbol_to_fiducial: dict[str, Fiducials | GenericMarker] = {}

        for group_name, symbols in mapping.items():
            if group_name not in GROUP_TO_FIDUCIAL:
                raise KeyError(
                    f"Unknown annotation group {group_name!r}. "
                    f"Expected one of: {sorted(GROUP_TO_FIDUCIAL)}"
                )

            fiducial = GROUP_TO_FIDUCIAL[group_name]

            for symbol in symbols:
                symbol = str(symbol)
                existing = symbol_to_fiducial.get(symbol)

                if existing is not None and existing != fiducial:
                    raise ValueError(
                        f"Symbol {symbol!r} is mapped to both "
                        f"{existing.value!r} (group inferred earlier) and "
                        f"{fiducial.value!r} (group {group_name!r})."
                    )

                symbol_to_fiducial[symbol] = fiducial

        return cls(symbol_to_fiducial=symbol_to_fiducial)

    @classmethod
    def from_yaml(
        cls, filename: str = "mapper/annotation_labels.yaml"
    ) -> "FiducialMapper":
        return cls.from_dict(load_yaml(filename))
