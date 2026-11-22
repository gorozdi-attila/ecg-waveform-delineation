from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import Enum
from functools import cached_property

import numpy as np


class Fiducials(str, Enum):
    P_ONSET = "("
    P_PEAK = "P"
    P_OFFSET = ")"

    QRS_ONSET = "{"
    Q_PEAK = "Q"
    R_PEAK = "R"
    S_PEAK = "S"
    QRS_OFFSET = "}"

    T_ONSET = "["
    T_PEAK = "T"
    T_OFFSET = "]"


def parse_fiducial(value: "str | Fiducials") -> Fiducials:
    """Parse a fiducial from its enum name (``"R_PEAK"``) or its symbol (``"R"``)."""
    if isinstance(value, Fiducials):
        return value
    try:
        return Fiducials[str(value).upper()]
    except KeyError:
        pass
    try:
        return Fiducials(str(value))
    except ValueError:
        raise ValueError(
            f"{value!r} is not a fiducial; names: {[f.name for f in Fiducials]}, "
            f"symbols: {[f.value for f in Fiducials]}"
        ) from None


def as_symbols(symbols: str | Fiducials | Iterable[str | Fiducials]) -> list[str]:
    if isinstance(symbols, (str, Fiducials)):
        symbols = [symbols]
    return [s.value if isinstance(s, Fiducials) else str(s) for s in symbols]


def _frozen(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.flags.writeable:
        array = array.copy()
        array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False, repr=False)
class ECGAnnotation:
    symbol: np.ndarray
    sample: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "symbol", _frozen(self.symbol))
        object.__setattr__(self, "sample", _frozen(self.sample))

        if self.symbol.ndim != 1 or self.sample.ndim != 1:
            raise ValueError("symbol and sample must be 1-dimensional arrays")

        if len(self.symbol) != len(self.sample):
            raise ValueError("symbol and sample must have the same length")

        if len(self.sample) > 0:
            if not np.issubdtype(self.sample.dtype, np.integer):
                raise TypeError("sample must be an integer array (sample indices)")

            if np.any(self.sample < 0):
                raise ValueError("sample indices must be non-negative")

            if np.any(np.diff(self.sample) < 0):
                raise ValueError("sample indices must be sorted in ascending order")

        self.symbol.flags.writeable = False
        self.sample.flags.writeable = False

    def __len__(self) -> int:
        return len(self.sample)

    def __repr__(self) -> str:
        return f"Annotation(n_points={len(self.sample)}, unique_symbols={sorted(set(self.symbol.tolist()))})"

    @classmethod
    def from_points(cls, points: dict[Fiducials, np.ndarray]) -> "ECGAnnotation":
        non_empty = {fiducial: arr for fiducial, arr in points.items() if len(arr) > 0}

        if not non_empty:
            return cls(
                symbol=np.array([], dtype=str),
                sample=np.array([], dtype=np.int64),
            )

        samples = np.concatenate(
            [np.asarray(arr, dtype=np.int64) for arr in non_empty.values()]
        )
        symbols = np.array(
            [fiducial.value for fiducial, arr in non_empty.items() for _ in arr],
            dtype=str,
        )

        order = np.argsort(samples, kind="stable")
        return cls(symbol=symbols[order], sample=samples[order])

    def filter(self, symbols: str | list[str]) -> "ECGAnnotation":
        mask = np.isin(self.symbol, as_symbols(symbols))

        return ECGAnnotation(
            symbol=self.symbol[mask],
            sample=self.sample[mask],
        )

    def filter_out(self, symbols: str | list[str]) -> "ECGAnnotation":
        mask = ~np.isin(self.symbol, as_symbols(symbols))

        return ECGAnnotation(
            symbol=self.symbol[mask],
            sample=self.sample[mask],
        )

    def merge(self, other: "ECGAnnotation") -> "ECGAnnotation":
        sample = np.concatenate([self.sample, other.sample])
        symbol = np.concatenate([self.symbol, other.symbol])

        order = np.argsort(sample, kind="stable")

        return ECGAnnotation(symbol=symbol[order], sample=sample[order])

    def rescale(self, factor: float) -> "ECGAnnotation":
        """Map sample indices to another sampling rate (``factor = new_fs / old_fs``)."""
        if factor <= 0:
            raise ValueError("factor must be positive")
        if len(self) == 0 or factor == 1:
            return self
        sample = np.rint(self.sample * factor).astype(np.int64)
        return ECGAnnotation(symbol=self.symbol, sample=sample)

    def segment(self, start: int, end: int) -> "ECGAnnotation":
        if start < 0 or end < start:
            raise ValueError("Invalid segment bounds")

        mask = (self.sample >= start) & (self.sample < end)
        return ECGAnnotation(
            symbol=self.symbol[mask],
            sample=self.sample[mask] - start,
        )


@dataclass(frozen=True, eq=False)
class ECGSignal:
    sample: np.ndarray
    sample_rate: int
    channel: int
    lead_name: str
    annotation: ECGAnnotation | None = None

    def __post_init__(self):
        object.__setattr__(self, "sample", _frozen(self.sample))

        if self.sample.ndim != 1:
            raise ValueError("sample must be a 1-dimensional array")

        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")

        if self.channel < 0:
            raise ValueError(f"channel must be non-negative, got {self.channel}")

        if self.n_samples == 0:
            raise ValueError("signal must contain at least one sample")

        self.sample.flags.writeable = False

        if self.annotation is not None:
            if np.any(self.annotation.sample < 0):
                raise ValueError("Annotation contains negative sample indices")
            if np.any(self.annotation.sample >= self.n_samples):
                raise ValueError("Annotation outside signal")

    def __len__(self) -> int:
        return self.n_samples

    def __repr__(self) -> str:
        ann_info = (
            f", annotation={self.annotation!r}" if self.annotation is not None else ""
        )
        return (
            f"ECGSignal(channel={self.channel}, lead_name={self.lead_name!r}, "
            f"n_samples={self.n_samples}, sample_rate={self.sample_rate}, "
            f"duration={self.duration:.2f}s{ann_info})"
        )

    @property
    def n_samples(self) -> int:
        return len(self.sample)

    @property
    def duration(self) -> float:
        return len(self.sample) / self.sample_rate

    @property
    def is_annotated(self) -> bool:
        return self.annotation is not None

    @cached_property
    def time(self) -> np.ndarray:
        t = np.arange(self.n_samples) / self.sample_rate
        t.flags.writeable = False
        return t

    def segment(self, start: int, end: int) -> "ECGSignal":
        if not (0 <= start <= end <= self.n_samples):
            raise ValueError("Invalid segment bounds")

        sample_segment = self.sample[start:end]

        annotation_segment = None

        if self.annotation is not None:
            annotation_segment = self.annotation.segment(start, end)

        return ECGSignal(
            sample=sample_segment,
            sample_rate=self.sample_rate,
            channel=self.channel,
            lead_name=self.lead_name,
            annotation=annotation_segment,
        )

    def with_sample(self, sample: np.ndarray) -> "ECGSignal":
        return ECGSignal(
            sample=sample,
            sample_rate=self.sample_rate,
            channel=self.channel,
            lead_name=self.lead_name,
            annotation=self.annotation,
        )

    def with_annotation(self, annotation: ECGAnnotation | None) -> "ECGSignal":
        return ECGSignal(
            sample=self.sample,
            sample_rate=self.sample_rate,
            channel=self.channel,
            lead_name=self.lead_name,
            annotation=annotation,
        )


@dataclass(frozen=True, eq=False)
class ECGRecord:
    record_name: str | None
    signals: tuple[ECGSignal, ...]

    def __post_init__(self):
        if not self.signals:
            raise ValueError("ECGRecord must contain at least one signal")

        channels = [s.channel for s in self.signals]
        if len(channels) != len(set(channels)):
            raise ValueError("Duplicate channel numbers")

        sample_rates = {s.sample_rate for s in self.signals}
        if len(sample_rates) > 1:
            raise ValueError(
                f"All signals in a record must share the same sample_rate, got {sample_rates}"
            )

        lengths = {s.n_samples for s in self.signals}
        if len(lengths) > 1:
            raise ValueError(f"Signals have different lengths: {sorted(lengths)}")

    def __len__(self) -> int:
        return len(self.signals)

    def __iter__(self) -> Iterator[ECGSignal]:
        return iter(self.signals)

    def __repr__(self) -> str:
        return (
            f"ECGRecord(record_name={self.record_name!r}, "
            f"channels={[s.channel for s in self.signals]}, "
            f"leads={self.lead_names})"
        )

    @property
    def n_samples(self) -> int:
        return self.signals[0].n_samples

    @property
    def sample_rate(self) -> int:
        return self.signals[0].sample_rate

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.signals), self.n_samples

    @property
    def lead_names(self) -> list[str]:
        return [s.lead_name for s in self.signals]

    def get_signal(self, channel: int) -> ECGSignal:
        signal = next((s for s in self.signals if s.channel == channel), None)
        if signal is None:
            raise KeyError(f"Signal {channel} not found")
        return signal
