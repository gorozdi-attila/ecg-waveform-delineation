from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ecg_waveform.core import Fiducials, parse_fiducial


@dataclass(frozen=True)
class ToleranceSpec:
    default_ms: float = 50.0
    per_fiducial_ms: Mapping[Fiducials, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = [self.default_ms, *self.per_fiducial_ms.values()]
        if any(v < 0 for v in values):
            raise ValueError("tolerances must be non-negative")

    def for_fiducial(self, fiducial: Fiducials) -> float:
        return float(self.per_fiducial_ms.get(fiducial, self.default_ms))

    @classmethod
    def from_config(cls, value: Any) -> "ToleranceSpec":
        if isinstance(value, ToleranceSpec):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return cls(default_ms=float(value))
        if isinstance(value, Mapping):
            mapping = dict(value)
            default = float(mapping.pop("default", 50.0))
            per = {parse_fiducial(k): float(v) for k, v in mapping.items()}
            return cls(default_ms=default, per_fiducial_ms=per)
        raise TypeError(f"Invalid tolerance specification: {value!r}")

    def to_dict(self) -> dict[str, float]:
        out = {"default": self.default_ms}
        out.update({f.name: v for f, v in self.per_fiducial_ms.items()})
        return out
