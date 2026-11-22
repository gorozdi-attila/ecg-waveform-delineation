from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from ecg_waveform.core import ECGAnnotation, ECGSignal, Fiducials

from .base_detector import _without_reference
from .registry import build_stage
from .results import DetectionResult
from .stage import Stage


class PipelineError(ValueError): ...


@dataclass(frozen=True)
class DetectionPipeline:
    stages: tuple[Stage, ...]
    seeded: frozenset[Fiducials] = frozenset()

    def __post_init__(self) -> None:
        if not self.stages:
            raise PipelineError("A pipeline needs at least one stage.")

        available: set[Fiducials] = set(self.seeded)
        for position, stage in enumerate(self.stages, start=1):
            missing = stage.requires - available
            if missing:
                raise PipelineError(
                    f"Stage {position} ('{stage.name}') requires "
                    f"{sorted(f.name for f in missing)}, which no earlier stage and no "
                    f"seed provides (available: {sorted(f.name for f in available)})."
                )
            available |= stage.provides

    @property
    def name(self) -> str:
        return "+".join(stage.name for stage in self.stages)

    @property
    def provides(self) -> frozenset[Fiducials]:
        return frozenset().union(*(stage.provides for stage in self.stages))

    def provider_of(self, fiducial: Fiducials) -> str | None:
        for stage in reversed(self.stages):
            if fiducial in stage.provides:
                return stage.name
        return "reference" if fiducial in self.seeded else None

    def get_params(self) -> dict[str, Any]:
        return {
            "seeded": sorted(f.name for f in self.seeded),
            "stages": [
                {"name": stage.name, "params": stage.get_params()}
                for stage in self.stages
            ],
        }

    def __repr__(self) -> str:
        seeded = (
            f"seeded={sorted(f.name for f in self.seeded)} -> " if self.seeded else ""
        )
        return f"DetectionPipeline({seeded}{' -> '.join(s.name for s in self.stages)})"

    def run(
        self, signal: ECGSignal, seed: ECGAnnotation | None = None
    ) -> DetectionResult:
        if self.seeded:
            if seed is None:
                raise ValueError(
                    f"{self!r} is seeded with {sorted(f.name for f in self.seeded)}; "
                    "pass them as `seed`."
                )
            annotation = seed.filter(self.seeded)
            missing_seed = {
                fiducial
                for fiducial in self.seeded
                if len(seed.filter(fiducial).sample) == 0
            }
            if missing_seed:
                raise ValueError(
                    "Seed annotation is missing declared fiducials: "
                    f"{sorted(f.name for f in missing_seed)}"
                )
        else:
            if seed is not None:
                raise ValueError(
                    "This pipeline declares no seeded types, so `seed` is not accepted "
                    "(use build_pipeline(..., seeded=[...]) for an oracle pipeline)."
                )
            annotation = ECGAnnotation.from_points({})

        signal = _without_reference(signal)
        timings: list[tuple[str, float]] = []
        start = perf_counter()
        for stage in self.stages:
            stage_start = perf_counter()
            annotation = stage.apply(signal, annotation)
            timings.append((stage.name, perf_counter() - stage_start))
        runtime_s = perf_counter() - start

        return DetectionResult(
            detector_name=self.name,
            annotation=annotation,
            runtime_s=runtime_s,
            params=self.get_params(),
            stage_runtimes_s=tuple(timings),
        )


StageLike = Stage | str | Mapping[str, Any]


def build_pipeline(
    stages: Sequence[StageLike],
    seeded: Iterable[Fiducials] = (),
) -> DetectionPipeline:
    built: list[Stage] = []
    for item in stages:
        if isinstance(item, Stage):
            built.append(item)
        elif isinstance(item, str):
            built.append(build_stage(item))
        else:
            unknown = set(item) - {"name", "params"}
            if unknown or "name" not in item:
                raise TypeError(
                    f"A stage spec needs 'name' and optionally 'params', got {dict(item)}"
                )
            built.append(build_stage(item["name"], item.get("params")))
    return DetectionPipeline(tuple(built), frozenset(seeded))
