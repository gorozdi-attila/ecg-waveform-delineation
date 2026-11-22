import json
from collections.abc import Hashable, Iterable, Mapping
from typing import Any

from ecg_waveform.core import ECGAnnotation, ECGSignal, Fiducials

from .pipeline import DetectionPipeline, PipelineError
from .registry import build_stage
from .stage import Stage

REFERENCE = "reference"

FIDUCIAL_GROUPS: dict[str, tuple[Fiducials, ...]] = {
    "P": (Fiducials.P_ONSET, Fiducials.P_PEAK, Fiducials.P_OFFSET),
    "QRS": (
        Fiducials.QRS_ONSET,
        Fiducials.Q_PEAK,
        Fiducials.R_PEAK,
        Fiducials.S_PEAK,
        Fiducials.QRS_OFFSET,
    ),
    "T": (Fiducials.T_ONSET, Fiducials.T_PEAK, Fiducials.T_OFFSET),
}

StageRef = Stage | str | Mapping[str, Any]


def expand_points(key: str) -> tuple[Fiducials, ...]:
    if key in FIDUCIAL_GROUPS:
        return FIDUCIAL_GROUPS[key]
    try:
        return (Fiducials[key],)
    except KeyError:
        raise ValueError(
            f"Unknown fiducial or group {key!r}. "
            f"Fiducials: {[f.name for f in Fiducials]}; groups: {list(FIDUCIAL_GROUPS)}"
        ) from None


class AssignedStage(Stage):
    def __init__(
        self, stage: Stage, points: Iterable[Fiducials], label: str | None = None
    ) -> None:
        points = frozenset(points)
        if not points:
            raise PipelineError(f"No points assigned to '{stage.name}'.")
        unsupported = points - stage.provides
        if unsupported:
            raise PipelineError(
                f"'{stage.name}' cannot provide {sorted(f.name for f in unsupported)}; "
                f"it provides {sorted(f.name for f in stage.provides)}."
            )
        self._stage = stage
        self._points = points
        self._label = label

    @property
    def stage(self) -> Stage:
        return self._stage

    @property
    def name(self) -> str:
        return self._label or self._stage.name

    @property
    def requires(self) -> frozenset[Fiducials]:
        return self._stage.requires

    @property
    def provides(self) -> frozenset[Fiducials]:
        return self._points

    def apply(self, signal: ECGSignal, annotation: ECGAnnotation) -> ECGAnnotation:
        produced = self._stage.apply(signal, annotation)
        assigned = sorted(self._points)
        return annotation.filter_out(assigned).merge(produced.filter(assigned))

    def get_params(self) -> dict[str, Any]:
        return {
            "assigned_points": sorted(f.name for f in self._points),
            **self._stage.get_params(),
        }


def _canonical(ref: StageRef) -> Hashable:
    if isinstance(ref, Stage):
        return ("object", id(ref))
    if isinstance(ref, str):
        return (ref, "{}")
    unknown = set(ref) - {"name", "params"}
    if unknown or "name" not in ref:
        raise TypeError(
            f"A provider spec needs 'name' and optionally 'params', got {dict(ref)}"
        )
    return (
        ref["name"],
        json.dumps(ref.get("params") or {}, sort_keys=True, default=str),
    )


def _resolve(ref: StageRef) -> Stage | None:
    if isinstance(ref, Stage):
        return ref
    name, params = (
        (ref, None) if isinstance(ref, str) else (ref["name"], ref.get("params"))
    )
    if name == REFERENCE:
        if params:
            raise TypeError(f"'{REFERENCE}' takes no parameters.")
        return None
    return build_stage(name, params)


def build_assigned_pipeline(
    assign: Mapping[str, StageRef],
    default: StageRef | None = None,
) -> DetectionPipeline:
    if not assign and default is None:
        raise PipelineError("Assign at least one point or give a default component.")

    stages: dict[Hashable, Stage | None] = {}

    def provider(ref: StageRef) -> Hashable:
        key = _canonical(ref)
        if key not in stages:
            stages[key] = _resolve(ref)
        return key

    items = [(key, provider(ref)) for key, ref in assign.items()]
    default_key = provider(default) if default is not None else None
    if default_key is not None and stages[default_key] is None:
        raise PipelineError(
            f"'{REFERENCE}' cannot be the default provider; assign its points explicitly."
        )

    owner: dict[Fiducials, Hashable] = {}
    for key, pkey in items:
        if key in FIDUCIAL_GROUPS:
            stage = stages[pkey]
            points = [
                f for f in FIDUCIAL_GROUPS[key] if stage is None or f in stage.provides
            ]
            if not points:
                raise PipelineError(
                    f"'{stage.name}' provides none of the {key} points "
                    f"{[f.name for f in FIDUCIAL_GROUPS[key]]}."
                )
            owner.update({f: pkey for f in points})
    for key, pkey in items:
        if key not in FIDUCIAL_GROUPS:
            owner.update({f: pkey for f in expand_points(key)})

    if default_key is not None:
        for f in stages[default_key].provides:
            owner.setdefault(f, default_key)

    points_of: dict[Hashable, set[Fiducials]] = {pkey: set() for pkey in stages}
    for f, pkey in owner.items():
        points_of[pkey].add(f)
    for pkey, points in points_of.items():
        if not points:
            name = REFERENCE if stages[pkey] is None else stages[pkey].name
            raise PipelineError(f"'{name}' ends up with no points (all overridden?).")

    seeded = frozenset().union(
        *(points_of[pkey] for pkey, stage in stages.items() if stage is None)
    )
    components = [pkey for pkey, stage in stages.items() if stage is not None]
    if not components:
        raise PipelineError("Only the reference was assigned; there is nothing to run.")

    labels: dict[Hashable, str] = {}
    used: dict[str, int] = {}
    for pkey in components:
        base = stages[pkey].name
        used[base] = used.get(base, 0) + 1
        labels[pkey] = base if used[base] == 1 else f"{base}#{used[base]}"

    dependencies: dict[Hashable, set[Hashable]] = {}
    for pkey in components:
        stage = stages[pkey]
        needed: set[Hashable] = set()
        for f in stage.requires:
            if f in seeded:
                continue
            if f not in owner:
                raise PipelineError(
                    f"'{stage.name}' requires {f.name}, but no component is assigned "
                    f"to it (assign {f.name} to a detector, or to '{REFERENCE}')."
                )
            if owner[f] == pkey:
                raise PipelineError(
                    f"'{stage.name}' requires {f.name} but is also assigned it."
                )
            needed.add(owner[f])
        dependencies[pkey] = needed

    ordered: list[Hashable] = []
    remaining = list(components)
    while remaining:
        ready = next((p for p in remaining if dependencies[p] <= set(ordered)), None)
        if ready is None:
            raise PipelineError(
                "Circular dependency between "
                f"{[labels[p] for p in remaining]}: each needs points the other provides."
            )
        ordered.append(ready)
        remaining.remove(ready)

    return DetectionPipeline(
        tuple(AssignedStage(stages[p], points_of[p], labels[p]) for p in ordered),
        seeded,
    )
