from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ecg_waveform.config import load_yaml
from ecg_waveform.core import parse_fiducial
from ecg_waveform.evaluation import ToleranceSpec


def _check_keys(
    mapping: Any, allowed: set[str], where: str, required: set[str] = frozenset()
) -> dict[str, Any]:
    if not isinstance(mapping, dict):
        raise TypeError(f"{where}: expected a mapping, got {type(mapping).__name__}")
    unknown = set(mapping) - allowed
    if unknown:
        raise TypeError(
            f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(allowed)}"
        )
    missing = required - set(mapping)
    if missing:
        raise TypeError(f"{where}: missing required key(s) {sorted(missing)}")
    return mapping


def _str_tuple(value: Any, where: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise TypeError(f"{where}: expected a list")
    return tuple(str(v) for v in value)


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    root: Path | None = None
    annotation_extension: Any = None
    mapper: str | None = "mapper/annotation_labels.yaml"
    records: tuple[str, ...] | None = None
    exclude_records: tuple[str, ...] = ()
    leads: tuple[str, ...] | None = None
    max_records: int | None = None
    development_records: tuple[str, ...] = ()
    test_records: tuple[str, ...] = ()
    evaluate_on: Literal["all", "development", "test"] = "all"
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Any) -> "DatasetConfig":
        raw = _check_keys(
            raw,
            {
                "name",
                "root",
                "annotation_extension",
                "mapper",
                "records",
                "exclude_records",
                "leads",
                "max_records",
                "split",
                "evaluate_on",
                "params",
            },
            "dataset",
            required={"name"},
        )
        split = _check_keys(
            raw.get("split") or {}, {"development", "test"}, "dataset.split"
        )
        development = (
            _str_tuple(split.get("development"), "dataset.split.development") or ()
        )
        test = _str_tuple(split.get("test"), "dataset.split.test") or ()

        if set(development) & set(test):
            raise ValueError(
                f"dataset.split: development and test overlap: "
                f"{sorted(set(development) & set(test))}"
            )

        evaluate_on = raw.get("evaluate_on", "all")
        if evaluate_on not in ("all", "development", "test"):
            raise ValueError("dataset.evaluate_on must be all, development or test")

        if evaluate_on != "all" and not (
            development if evaluate_on == "development" else test
        ):
            raise ValueError(
                f"dataset.evaluate_on={evaluate_on!r} requires "
                f"dataset.split.{evaluate_on}"
            )

        max_records = raw.get("max_records")
        if max_records is not None and int(max_records) < 1:
            raise ValueError("dataset.max_records must be >= 1")

        return cls(
            name=str(raw["name"]),
            root=Path(raw["root"]).expanduser() if raw.get("root") else None,
            annotation_extension=raw.get("annotation_extension"),
            mapper=raw.get("mapper", "mapper/annotation_labels.yaml"),
            records=_str_tuple(raw.get("records"), "dataset.records"),
            exclude_records=_str_tuple(
                raw.get("exclude_records"), "dataset.exclude_records"
            )
            or (),
            leads=_str_tuple(raw.get("leads"), "dataset.leads"),
            max_records=None if max_records is None else int(max_records),
            development_records=development,
            test_records=test,
            evaluate_on=evaluate_on,
            params=dict(raw.get("params") or {}),
        )


@dataclass(frozen=True)
class MethodConfig:
    name: str
    stages: tuple[Any, ...] | None = None
    assign: dict[str, Any] | None = None
    default: Any = None
    seeded: tuple[Any, ...] = ()
    preprocessing_steps: tuple[dict[str, Any], ...] | None = None

    @classmethod
    def from_dict(cls, name: str, raw: Any) -> "MethodConfig":
        where = f"methods.{name}"
        raw = _check_keys(
            raw, {"stages", "assign", "default", "seeded", "preprocessing"}, where
        )

        has_stages, has_assign = "stages" in raw, "assign" in raw
        if has_stages == has_assign:
            raise TypeError(f"{where}: give exactly one of 'stages' or 'assign'")

        try:
            seeded = tuple(parse_fiducial(v) for v in (raw.get("seeded") or ()))
        except (ValueError, TypeError) as error:
            raise ValueError(f"{where}.seeded: invalid fiducial: {error}") from error

        if has_assign and seeded:
            raise ValueError(f"{where}: 'seeded' is only supported with 'stages'")

        if has_stages:
            stages = raw["stages"]
            if not isinstance(stages, list) or not stages:
                raise ValueError(f"{where}.stages: expected a non-empty list")

        if has_assign and not isinstance(raw["assign"], dict):
            raise ValueError(f"{where}.assign: expected a mapping")

        return cls(
            name=name,
            stages=tuple(raw["stages"]) if has_stages else None,
            assign=dict(raw["assign"]) if has_assign else None,
            default=raw.get("default"),
            seeded=seeded,
            preprocessing_steps=(
                _parse_preprocessing(raw["preprocessing"], f"{where}.preprocessing")
                if "preprocessing" in raw
                else None
            ),
        )


def _parse_preprocessing(raw: Any, where: str) -> tuple[dict[str, Any], ...]:
    if raw is None or raw is False or raw == "none":
        return ()

    raw = _check_keys(raw, {"enabled", "steps", "file"}, where)

    if raw.get("enabled", True) is False:
        return ()

    if "file" in raw and "steps" in raw:
        raise ValueError(f"{where}: give 'steps' or 'file', not both")

    steps = load_yaml(raw["file"]).get("steps") if "file" in raw else raw.get("steps")

    if not isinstance(steps, list):
        raise TypeError(f"{where}: 'steps' must be a list")

    for step in steps:
        _check_keys(step, {"name", "params"}, f"{where}.steps[]", required={"name"})

    return tuple(dict(s) for s in steps)


@dataclass(frozen=True)
class EvaluationConfig:
    fiducials: tuple[Any, ...] | None = None
    tolerance: ToleranceSpec = field(default_factory=ToleranceSpec)
    restrict_to_annotated_region: bool = True
    skip_first_s: float = 0.0
    bootstrap_samples: int = 1000
    confidence: float = 0.95

    @classmethod
    def from_dict(cls, raw: Any) -> "EvaluationConfig":
        raw = _check_keys(
            raw or {},
            {
                "fiducials",
                "tolerance_ms",
                "restrict_to_annotated_region",
                "skip_first_s",
                "bootstrap_samples",
                "confidence",
            },
            "evaluation",
        )

        fiducials = raw.get("fiducials")

        if fiducials is None or (isinstance(fiducials, str) and fiducials == "all"):
            parsed = None
        else:
            if isinstance(fiducials, (str, bytes)) or not isinstance(
                fiducials, (list, tuple)
            ):
                raise ValueError("evaluation.fiducials: expected a list or 'all'")

            try:
                parsed = tuple(parse_fiducial(v) for v in fiducials)
            except (ValueError, TypeError) as error:
                raise ValueError(
                    f"evaluation.fiducials: invalid fiducial: {error}"
                ) from error

        confidence = float(raw.get("confidence", 0.95))
        if not 0.0 < confidence < 1.0:
            raise ValueError("evaluation.confidence must be in (0, 1)")

        try:
            tolerance = ToleranceSpec.from_config(raw.get("tolerance_ms", 50.0))
        except (TypeError, ValueError) as error:
            raise ValueError(f"evaluation.tolerance_ms: {error}") from error

        return cls(
            fiducials=parsed,
            tolerance=tolerance,
            restrict_to_annotated_region=bool(
                raw.get("restrict_to_annotated_region", True)
            ),
            skip_first_s=float(raw.get("skip_first_s", 0.0)),
            bootstrap_samples=int(raw.get("bootstrap_samples", 1000)),
            confidence=confidence,
        )


@dataclass(frozen=True)
class OutputConfig:
    directory: Path | None = None
    save: bool = True

    @classmethod
    def from_dict(cls, raw: Any) -> "OutputConfig":
        raw = _check_keys(raw or {}, {"directory", "save"}, "output")
        return cls(
            directory=Path(raw["directory"]).expanduser()
            if raw.get("directory")
            else None,
            save=bool(raw.get("save", True)),
        )


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    dataset: DatasetConfig
    methods: dict[str, MethodConfig]
    preprocessing_steps: tuple[dict[str, Any], ...] = ()
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    seed: int = 0
    description: str = ""
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        raw = _check_keys(
            raw,
            {
                "experiment",
                "dataset",
                "preprocessing",
                "methods",
                "evaluation",
                "output",
            },
            "experiment config",
            required={"experiment", "dataset", "methods"},
        )

        meta = _check_keys(
            raw["experiment"],
            {"name", "description", "seed"},
            "experiment",
            {"name"},
        )

        methods_raw = raw["methods"]
        if not isinstance(methods_raw, dict) or not methods_raw:
            raise ValueError("methods: expected a non-empty mapping")

        return cls(
            name=str(meta["name"]),
            description=str(meta.get("description", "")),
            seed=int(meta.get("seed", 0)),
            dataset=DatasetConfig.from_dict(raw["dataset"]),
            preprocessing_steps=_parse_preprocessing(
                raw.get("preprocessing"), "preprocessing"
            ),
            methods={
                str(k): MethodConfig.from_dict(str(k), v)
                for k, v in methods_raw.items()
            },
            evaluation=EvaluationConfig.from_dict(raw.get("evaluation")),
            output=OutputConfig.from_dict(raw.get("output")),
            raw=raw,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        return cls.from_dict(load_yaml(path))
