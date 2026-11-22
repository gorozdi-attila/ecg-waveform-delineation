import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_waveform.config import DATA_DIR
from ecg_waveform.core import ECGSignal, Fiducials
from ecg_waveform.data import (
    BaseDataLoader,
    FiducialMapper,
    WFDBLoader,
)
from ecg_waveform.detection import (
    DetectionPipeline,
    build_assigned_pipeline,
    build_pipeline,
)
from ecg_waveform.evaluation import annotated_region, compute_metrics, summarize
from ecg_waveform.signal.preprocessing import Preprocessor

from .config import DatasetConfig, ExperimentConfig, MethodConfig
from .results import ExperimentResult

logger = logging.getLogger(__name__)


def build_loader(dataset: DatasetConfig) -> BaseDataLoader:
    mapper = FiducialMapper.from_yaml(dataset.mapper) if dataset.mapper else None

    return WFDBLoader(
        dataset.name,
        dataset_root=dataset.root if dataset.root is not None else DATA_DIR,
        annotation_extension=dataset.annotation_extension,
        symbol_mapper=mapper,
    )


def build_method_pipeline(method: MethodConfig) -> DetectionPipeline:
    if method.assign is not None:
        return build_assigned_pipeline(method.assign, method.default)
    return build_pipeline(list(method.stages or ()), seeded=method.seeded)


def build_pipelines(config: ExperimentConfig) -> dict[str, DetectionPipeline]:
    pipelines = {}
    for name, method in config.methods.items():
        try:
            pipelines[name] = build_method_pipeline(method)
        except Exception as error:
            raise ValueError(f"methods.{name}: {error}") from error
    return pipelines


def select_records(available: list[str], dataset: DatasetConfig) -> list[str]:
    if dataset.records is not None:
        unknown = [r for r in dataset.records if r not in available]
        if unknown:
            raise ValueError(f"dataset.records not found in the dataset: {unknown}")
        records = list(dataset.records)
    else:
        records = list(available)

    excluded = set(dataset.exclude_records)
    records = [r for r in records if r not in excluded]

    if dataset.evaluate_on != "all":
        chosen = set(
            dataset.development_records
            if dataset.evaluate_on == "development"
            else dataset.test_records
        )
        records = [r for r in records if r in chosen]

    if dataset.max_records is not None:
        records = records[: dataset.max_records]
    if not records:
        raise ValueError("No records selected by the dataset configuration.")
    return records


def _num(value: float | None) -> float:
    return np.nan if value is None else float(value)


def run_experiment(
    config: ExperimentConfig | str | Path,
    *,
    loader: BaseDataLoader | None = None,
    fail_fast: bool = False,
    progress: Callable[[str], None] | None = None,
) -> ExperimentResult:
    cfg = (
        config
        if isinstance(config, ExperimentConfig)
        else ExperimentConfig.from_yaml(config)
    )
    pipelines = build_pipelines(cfg)
    loader = loader or build_loader(cfg.dataset)
    records = select_records(loader.list_records(), cfg.dataset)

    preprocessors: dict[str, Preprocessor | None] = {}

    def preprocessor_for(method: MethodConfig) -> tuple[str, Preprocessor | None]:
        steps = (
            cfg.preprocessing_steps
            if method.preprocessing_steps is None
            else method.preprocessing_steps
        )
        key = json.dumps(steps, sort_keys=True)
        if key not in preprocessors:
            preprocessors[key] = Preprocessor(list(steps)) if steps else None
        return key, preprocessors[key]

    metric_rows: list[dict] = []
    runtime_rows: list[dict] = []
    skipped_rows: list[dict] = []
    failure_rows: list[dict] = []

    def fail(
        record: str, lead: str | None, method: str | None, stage: str, error: Exception
    ) -> None:
        if fail_fast:
            raise error
        logger.error(
            "%s/%s/%s [%s]: %s: %s",
            record,
            lead,
            method,
            stage,
            type(error).__name__,
            error,
        )
        failure_rows.append(
            {
                "record": record,
                "lead": lead,
                "method": method,
                "stage": stage,
                "error_type": type(error).__name__,
                "message": str(error),
            }
        )

    for record_name in records:
        if progress:
            progress(record_name)
        try:
            record = loader[record_name]
        except FileNotFoundError as error:
            fail(record_name, None, None, "load", error)
            continue

        for signal in record:
            lead = signal.lead_name
            if (
                cfg.dataset.leads is not None
                and lead not in cfg.dataset.leads
                and str(signal.channel) not in cfg.dataset.leads
            ):
                continue
            reference = signal.annotation
            if reference is None or len(reference) == 0:
                skipped_rows.append(
                    {
                        "record": record_name,
                        "lead": lead,
                        "method": None,
                        "reason": "no reference annotation",
                    }
                )
                continue

            fs = signal.sample_rate
            region = None
            if cfg.evaluation.restrict_to_annotated_region:
                region = annotated_region(
                    reference, start_sample=round(cfg.evaluation.skip_first_s * fs)
                )
                if region is None:
                    skipped_rows.append(
                        {
                            "record": record_name,
                            "lead": lead,
                            "method": None,
                            "reason": "empty evaluation region",
                        }
                    )
                    continue

            prepared: dict[str, ECGSignal] = {}

            for method_name, pipeline in pipelines.items():
                method = cfg.methods[method_name]

                missing = [
                    f.name for f in pipeline.seeded if len(reference.filter(f)) == 0
                ]
                if missing:
                    skipped_rows.append(
                        {
                            "record": record_name,
                            "lead": lead,
                            "method": method_name,
                            "reason": f"reference lacks seeded fiducials {missing}",
                        }
                    )
                    continue

                try:
                    key, preprocessor = preprocessor_for(method)
                    if key not in prepared:
                        prepared[key] = preprocessor(signal) if preprocessor else signal
                    work = prepared[key]
                    to_work = work.sample_rate / fs
                    seed = reference.rescale(to_work) if pipeline.seeded else None
                    result = pipeline.run(work, seed=seed)

                    predicted = result.annotation.rescale(fs / work.sample_rate)
                except FileNotFoundError as error:
                    fail(record_name, lead, method_name, "run", error)
                    continue

                runtime_rows.append(
                    {
                        "record": record_name,
                        "lead": lead,
                        "method": method_name,
                        "n_samples": signal.n_samples,
                        "duration_s": signal.n_samples / fs,
                        "runtime_s": result.runtime_s,
                    }
                )

                wanted = cfg.evaluation.fiducials
                for fiducial in Fiducials:
                    if fiducial not in pipeline.provides or (
                        wanted is not None and fiducial not in wanted
                    ):
                        continue
                    if len(reference.filter(fiducial)) == 0:
                        continue
                    tolerance_ms = cfg.evaluation.tolerance.for_fiducial(fiducial)
                    try:
                        m = compute_metrics(
                            signal,
                            reference,
                            predicted,
                            fiducial,
                            tolerance_ms=tolerance_ms,
                            region=region,
                        )
                    except (RuntimeError, ValueError) as error:
                        fail(record_name, lead, method_name, "evaluate", error)
                        continue

                    metric_rows.append(
                        {
                            "experiment": cfg.name,
                            "method": method_name,
                            "record": record_name,
                            "lead": lead,
                            "channel": signal.channel,
                            "fiducial": fiducial.name,
                            "symbol": fiducial.value,
                            "sample_rate": fs,
                            "tolerance_ms": tolerance_ms,
                            "eval_start": -1 if region is None else region[0],
                            "eval_end": -1 if region is None else region[1],
                            "n_reference": m.n_reference,
                            "n_predicted": m.n_predicted,
                            "tp": m.true_positives,
                            "fp": m.false_positives,
                            "fn": m.false_negatives,
                            "sensitivity": m.sensitivity,
                            "ppv": m.ppv,
                            "f1": m.f1,
                            "mean_error_ms": _num(m.mean_timing_error_ms),
                            "std_error_ms": _num(m.std_timing_error_ms),
                            "mean_abs_error_ms": _num(m.mean_absolute_timing_error_ms),
                            "std_abs_error_ms": _num(m.std_absolute_timing_error_ms),
                        }
                    )

    metrics = pd.DataFrame(metric_rows)
    summary = (
        summarize(
            metrics,
            n_bootstrap=cfg.evaluation.bootstrap_samples,
            confidence=cfg.evaluation.confidence,
            seed=cfg.seed,
        )
        if not metrics.empty
        else pd.DataFrame()
    )

    return ExperimentResult(
        config=cfg,
        metrics=metrics,
        summary=summary,
        runtimes=pd.DataFrame(runtime_rows),
        skipped=pd.DataFrame(
            skipped_rows, columns=["record", "lead", "method", "reason"]
        ),
        failures=pd.DataFrame(
            failure_rows,
            columns=["record", "lead", "method", "stage", "error_type", "message"],
        ),
    )
