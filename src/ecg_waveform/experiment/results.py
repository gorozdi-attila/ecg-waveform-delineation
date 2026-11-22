import json
import platform
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import pandas as pd
import yaml

from ecg_waveform.config import RESULTS_DIR

from .config import ExperimentConfig


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    metrics: pd.DataFrame
    summary: pd.DataFrame
    runtimes: pd.DataFrame
    skipped: pd.DataFrame
    failures: pd.DataFrame

    @property
    def ok(self) -> bool:
        return self.failures.empty

    def default_directory(self) -> Path:
        return self.config.output.directory or (
            RESULTS_DIR / "experiments" / self.config.name
        )

    def manifest(self) -> dict:
        cfg = self.config
        versions = {}
        for pkg in ("numpy", "scipy", "pandas", "PyWavelets", "wfdb", "ecg_waveform"):
            try:
                versions[pkg] = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                versions[pkg] = None
        return {
            "seed": cfg.seed,
            "python": platform.python_version(),
            "packages": versions,
            "preprocessing_steps": cfg.preprocessing_steps,
            "method_preprocessing_steps": {
                n: m.preprocessing_steps for n, m in cfg.methods.items()
            },
        }

    def save(self, directory: str | Path | None = None) -> Path:
        out = Path(directory) if directory is not None else self.default_directory()
        out.mkdir(parents=True, exist_ok=True)

        self.metrics.to_csv(out / "metrics.csv", index=False)
        self.summary.to_csv(out / "summary.csv", index=False)
        self.runtimes.to_csv(out / "runtimes.csv", index=False)
        self.skipped.to_csv(out / "skipped.csv", index=False)
        self.failures.to_csv(out / "failures.csv", index=False)

        (out / "manifest.json").write_text(
            json.dumps(self.manifest(), indent=2, default=str), encoding="utf-8"
        )

        with (out / "config.resolved.yaml").open("w", encoding="utf-8") as file:
            yaml.safe_dump(self.config.raw, file, sort_keys=False, allow_unicode=True)
        return out
