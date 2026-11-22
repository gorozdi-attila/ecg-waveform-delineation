import logging
import sys
from argparse import ArgumentParser

import pandas as pd

from ecg_waveform.experiment import (
    ExperimentConfig,
    run_experiment,
)

_SUMMARY_COLUMNS = [
    "method",
    "fiducial",
    "n_records",
    "n_reference",
    "tp",
    "fp",
    "fn",
    "micro_sensitivity",
    "micro_ppv",
    "micro_f1",
    "micro_f1_ci_low",
    "micro_f1_ci_high",
    "mean_error_ms",
    "std_error_ms",
]


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Run a detection experiment with config.")
    parser.add_argument(
        "config", help="experiment YAML (path, or relative to configs/)"
    )
    parser.add_argument(
        "--output-dir", help="override the output directory"
    )
    parser.add_argument(
        "--no-save", action="store_true", help="do not write result files"
    )
    parser.add_argument(
        "--fail-fast", action="store_true", help="abort on the first error"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    try:
        config = ExperimentConfig.from_yaml(args.config)
        result = run_experiment(
            config,
            fail_fast=args.fail_fast,
            progress=(lambda name: print(f"  record {name}")) if args.verbose else None,
        )
    except (ValueError, TypeError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if not result.summary.empty:
        columns = [c for c in _SUMMARY_COLUMNS if c in result.summary.columns]
        with pd.option_context(
            "display.width",
            200,
            "display.max_columns",
            None,
            "display.float_format",
            "{:.4f}".format,
        ):
            print(result.summary[columns].to_string(index=False))
    else:
        print("No metrics were produced.", file=sys.stderr)

    if len(result.skipped):
        print(
            f"\n{len(result.skipped)} (record, lead, method) combinations were skipped; see skipped.csv",
            file=sys.stderr,
        )
    if not result.ok:
        print(f"\n{len(result.failures)} failure(s); see failures.csv", file=sys.stderr)

    if not args.no_save and config.output.save:
        out = result.save(args.output_dir)
        print(f"\nResults written to {out}")

    return 0 if result.ok and not result.metrics.empty else 1


if __name__ == "__main__":
    raise SystemExit(main())
