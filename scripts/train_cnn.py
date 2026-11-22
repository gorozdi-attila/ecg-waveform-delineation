import logging
import sys
from argparse import ArgumentParser

from ecg_waveform.config import load_yaml
from ecg_waveform.detection.ml.training import train_from_config


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Train the R-centred CNN delineator.")
    parser.add_argument("config", help="training YAML (path, or relative to configs/)")
    parser.add_argument(
        "--output", help="checkpoint path (default results/models/<name>.pt)"
    )
    parser.add_argument("--device", help="override training.device, e.g. cuda")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    raw = load_yaml(args.config)
    if args.device:
        raw.setdefault("training", {})["device"] = args.device

    try:
        result = train_from_config(
            raw, args.output, progress=print if args.verbose else None
        )
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(f"best epoch {result.best_epoch}, val F1 {result.best_val_f1:.4f}")
    print(f"checkpoint: {result.checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
