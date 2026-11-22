import hashlib
import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .dataset import BeatWindowDataset, PreparedLead, prepare_leads
from .labels import CLASS_NAMES, IGNORE
from .model import ECGUNet1D, build_model, save_bundle
from .windows import WindowSpec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    spec: WindowSpec = field(default_factory=WindowSpec)
    base_channels: int = 16
    depth: int = 3
    dropout: float = 0.1
    epochs: int = 40
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 8
    jitter_ms: float = 40.0
    noise_std: float = 0.05
    wander_amplitude: float = 0.3
    dice_weight: float = 0.5
    seed: int = 0
    device: str = "cpu"

    @property
    def model_kwargs(self) -> dict[str, Any]:
        return {
            "base_channels": self.base_channels,
            "depth": self.depth,
            "dropout": self.dropout,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TrainConfig":
        raw = dict(raw)
        spec = WindowSpec.from_dict(raw.pop("window", None))
        unknown = set(raw) - set(cls.__dataclass_fields__) - {"spec"}
        if unknown:
            raise ValueError(f"training: unknown key(s) {sorted(unknown)}")
        return cls(spec=spec, **{k: v for k, v in raw.items() if k != "spec"})


@dataclass
class TrainResult:
    checkpoint: Path
    best_epoch: int
    best_val_f1: float
    history: list[dict[str, float]]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(leads: list[PreparedLead]) -> torch.Tensor:
    counts = np.zeros(len(CLASS_NAMES))
    for lead in leads:
        valid = lead.mask[lead.mask >= 0]
        counts += np.bincount(valid, minlength=len(CLASS_NAMES))
    weights = (counts.sum() / np.maximum(counts, 1)) ** 0.5
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    valid = (target != IGNORE).unsqueeze(1)
    probs = logits.softmax(dim=1) * valid
    onehot = F.one_hot(target.clamp(min=0), logits.shape[1]).permute(0, 2, 1) * valid
    dims = (0, 2)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    dice = (2 * inter + 1.0) / (denom + 1.0)
    return 1.0 - dice[1:].mean()


def _evaluate(
    model: ECGUNet1D, loader: DataLoader, criterion: Callable, device: str
) -> tuple[float, float]:
    model.eval()
    total, n = 0.0, 0
    tp = np.zeros(len(CLASS_NAMES))
    fp = np.zeros_like(tp)
    fn = np.zeros_like(tp)
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total += float(criterion(logits, y)) * len(x)
            n += len(x)
            pred, valid = logits.argmax(1), y != IGNORE
            for c in range(len(CLASS_NAMES)):
                p, t = (pred == c) & valid, (y == c) & valid
                tp[c] += int((p & t).sum())
                fp[c] += int((p & ~t).sum())
                fn[c] += int((~p & t).sum())
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return total / max(n, 1), float(f1[1:].mean())


def train(
    train_leads: list[PreparedLead],
    val_leads: list[PreparedLead],
    config: TrainConfig,
    checkpoint: str | Path,
    meta: dict[str, Any] | None = None,
) -> TrainResult:
    if not train_leads or not val_leads:
        raise ValueError("need at least one training and one validation lead")

    set_seed(config.seed)
    spec = config.spec
    jitter = round(config.jitter_ms / 1000 * spec.fs)
    train_set = BeatWindowDataset(
        train_leads,
        spec,
        augment=True,
        jitter_samples=jitter,
        noise_std=config.noise_std,
        wander_amplitude=config.wander_amplitude,
        seed=config.seed,
    )
    val_set = BeatWindowDataset(val_leads, spec)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_set, batch_size=config.batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(val_set, batch_size=config.batch_size)

    device = config.device
    model = build_model(spec, **config.model_kwargs).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
    weights = class_weights(train_leads).to(device)

    def criterion(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, y, weight=weights, ignore_index=IGNORE)
        return ce + config.dice_weight * dice_loss(logits, y)

    history: list[dict[str, float]] = []
    best_f1, best_epoch = -1.0, 0
    for epoch in range(1, config.epochs + 1):
        train_set.set_epoch(epoch)
        model.train()
        running, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(x)
            seen += len(x)
        scheduler.step()

        val_loss, val_f1 = _evaluate(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / seen,
                "val_loss": val_loss,
                "val_f1": val_f1,
            }
        )
        logger.info(
            "epoch %d train %.4f val %.4f f1 %.4f",
            epoch,
            running / seen,
            val_loss,
            val_f1,
        )

        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            save_bundle(
                checkpoint,
                model,
                spec,
                config.model_kwargs,
                meta={
                    **(meta or {}),
                    "train_config": asdict(config),
                    "best_epoch": epoch,
                    "val_f1": val_f1,
                },
            )
        elif epoch - best_epoch >= config.patience:
            break

    return TrainResult(Path(checkpoint), best_epoch, best_f1, history)


def split_records(
    development: Iterable[str],
    val_records: Iterable[str] | None = None,
    val_fraction: float = 0.1,
    seed: int = 0,
) -> tuple[list[str], list[str]]:
    dev = list(development)
    if val_records is not None:
        val = list(val_records)
        missing = set(val) - set(dev)
        if missing:
            raise ValueError(f"val_records not in development split: {sorted(missing)}")
    else:
        if not 0 < val_fraction < 1:
            raise ValueError("val_fraction must be in (0, 1)")
        order = np.random.default_rng(seed).permutation(len(dev))
        n_val = max(1, round(val_fraction * len(dev)))
        val = [dev[i] for i in sorted(order[:n_val])]
    train_records = [r for r in dev if r not in set(val)]
    if not train_records:
        raise ValueError("no training records left after the validation split")
    return train_records, val


def train_from_config(
    raw: dict[str, Any],
    output: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> TrainResult:
    from ecg_waveform.config import RESULTS_DIR
    from ecg_waveform.experiment.config import DatasetConfig, _parse_preprocessing
    from ecg_waveform.experiment.runner import build_loader
    from ecg_waveform.signal.preprocessing import Preprocessor

    meta_cfg = raw.get("experiment", {})
    name = str(meta_cfg.get("name", "cnn_window"))
    training = dict(raw.get("training", {}))
    val_records = training.pop("val_records", None)
    val_fraction = float(training.pop("val_fraction", 0.1))
    config = TrainConfig.from_dict({"seed": int(meta_cfg.get("seed", 0)), **training})

    dataset = DatasetConfig.from_dict(raw["dataset"])
    excluded = set(dataset.exclude_records)
    development = [r for r in dataset.development_records if r not in excluded]
    if not development:
        raise ValueError("dataset.split.development must list the training records")
    train_records, val_names = split_records(
        development, val_records, val_fraction, config.seed
    )

    steps = _parse_preprocessing(raw.get("preprocessing"), "preprocessing")
    preprocessor = Preprocessor(list(steps)) if steps else None
    loader = build_loader(dataset)

    def load(names: list[str]) -> list[PreparedLead]:
        signals = []
        for record_name in names:
            if progress:
                progress(record_name)
            for signal in loader[record_name]:
                if dataset.leads is not None and signal.lead_name not in dataset.leads:
                    continue
                signals.append(preprocessor(signal) if preprocessor else signal)
        return prepare_leads(signals, config.spec)

    train_leads, val_leads = load(train_records), load(val_names)
    meta = {
        "experiment": name,
        "config_hash": hashlib.sha256(
            json.dumps(raw, sort_keys=True, default=str).encode()
        ).hexdigest(),
        "train_records": train_records,
        "val_records": val_names,
        "excluded_records": sorted(excluded),
        "preprocessing_steps": list(steps),
    }
    checkpoint = Path(output) if output else RESULTS_DIR / "models" / f"{name}.pt"
    return train(train_leads, val_leads, config, checkpoint, meta)
