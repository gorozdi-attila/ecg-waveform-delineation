import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .labels import CLASS_NAMES
from .windows import WindowSpec


def _block(c_in: int, c_out: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(2):
        layers += [
            nn.Conv1d(c_in if i == 0 else c_out, c_out, kernel_size=5, padding=2),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
        ]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class ECGUNet1D(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        n_classes: int = len(CLASS_NAMES),
        base_channels: int = 16,
        depth: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.depth = depth
        widths = [base_channels * 2**i for i in range(depth + 1)]

        self.down = nn.ModuleList(
            _block(c_in, c_out, dropout)
            for c_in, c_out in zip([in_channels, *widths[:-2]], widths[:-1])
        )
        self.pool = nn.MaxPool1d(2)
        self.bottom = _block(widths[-2], widths[-1], dropout)
        self.up = nn.ModuleList(
            nn.ConvTranspose1d(widths[i + 1], widths[i], kernel_size=2, stride=2)
            for i in reversed(range(depth))
        )
        self.merge = nn.ModuleList(
            _block(2 * widths[i], widths[i], dropout) for i in reversed(range(depth))
        )
        self.head = nn.Conv1d(widths[0], n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] % 2**self.depth:
            raise ValueError(
                f"input length {x.shape[-1]} must be divisible by {2**self.depth}"
            )
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottom(x)
        for up, merge in zip(self.up, self.merge):
            x = merge(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)


def build_model(spec: WindowSpec, **model_kwargs: Any) -> ECGUNet1D:
    return ECGUNet1D(in_channels=spec.n_channels, **model_kwargs)


def save_bundle(
    path: str | Path,
    model: ECGUNet1D,
    spec: WindowSpec,
    model_kwargs: dict[str, Any],
    meta: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads(json.dumps(meta or {}, default=str))
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "spec": spec.to_dict(),
            "model_kwargs": dict(model_kwargs),
            "classes": list(CLASS_NAMES),
            "meta": meta,
        },
        path,
    )
    return path


def load_bundle(
    path: str | Path, device: str = "cpu"
) -> tuple[ECGUNet1D, WindowSpec, dict[str, Any]]:
    bundle = torch.load(Path(path), map_location=device, weights_only=True)
    spec = WindowSpec.from_dict(bundle["spec"])
    model = build_model(spec, **bundle["model_kwargs"])
    model.load_state_dict(bundle["state_dict"])
    return model.to(device).eval(), spec, bundle["meta"]
