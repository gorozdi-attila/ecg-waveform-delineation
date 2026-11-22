from collections.abc import Sequence

import numpy as np
import pandas as pd

_COUNT_COLUMNS = ("tp", "fp", "fn")


def _rates(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> dict[str, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        ppv = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        f1 = np.where(se + ppv > 0, 2 * se * ppv / (se + ppv), np.nan)
    return {"sensitivity": se, "ppv": ppv, "f1": f1}


def _pooled_error(
    group: pd.DataFrame, mean_col: str, std_col: str
) -> tuple[float, float]:
    n = group["tp"].to_numpy(dtype=float)
    mean = group[mean_col].to_numpy(dtype=float)
    std = group[std_col].to_numpy(dtype=float)
    ok = (n > 0) & np.isfinite(mean) & np.isfinite(std)
    if not ok.any():
        return float("nan"), float("nan")
    n, mean, std = n[ok], mean[ok], std[ok]
    total = n.sum()
    pooled_mean = float((n * mean).sum() / total)
    pooled_var = float((n * (std**2 + mean**2)).sum() / total - pooled_mean**2)
    return pooled_mean, float(np.sqrt(max(pooled_var, 0.0)))


def summarize(
    metrics: pd.DataFrame,
    group_by: Sequence[str] = ("method", "fiducial"),
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence) / 2.0
    rows: list[dict] = []

    for keys, group in metrics.groupby(list(group_by), sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        per_record = group.groupby("record")[list(_COUNT_COLUMNS)].sum()
        tp = per_record["tp"].to_numpy(dtype=float)
        fp = per_record["fp"].to_numpy(dtype=float)
        fn = per_record["fn"].to_numpy(dtype=float)

        micro = {
            k: float(v[0])
            for k, v in _rates(
                np.array([tp.sum()]), np.array([fp.sum()]), np.array([fn.sum()])
            ).items()
        }
        macro = {
            k: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            for k, v in _rates(tp, fp, fn).items()
        }

        row: dict = dict(zip(group_by, keys))
        row.update(
            n_records=len(per_record),
            n_reference=int(group["n_reference"].sum()),
            n_predicted=int(group["n_predicted"].sum()),
            tp=int(tp.sum()),
            fp=int(fp.sum()),
            fn=int(fn.sum()),
        )
        for name in ("sensitivity", "ppv", "f1"):
            row[f"micro_{name}"] = micro[name]
        for name in ("sensitivity", "ppv", "f1"):
            row[f"macro_{name}"] = macro[name]

        if len(per_record) >= 2 and n_bootstrap > 0:
            idx = rng.integers(0, len(per_record), size=(n_bootstrap, len(per_record)))
            boot = _rates(tp[idx].sum(axis=1), fp[idx].sum(axis=1), fn[idx].sum(axis=1))
            for name, values in boot.items():
                finite = values[np.isfinite(values)]
                lo, hi = (
                    np.quantile(finite, [alpha, 1 - alpha])
                    if finite.size
                    else (np.nan, np.nan)
                )
                row[f"micro_{name}_ci_low"] = float(lo)
                row[f"micro_{name}_ci_high"] = float(hi)
        else:
            for name in ("sensitivity", "ppv", "f1"):
                row[f"micro_{name}_ci_low"] = float("nan")
                row[f"micro_{name}_ci_high"] = float("nan")

        row["mean_error_ms"], row["std_error_ms"] = _pooled_error(
            group, "mean_error_ms", "std_error_ms"
        )
        row["mean_abs_error_ms"], row["std_abs_error_ms"] = _pooled_error(
            group, "mean_abs_error_ms", "std_abs_error_ms"
        )
        rows.append(row)

    return pd.DataFrame(rows)
