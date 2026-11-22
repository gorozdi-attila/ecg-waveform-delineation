import logging
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import wfdb

from ecg_waveform.config import DATA_DIR
from ecg_waveform.core import ECGAnnotation, ECGRecord, ECGSignal

from .base_loader import BaseDataLoader
from .mapper import FiducialMapper

logger = logging.getLogger(__name__)

AnnotationExtension = (
    str | dict[int | str, str] | Callable[[int, str | None], str | None] | None
)


class WFDBLoader(BaseDataLoader):
    def __init__(
        self,
        dataset_name: str,
        dataset_root: Path = DATA_DIR,
        annotation_extension: AnnotationExtension = None,
        symbol_mapper: FiducialMapper | None = None,
    ):
        super().__init__(dataset_name, dataset_root)
        self.annotation_extension = annotation_extension
        self.symbol_mapper = symbol_mapper

    def list_records(self) -> list[str]:
        root = Path(self.dataset_root)

        records_file = root / "RECORDS"
        if records_file.is_file():
            return [
                line.strip()
                for line in records_file.read_text().splitlines()
                if line.strip()
            ]

        names = [
            p.relative_to(root).with_suffix("").as_posix() for p in root.rglob("*.hea")
        ]
        if names:
            return sorted(
                names,
                key=lambda name: [
                    int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)
                ],
            )

        raise FileNotFoundError(
            f"No records found in {root}. Download the dataset first "
            "(scripts/download_database.py)."
        )

    def _resolve_extension(self, channel: int, lead_name: str | None) -> str | None:
        match self.annotation_extension:
            case None:
                return None
            case str() as ext:
                return ext
            case dict() as mapping:
                if lead_name is not None and lead_name in mapping:
                    return mapping[lead_name]
                return mapping.get(channel)
            case _ if callable(self.annotation_extension):
                return self.annotation_extension(channel, lead_name)
            case _:
                raise TypeError(
                    f"Invalid annotation_extension type: {type(self.annotation_extension)!r}"
                )

    def _load_annotation(
        self, record_path: Path, extension: str, channel: int
    ) -> ECGAnnotation:
        try:
            annotation = wfdb.rdann(str(record_path), extension)
        except Exception as e:
            raise FileNotFoundError(
                f"Could not load annotation '{extension}' for '{record_path}'."
            ) from e

        symbol = np.asarray(annotation.symbol)
        sample = np.asarray(annotation.sample, dtype=np.int64)

        chan = getattr(annotation, "chan", None)
        if chan is not None:
            chan_arr = np.asarray(chan)

            if chan_arr.size and np.unique(chan_arr).size > 1:
                mask = chan_arr == channel
                symbol = symbol[mask]
                sample = sample[mask]

        annotation = ECGAnnotation(symbol=symbol, sample=sample)

        if self.symbol_mapper is not None:
            annotation, report = self.symbol_mapper.translate_with_report(annotation)
            if report.n_orphan_boundaries:
                logger.warning(
                    "%s.%s: dropped %d onset/offset markers without an adjacent peak",
                    record_path.name,
                    extension,
                    report.n_orphan_boundaries,
                )

        return annotation

    def __getitem__(self, record_name: str) -> ECGRecord:
        record_path = self.dataset_root / record_name
        record = wfdb.rdrecord(str(record_path))

        signals = []
        for channel in range(record.n_sig):
            lead_name = record.sig_name[channel]
            extension = self._resolve_extension(channel, lead_name)

            annotation = None
            if extension is not None:
                annotation = self._load_annotation(record_path, extension, channel)

            signal = ECGSignal(
                sample=np.asarray(record.p_signal[:, channel]),
                sample_rate=int(record.fs),
                channel=channel,
                lead_name=lead_name,
                annotation=annotation,
            )
            signals.append(signal)

        return ECGRecord(
            record_name=record_name,
            signals=tuple(signals),
        )
