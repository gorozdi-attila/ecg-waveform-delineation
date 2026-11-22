from abc import ABC, abstractmethod

from ecg_waveform.core import Configurable, ECGAnnotation, ECGSignal, Fiducials


class Stage(Configurable, ABC):
    __slots__ = ()

    @property
    @abstractmethod
    def requires(self) -> frozenset[Fiducials]: ...

    @property
    @abstractmethod
    def provides(self) -> frozenset[Fiducials]: ...

    @abstractmethod
    def apply(self, signal: ECGSignal, annotation: ECGAnnotation) -> ECGAnnotation: ...
