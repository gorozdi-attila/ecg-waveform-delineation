import importlib
import importlib.util
import pkgutil
from collections.abc import Callable
from typing import Any

from ecg_waveform.core import Registry

from .base_detector import BasePQRSTDelineator, BasePQRSTDetector
from .stage import Stage

STAGES: Registry[Stage] = Registry("stage")

_PACKAGES = (
    "ecg_waveform.detection.classical",
    "ecg_waveform.detection.deep",
)


def register_stage(name: str) -> Callable[[type[Stage]], type[Stage]]:
    return STAGES.register(name)


def _register_as(base: type[Stage], name: str) -> Callable[[type], type]:
    def decorator(cls: type) -> type:
        if not issubclass(cls, base):
            raise TypeError(f"{cls.__name__} must subclass {base.__name__}")
        return STAGES.register(name)(cls)

    return decorator


def register_detector(
    name: str,
) -> Callable[[type[BasePQRSTDetector]], type[BasePQRSTDetector]]:
    return _register_as(BasePQRSTDetector, name)


def register_delineator(
    name: str,
) -> Callable[[type[BasePQRSTDelineator]], type[BasePQRSTDelineator]]:
    return _register_as(BasePQRSTDelineator, name)


def build_stage(name: str, params: dict[str, Any] | None = None) -> Stage:
    return STAGES.build(name, params)


def _build_as(base: type[Stage], name: str, params: dict[str, Any] | None) -> Any:
    stage = STAGES.build(name, params)
    if not isinstance(stage, base):
        raise TypeError(f"'{name}' is a {type(stage).__name__}, not a {base.__name__}")
    return stage


def build_detector(
    name: str, params: dict[str, Any] | None = None
) -> BasePQRSTDetector:
    return _build_as(BasePQRSTDetector, name, params)


def build_delineator(
    name: str, params: dict[str, Any] | None = None
) -> BasePQRSTDelineator:
    return _build_as(BasePQRSTDelineator, name, params)


def available_stages() -> list[str]:
    return STAGES.names()


def available_detectors() -> list[str]:
    return [n for n in STAGES if issubclass(STAGES.get(n), BasePQRSTDetector)]


def available_delineators() -> list[str]:
    return [n for n in STAGES if issubclass(STAGES.get(n), BasePQRSTDelineator)]


def discover() -> None:
    for package_name in _PACKAGES:
        if importlib.util.find_spec(package_name) is None:
            continue
        package = importlib.import_module(package_name)
        for module in pkgutil.walk_packages(
            package.__path__, prefix=f"{package_name}."
        ):
            importlib.import_module(module.name)
