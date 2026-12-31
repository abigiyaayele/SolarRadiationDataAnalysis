"""Typed access to ``configs/assessment.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path("configs/assessment.yaml")


@dataclass(frozen=True)
class Station:
    key: str
    name: str
    country: str
    latitude: float
    longitude: float
    elevation: float
    utc_offset: int
    file: str


@dataclass(frozen=True)
class Paths:
    raw: Path
    results: Path


@dataclass(frozen=True)
class QualitySettings:
    max_interpolated_gap_minutes: int
    min_daytime_coverage: float
    min_valid_days_per_month: int


@dataclass(frozen=True)
class PVSystem:
    tilt_degrees: float
    azimuth_degrees: float
    temperature_coefficient: float
    system_losses: float
    inverter_efficiency: float
    albedo: float


@dataclass(frozen=True)
class SoilingSettings:
    recovery_step: float
    clean_quantile: float
    cleaning_intervals: tuple[int, ...]


@dataclass(frozen=True)
class StatisticsSettings:
    bootstrap_samples: int
    block_days: int
    confidence: float
    seed: int


@dataclass(frozen=True)
class Config:
    paths: Paths
    archive: str
    stations: dict[str, Station]
    quality: QualitySettings
    pv_system: PVSystem
    soiling: SoilingSettings
    statistics: StatisticsSettings


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """Read the YAML file. Relative paths in it are relative to the working directory."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    stations = {key: Station(key=key, **values) for key, values in raw["stations"].items()}
    soiling = raw["soiling"] | {"cleaning_intervals": tuple(raw["soiling"]["cleaning_intervals"])}
    return Config(
        paths=Paths(**{key: Path(value) for key, value in raw["paths"].items()}),
        archive=raw["archive"],
        stations=stations,
        quality=QualitySettings(**raw["quality"]),
        pv_system=PVSystem(**raw["pv_system"]),
        soiling=SoilingSettings(**soiling),
        statistics=StatisticsSettings(**raw["statistics"]),
    )
