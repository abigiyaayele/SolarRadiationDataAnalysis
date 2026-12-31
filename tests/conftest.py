"""Synthetic stations with known answers. They are test inputs only, never results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
import pytest

from solar_potential.config import Config, Station, load_config
from solar_potential.load import MEASUREMENTS
from solar_potential.quality import solar_geometry

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def config() -> Config:
    return load_config(ROOT / "configs/assessment.yaml")


@pytest.fixture(scope="session")
def station(config: Config) -> Station:
    return config.stations["malanville"]


def make_station_data(
    station: Station, start: str, days: int, cloud: float = 1.0, seed: int = 0
) -> pd.DataFrame:
    """Clear-sky irradiance, dimmed by ``cloud``, in the published column layout."""
    index = pd.date_range(f"{start} 00:01", periods=days * 1440, freq="min", name="Timestamp")
    sun = solar_geometry(index, station)
    clear = pvlib.clearsky.simplified_solis(
        90 - sun["apparent_zenith"], aod700=0.2, precipitable_water=3.0
    )
    mu = np.cos(np.radians(sun["zenith"])).clip(lower=0)
    daily = np.random.default_rng(seed).uniform(0.7, 1.0, days).repeat(1440) * cloud
    data = pd.DataFrame(0.0, index=index, columns=MEASUREMENTS)
    data["DNI"] = (clear["dni"].fillna(0) * daily).where(sun["zenith"] < 89.5, 0.0)
    data["DHI"] = (clear["dhi"].fillna(0)).where(sun["zenith"] < 89.5, 0.0)
    data["GHI"] = data["DNI"] * mu + data["DHI"]
    data.loc[sun["zenith"] > 95, "GHI"] = -2.0
    data["ModA"] = data["ModB"] = data["GHI"].clip(lower=0)
    data["Tamb"], data["RH"], data["WS"], data["BP"] = 28.0, 50.0, 2.0, 990.0
    return data


@pytest.fixture(scope="session")
def clear_week(station: Station) -> pd.DataFrame:
    return make_station_data(station, "2022-03-01", 7)
