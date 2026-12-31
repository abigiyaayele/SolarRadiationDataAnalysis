import dataclasses

import numpy as np
import pandas as pd
import pytest

from solar_potential.quality import (
    bridge_short_gaps,
    clean_irradiance,
    clock_error_minutes,
    flag_irradiance,
    solar_geometry,
)

NOON = "2022-03-03 12:30"


@pytest.fixture(scope="module")
def sun(clear_week, station):
    return solar_geometry(clear_week.index, station)


def test_consistent_clear_sky_passes_every_test(clear_week, sun):
    assert not flag_irradiance(clear_week, sun).to_numpy().any()


@pytest.mark.parametrize(
    ("column", "value", "test"),
    [
        ("GHI", 2500, "ghi_limit"),
        ("DNI", 1500, "dni_limit"),
        ("DHI", 1500, "dhi_limit"),
        ("GHI", 300, "closure"),
        ("GHI", -50, "ghi_limit"),
    ],
)
def test_impossible_reading_is_flagged(clear_week, sun, column, value, test):
    data = clear_week.copy()
    data.loc[NOON, column] = value
    flags = flag_irradiance(data, sun)
    assert flags.loc[NOON, test]
    assert flags[test].sum() == 1


def test_strong_noon_sun_is_not_an_outlier(clear_week, sun, config):
    """Regression: the original z-score filter removed the best solar hours."""
    data = clear_week.copy()
    data.loc[NOON, "GHI"] = 1300  # cloud-edge brightening, seen in the real files
    cleaned = clean_irradiance(data, sun, flag_irradiance(data, sun), config.quality)
    assert cleaned.loc[NOON, "GHI"] == 1300


def test_night_offset_becomes_zero_not_missing(clear_week, sun, config):
    cleaned = clean_irradiance(clear_week, sun, flag_irradiance(clear_week, sun), config.quality)
    night = cleaned.loc[sun["zenith"] >= 90, "GHI"]
    assert (night == 0).all()
    assert (clear_week["GHI"] < 0).any()


def test_sensor_offset_at_sunrise_is_not_a_gap(clear_week, sun, config):
    data = clear_week.copy()
    sunrise = sun.index[(sun["zenith"] > 85) & (sun["zenith"] < 90)]
    data.loc[sunrise, "GHI"] = -9.0  # thermopile offset lingering after a cold night
    data.loc[NOON, "GHI"] = -9.0  # impossible at noon
    cleaned = clean_irradiance(data, sun, flag_irradiance(data, sun), config.quality)
    assert (cleaned.loc[sunrise, "GHI"] == 0).all()
    assert cleaned.loc[NOON, "GHI"] > 500  # replaced from its neighbours


def test_only_short_gaps_are_bridged():
    series = pd.Series([0.0, np.nan, np.nan, 3.0, *[np.nan] * 5, 9.0])
    filled = bridge_short_gaps(series, longest=2)
    assert filled.iloc[1:3].tolist() == [1.0, 2.0]
    assert filled.iloc[4:9].isna().all()


@pytest.mark.parametrize(("wrong_by_hours", "expected"), [(0, 0), (1, 60)])
def test_wrong_time_zone_is_detected(clear_week, station, wrong_by_hours, expected):
    shifted = dataclasses.replace(station, utc_offset=station.utc_offset + wrong_by_hours)
    assert abs(clock_error_minutes(clear_week["GHI"], shifted) - expected) <= 5
