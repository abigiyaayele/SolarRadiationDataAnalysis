import dataclasses

import numpy as np
import pandas as pd
import pytest

from solar_potential.aggregate import (
    campaign_year_totals,
    daily_table,
    monthly_means,
    typical_annual_total,
)
from solar_potential.energy import simulate
from solar_potential.quality import clean_irradiance, flag_irradiance, solar_geometry


@pytest.fixture(scope="module")
def prepared(clear_week, station, config):
    sun = solar_geometry(clear_week.index, station)
    data = clean_irradiance(clear_week, sun, flag_irradiance(clear_week, sun), config.quality)
    return data, sun


def test_flat_panel_receives_global_horizontal(prepared, config):
    data, sun = prepared
    flat = dataclasses.replace(config.pv_system, tilt_degrees=0)
    plane = simulate(data, sun, flat)["plane"]
    assert plane.sum() == pytest.approx(data["GHI"].sum(), rel=0.01)


def test_heat_lowers_output_by_the_temperature_coefficient(prepared, config):
    data, sun = prepared
    cool = simulate(data, sun, config.pv_system)["ac"].max()
    hot = simulate(data.assign(Tamb=data["Tamb"] + 10), sun, config.pv_system)["ac"].max()
    assert 1 - hot / cool == pytest.approx(0.035, abs=0.01)


def test_missing_weather_is_not_reported_as_zero_output(prepared, config):
    data, sun = prepared
    data = data.copy()
    data.loc["2022-03-03 12:00":"2022-03-03 13:00", "GHI"] = np.nan
    assert simulate(data, sun, config.pv_system)["ac"].loc["2022-03-03 12:30"] != 0


def test_daily_energy_is_the_integral_of_power(prepared, config):
    data, sun = prepared
    daily = daily_table(data, sun, simulate(data, sun, config.pv_system), config.quality)
    assert len(daily) == 7
    # 24:00 belongs to the day it ends.
    expected = data["GHI"].iloc[:1440].sum() / 60000
    assert daily["ghi"].iloc[0] == pytest.approx(expected)
    assert daily["clearness"].between(0.3, 0.85).all()


def test_small_gap_is_scaled_and_large_gap_drops_the_day(prepared, config):
    data, sun = prepared
    whole = daily_table(data, sun, simulate(data, sun, config.pv_system), config.quality)
    damaged = data.copy()
    damaged.loc["2022-03-02 12:00":"2022-03-02 12:20", "GHI"] = np.nan
    damaged.loc["2022-03-04 09:00":"2022-03-04 15:00", "GHI"] = np.nan
    table = daily_table(damaged, sun, simulate(damaged, sun, config.pv_system), config.quality)
    assert table["ghi"].loc["2022-03-02"] == pytest.approx(whole["ghi"].loc["2022-03-02"], rel=0.02)
    assert np.isnan(table["ghi"].loc["2022-03-04"])
    assert np.isnan(table["yield"].loc["2022-03-04"])


def constant_days(start="2021-08-09", periods=730, value=5.0) -> pd.DataFrame:
    return pd.DataFrame({"ghi": value}, index=pd.date_range(start, periods=periods, name="date"))


def test_annual_total_of_constant_days(config):
    daily = constant_days()
    assert typical_annual_total(daily, "ghi", config.quality) == pytest.approx(5 * 365.25)
    assert campaign_year_totals(daily, "ghi") == pytest.approx([1825, 1825])


def test_missing_season_gives_no_annual_total(config):
    daily = constant_days(periods=300)
    assert np.isnan(typical_annual_total(daily, "ghi", config.quality))


def test_uneven_gaps_do_not_bias_the_annual_total(config):
    """Dropping cloudy-season days must not raise the annual figure."""
    daily = constant_days()
    wet = daily.index.month == 8
    daily.loc[wet, "ghi"] = 3.0
    full = typical_annual_total(daily, "ghi", config.quality)
    daily.loc[daily.index[wet][:8], "ghi"] = np.nan
    assert typical_annual_total(daily, "ghi", config.quality) == pytest.approx(full)
    assert monthly_means(daily, "ghi", config.quality)[8] == pytest.approx(3.0)
