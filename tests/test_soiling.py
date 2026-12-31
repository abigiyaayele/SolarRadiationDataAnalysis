import numpy as np
import pandas as pd
import pytest

from solar_potential.quality import solar_geometry
from solar_potential.soiling import (
    daily_soiling_ratio,
    energy_lost_to_soiling,
    monthly_soiling_rate,
)


def test_loss_is_measured_despite_a_module_mismatch(clear_week, station, config):
    data = clear_week.copy()
    day = (data.index - pd.Timedelta(minutes=1)).normalize()
    dirt = 1 - 0.02 * (day - day[0]).days
    data["ModB"] = data["ModA"] * 0.97 * dirt  # B reads 3 % low even when clean
    ratio = daily_soiling_ratio(data, solar_geometry(data.index, station), config.soiling)
    # The clean level is the 95th percentile, slightly below the best day.
    assert ratio.iloc[-1] == pytest.approx(0.88, abs=0.01)


def test_known_rate_is_recovered_and_washing_is_ignored(config):
    index = pd.date_range("2022-01-01", periods=365)
    noise = np.random.default_rng(0).normal(0, 0.0005, 365)
    ratio = pd.Series(1 - 0.003 * (index.day.to_numpy() - 1) + noise, index=index)
    rate = monthly_soiling_rate(ratio, config.soiling)
    assert rate.to_numpy() == pytest.approx(np.full(12, 0.003), abs=0.0002)


def test_cleaning_loss_matches_a_day_by_day_sum(config):
    months = range(1, 13)
    loss = energy_lost_to_soiling(
        pd.Series(140.0, index=months), pd.Series(0.004, index=months), config.soiling
    )
    by_hand = 140 * np.mean([0.004 * days_since for days_since in range(30)])
    assert loss.loc[1, 30] == pytest.approx(by_hand)
