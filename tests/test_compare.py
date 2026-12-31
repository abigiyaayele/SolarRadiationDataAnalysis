import dataclasses

import numpy as np
import pandas as pd
import pytest

from solar_potential.compare import holm, paired_difference


def weather(seed: int, days: int = 365, memory: float = 0.7) -> pd.Series:
    """Daily values with spells of similar weather, as real days have."""
    generator = np.random.default_rng(seed)
    values = np.zeros(days)
    for day in range(1, days):
        values[day] = memory * values[day - 1] + generator.normal(0, 0.6)
    return pd.Series(values + 5, index=pd.date_range("2021-08-09", periods=days))


def test_known_difference_is_recovered(config):
    result = paired_difference(weather(1) + 0.5, weather(2), config.statistics)
    assert result["low"] < 0.5 < result["high"]
    assert result["p_value"] < 0.01


def test_false_alarm_rate_is_near_five_percent(config):
    """Sites with identical climates should rarely look different, despite correlated days."""
    settings = dataclasses.replace(config.statistics, bootstrap_samples=400)
    alarms = sum(
        paired_difference(weather(2 * i), weather(2 * i + 1), settings)["p_value"] < 0.05
        for i in range(400)
    )
    assert alarms <= 32  # 8 %; resampling single days instead of blocks gives about 40 %


def test_common_days_only_and_all_seasons_required(config):
    first, second = weather(1), weather(2)
    assert paired_difference(first, second.iloc[10:], config.statistics)["days"] == 355
    with pytest.raises(ValueError, match="twelve"):
        paired_difference(first, second.iloc[:200], config.statistics)


def test_days_are_matched_across_campaigns_that_started_apart(config):
    """The stations' years overlap by only ten months, but every calendar day has a partner."""
    season = pd.Series(range(365), index=pd.date_range("2021-01-01", periods=365), dtype=float)
    first = pd.Series(season.to_numpy(), index=pd.date_range("2022-01-01", periods=365))
    result = paired_difference(first, season, config.statistics)
    assert result["days"] == 365
    assert result["difference"] == 0


def test_holm_matches_a_worked_example():
    adjusted = holm(pd.Series([0.01, 0.04, 0.03], index=list("abc")))
    assert adjusted.round(4).tolist() == [0.03, 0.06, 0.06]
