"""Statistical comparison of sites from daily totals.

Minute readings are far from independent, so an ANOVA on 525,600 rows per site reports a tiny
p-value for any difference at all. Here sites are compared on the same calendar days, months
weigh equally, and blocks of days are resampled so that spells of similar weather stay together.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from solar_potential.config import StatisticsSettings


def by_calendar_day(series: pd.Series) -> pd.Series:
    """Index by month and day (written in leap year 2000), averaging if a day occurs twice."""
    index = pd.DatetimeIndex(series.index)
    day = pd.to_datetime({"year": 2000, "month": index.month, "day": index.day})
    return series.groupby(day.to_numpy()).mean()


def paired_difference(
    first: pd.Series, second: pd.Series, settings: StatisticsSettings
) -> dict[str, float]:
    """Season-balanced mean of ``first - second`` with a moving-block bootstrap interval.

    Days are matched by month and day, not by year: the campaigns started up to twelve weeks
    apart, and matching full dates would leave no August to October days for Benin.
    """
    difference = (by_calendar_day(first) - by_calendar_day(second)).dropna()
    month = pd.Series(pd.DatetimeIndex(difference.index).month, index=difference.index)
    if month.nunique() < 12:
        raise ValueError("The sites need common valid days in all twelve calendar months")
    estimate = float(difference.groupby(month).mean().mean())
    weights = (1 / (12 * month.map(month.value_counts()))).to_numpy()
    # The yearly cycle of the difference is a property of the sites, not sampling noise. One
    # smooth cycle is removed; removing month means instead also removes real weather noise.
    angle = 2 * np.pi * pd.DatetimeIndex(difference.index).day_of_year.to_numpy() / 365.25
    cycle = np.column_stack([np.ones(len(angle)), np.sin(angle), np.cos(angle)])
    fit = cycle @ np.linalg.lstsq(cycle, difference.to_numpy(), rcond=None)[0]
    noise = (difference.to_numpy() - fit) * weights

    days, block = len(noise), settings.block_days
    if days < 6 * block:
        raise ValueError("Too few common days for the chosen block length")
    generator = np.random.default_rng(settings.seed)
    blocks = int(np.ceil(days / block))
    # Circular blocks give every day the same chance of being drawn.
    starts = generator.integers(0, days, size=(settings.bootstrap_samples, blocks))
    offsets = np.arange(block)
    draws = np.array(
        [noise[((row[:, None] + offsets) % days).ravel()[:days]].sum() for row in starts]
    )
    tail = (1 - settings.confidence) / 2
    # A block bootstrap is too narrow with few blocks. This is the usual correction for the
    # fitted terms and for estimating the spread; the tests check the resulting error rate.
    freedom = blocks - cycle.shape[1]
    draws *= np.sqrt(blocks / freedom) * stats.t.ppf(1 - tail, freedom) / stats.norm.ppf(1 - tail)
    low, high = np.quantile(draws, [tail, 1 - tail])
    extreme = np.count_nonzero(np.abs(draws) >= abs(estimate))
    return {
        "days": days,
        "difference": estimate,
        "low": estimate - float(high),
        "high": estimate - float(low),
        "p_value": (extreme + 1) / (settings.bootstrap_samples + 1),
    }


def holm(p_values: pd.Series) -> pd.Series:
    """Holm step-down adjustment for testing several pairs at once."""
    ordered = p_values.sort_values()
    factors = np.arange(len(ordered), 0, -1)
    adjusted = np.minimum(np.maximum.accumulate(ordered.to_numpy() * factors), 1.0)
    return pd.Series(adjusted, index=ordered.index).reindex(p_values.index)


def compare_all(
    daily: dict[str, pd.DataFrame], column: str, settings: StatisticsSettings
) -> pd.DataFrame:
    rows = [
        {"first": a, "second": b, **paired_difference(daily[a][column], daily[b][column], settings)}
        for a, b in combinations(daily, 2)
    ]
    table = pd.DataFrame(rows)
    table["p_adjusted"] = holm(table["p_value"])
    return table
