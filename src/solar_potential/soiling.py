"""Measure how much output dust costs, from the stations' pair of reference modules.

Both modules see the same sun. The files do not document their cleaning, but the data show it:
at Malanville and Dapaong module B falls behind module A through the dry season and jumps back
to the same level on or near the first of each month. So A is read as the regularly cleaned
module and B as one cleaned about monthly.
"""

from __future__ import annotations

import pandas as pd

from solar_potential.config import SoilingSettings


def daily_soiling_ratio(
    data: pd.DataFrame, sun: pd.DataFrame, settings: SoilingSettings
) -> pd.Series:
    """Output of module B relative to A around midday, where 1 means equally clean.

    The ratio is divided by its upper level because the two modules are not perfectly matched
    (at Bumbuna, B stays about 2 % lower even when freshly washed).
    """
    day = pd.DatetimeIndex(
        (pd.DatetimeIndex(data.index) - pd.Timedelta(minutes=1)).normalize(), name="date"
    )
    usable = (sun["zenith"] < 60) & (data["ModA"] > 200)
    totals = data[["ModA", "ModB"]].where(usable).groupby(day).sum(min_count=30)
    ratio = totals["ModB"] / totals["ModA"]
    return (ratio / ratio.quantile(settings.clean_quantile)).clip(upper=1).rename("soiling_ratio")


def monthly_soiling_rate(ratio: pd.Series, settings: SoilingSettings) -> pd.Series:
    """Average loss added per day without washing, by calendar month (0.001 is 0.1 % a day)."""
    steps = ratio.diff()
    building_up = steps[steps < settings.recovery_step]
    month = pd.DatetimeIndex(building_up.index).month
    return -building_up.groupby(month).mean().clip(upper=0).reindex(range(1, 13))


def energy_lost_to_soiling(
    monthly_yield: pd.Series, rate: pd.Series, settings: SoilingSettings
) -> pd.DataFrame:
    """Energy lost per month (kWh/kWp) for each cleaning interval.

    Loss grows from zero after a wash, so its average over an interval of n days is
    rate x (n - 1) / 2. Free washing by rain is already part of the measured rate.
    """
    return pd.DataFrame(
        {
            days: monthly_yield * (rate * (days - 1) / 2).clip(upper=1)
            for days in settings.cleaning_intervals
        }
    )
