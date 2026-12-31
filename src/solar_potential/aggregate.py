"""Turn minute data into daily, monthly and typical-year totals without hiding gaps."""

from __future__ import annotations

import numpy as np
import pandas as pd

from solar_potential.config import QualitySettings

MINUTES_TO_KWH = 1 / 60 / 1000
# Average month lengths, so that a typical year has 365.25 days.
MONTH_DAYS = pd.Series([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], index=range(1, 13))


def daily_table(
    data: pd.DataFrame, sun: pd.DataFrame, output: pd.DataFrame, settings: QualitySettings
) -> pd.DataFrame:
    """One row per day. Energy columns are NaN on days with too little usable daylight data.

    On accepted days the few missing daylight minutes are filled by scaling with the share of
    extraterrestrial radiation that was observed, so a gap at noon counts for more than at dawn.
    """
    # 00:00 ends the previous day.
    minutes = pd.DatetimeIndex(data.index)
    day = pd.DatetimeIndex((minutes - pd.Timedelta(minutes=1)).normalize(), name="date")
    horizon = (sun["extra"] * sun_height_factor(sun["zenith"])).rename("extraterrestrial")
    daylight = sun["zenith"] < 90
    inputs = data[["GHI", "DNI", "DHI"]].notna().all(axis=1) & output["ac"].notna()

    possible = horizon.groupby(day).sum()
    observed = horizon.where(inputs, 0.0).groupby(day).sum()
    coverage = (inputs & daylight).groupby(day).sum().astype(float) / daylight.groupby(day).sum()
    complete_day = data.groupby(day).size() == 24 * 60
    accepted = complete_day & (coverage >= settings.min_daytime_coverage)

    series = {
        "ghi": data["GHI"], "dni": data["DNI"], "dhi": data["DHI"],
        "plane": output["plane"], "yield": output["ac"],
    }  # fmt: skip
    table = pd.DataFrame(
        {
            name: (values.where(inputs).groupby(day).sum() * possible / observed) * MINUTES_TO_KWH
            for name, values in series.items()
        }
    ).where(accepted)
    table["clearness"] = table["ghi"] / (possible * MINUTES_TO_KWH)
    table["coverage"] = coverage
    table["air_temperature"] = data["Tamb"].where(daylight).groupby(day).mean()
    table["wind_speed"] = data["WS"].groupby(day).mean()
    table["humidity"] = data["RH"].groupby(day).mean()
    table["rain"] = data["Precipitation"].groupby(day).sum()
    return table[complete_day]


def sun_height_factor(zenith: pd.Series) -> pd.Series:
    return pd.Series(np.cos(np.radians(zenith)), index=zenith.index).clip(lower=0)


def monthly_means(daily: pd.DataFrame, column: str, settings: QualitySettings) -> pd.Series:
    """Average daily total for each calendar month (1 to 12), pooled over years.

    Each year-month is averaged first so that a year with more valid days does not dominate.
    """
    values = daily[column].dropna()
    index = pd.DatetimeIndex(values.index)
    groups = values.groupby([index.year, index.month])
    per_month = groups.mean()[groups.count() >= settings.min_valid_days_per_month]
    return per_month.groupby(level=1).mean().reindex(range(1, 13))


def typical_annual_total(daily: pd.DataFrame, column: str, settings: QualitySettings) -> float:
    """Annual total from monthly means. NaN if any calendar month has no usable data."""
    means = monthly_means(daily, column, settings)
    return float((means * MONTH_DAYS).sum(skipna=False))


def campaign_year_totals(daily: pd.DataFrame, column: str) -> list[float]:
    """Total for each complete 365-day campaign year, scaled for the days left out."""
    start = daily.index.min()
    totals = []
    while start + pd.Timedelta(days=364) <= daily.index.max():
        year = daily.loc[start : start + pd.Timedelta(days=364), column]
        by_month = year.groupby(pd.DatetimeIndex(year.index).month)
        totals.append(float((by_month.mean() * by_month.size()).sum()))
        start += pd.Timedelta(days=365)
    return totals
