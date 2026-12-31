"""Physical quality control for irradiance measurements.

The limits are the BSRN recommended tests (Long and Dutton, 2002). They depend on the height of
the sun. A z-score cut-off does not: it treats every bright hour in a cloudy climate as an
outlier and accepts impossible readings at dawn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib

from solar_potential.config import QualitySettings, Station

IRRADIANCE = ["GHI", "DNI", "DHI"]
SOLAR_CONSTANT_METHOD = "spencer"
LOW_SUN = 80  # degrees from overhead


def solar_geometry(index: pd.DatetimeIndex, station: Station) -> pd.DataFrame:
    """Sun position for each averaging interval.

    A stamp marks the end of its minute (files start at 00:01 and end at 00:00), so the
    position is taken 30 seconds earlier.
    """
    utc = (index - pd.Timedelta(hours=station.utc_offset, seconds=30)).tz_localize("UTC")
    position = pvlib.solarposition.get_solarposition(
        utc, station.latitude, station.longitude, altitude=station.elevation
    )
    extra = pvlib.irradiance.get_extra_radiation(utc, method=SOLAR_CONSTANT_METHOD)
    return pd.DataFrame(
        {
            "zenith": position["zenith"].to_numpy(),
            "apparent_zenith": position["apparent_zenith"].to_numpy(),
            "azimuth": position["azimuth"].to_numpy(),
            "extra": np.asarray(extra),
        },
        index=index,
    )


def clock_error_minutes(ghi: pd.Series, station: Station) -> float:
    """Estimate how far the station clock is from solar geometry, in minutes.

    Mornings and afternoons are not equally cloudy, so a few minutes are expected. A wrong time
    zone shows up as about 60.
    """
    sample = ghi.dropna().iloc[::5]
    correlations = {}
    for shift in range(-120, 121, 5):
        shifted = pd.DatetimeIndex(sample.index + pd.Timedelta(minutes=shift))
        utc = (shifted - pd.Timedelta(hours=station.utc_offset)).tz_localize("UTC")
        hour = (utc.hour + utc.minute / 60) * 15 + station.longitude - 180
        equation = pvlib.solarposition.equation_of_time_spencer71(utc.day_of_year) / 4
        declination = np.asarray(pvlib.solarposition.declination_spencer71(utc.day_of_year))
        latitude = np.radians(station.latitude)
        cosine = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(
            declination
        ) * np.cos(np.radians(np.asarray(hour + equation)))
        correlations[shift] = np.corrcoef(np.clip(cosine, 0, None), sample)[0, 1]
    return float(max(correlations, key=lambda shift: correlations[shift]))


def flag_irradiance(data: pd.DataFrame, sun: pd.DataFrame) -> pd.DataFrame:
    """Return one boolean column per test; True means the reading failed."""
    mu = np.cos(np.radians(sun["zenith"])).clip(lower=0)
    zenith, extra = sun["zenith"], sun["extra"]
    day = zenith < 90
    expected = data["DNI"] * mu + data["DHI"]
    ratio = data["GHI"] / expected.where(expected > 50)
    closure_limit = np.where(zenith < 75, 0.08, 0.15)
    diffuse_fraction = data["DHI"] / data["GHI"].where(data["GHI"] > 50)
    diffuse_limit = np.where(zenith < 75, 1.05, 1.10)
    return pd.DataFrame(
        {
            "missing": data[IRRADIANCE].isna().any(axis=1),
            "ghi_limit": day & ((data["GHI"] < -4) | (data["GHI"] > 1.5 * extra * mu**1.2 + 100)),
            "dni_limit": day & ((data["DNI"] < -4) | (data["DNI"] > extra)),
            "dhi_limit": day & ((data["DHI"] < -4) | (data["DHI"] > 0.95 * extra * mu**1.2 + 50)),
            "closure": day & ((ratio - 1).abs() > closure_limit),
            "diffuse_fraction": day & (diffuse_fraction > diffuse_limit),
        },
        index=data.index,
    )


def clean_irradiance(
    data: pd.DataFrame, sun: pd.DataFrame, flags: pd.DataFrame, settings: QualitySettings
) -> pd.DataFrame:
    """Blank impossible readings, bridge short gaps, and set night and sensor offsets to zero.

    Thermopile sensors read a few W/m² below zero at night because they lose heat to the sky.
    That is expected behaviour, not a bad measurement, so it becomes zero, not missing. The
    offset lingers around sunrise and sunset, so negatives there are treated the same way.
    Failed closure is reported but does not remove data, because it does not say which of the
    three sensors is wrong.
    """
    cleaned = data.copy()
    low_sun_offset = cleaned[IRRADIANCE].lt(0).mul(sun["zenith"] > LOW_SUN, axis=0)
    cleaned[IRRADIANCE] = cleaned[IRRADIANCE].mask(low_sun_offset, 0.0)
    limits = {"GHI": "ghi_limit", "DNI": "dni_limit", "DHI": "dhi_limit"}
    for column, test in limits.items():
        series = cleaned[column].mask(flags[test] & ~low_sun_offset[column])
        cleaned[column] = bridge_short_gaps(series, settings.max_interpolated_gap_minutes).clip(
            lower=0
        )
    cleaned.loc[sun["zenith"] >= 90, IRRADIANCE] = 0.0
    return cleaned


def bridge_short_gaps(series: pd.Series, longest: int) -> pd.Series:
    """Interpolate only gaps no longer than ``longest``; longer gaps stay fully missing."""
    absent = series.isna()
    run = absent.ne(absent.shift()).cumsum()
    length = absent.groupby(run).transform("sum")
    filled = series.interpolate(limit_area="inside")
    return filled.where(~absent | (length <= longest))
