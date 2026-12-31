"""Run the assessment: measurements in; daily tables, results and figures out."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pandas as pd

from solar_potential.aggregate import MONTH_DAYS, annual_total, daily_table, monthly_means
from solar_potential.compare import compare_all
from solar_potential.config import Config, PVSystem, Station
from solar_potential.download import load_checksums, verify
from solar_potential.energy import simulate
from solar_potential.load import load_station
from solar_potential.quality import (
    clean_irradiance,
    clock_error_minutes,
    flag_irradiance,
    solar_geometry,
)
from solar_potential.soiling import (
    daily_soiling_ratio,
    energy_lost_to_soiling,
    monthly_soiling_rate,
)

logger = logging.getLogger(__name__)

# Beyond this the time stamps are in the wrong zone and every sun-based check is meaningless.
MAX_CLOCK_ERROR = 20


def scenarios(base: PVSystem) -> dict[str, PVSystem]:
    """Plausible alternative designs, to see whether the site ranking depends on our choices."""
    return {
        "base": base,
        "kept_clean": base,
        "flat": dataclasses.replace(base, tilt_degrees=0),
        "tilt_20": dataclasses.replace(base, tilt_degrees=20),
        "low_heat_loss_module": dataclasses.replace(base, temperature_coefficient=-0.0026),
        "high_heat_loss_module": dataclasses.replace(base, temperature_coefficient=-0.0045),
    }


def validate_plane(module: pd.Series, simulated: pd.Series) -> dict[str, float]:
    """Compare simulated in-plane irradiation with the cleaned module that measured it.

    The module's exact tilt is not published, so agreement in day-to-day pattern matters more
    than the average offset.
    """
    day = (pd.DatetimeIndex(module.index) - pd.Timedelta(minutes=1)).normalize()
    measured = module.groupby(day).sum() / 60000
    both = pd.DataFrame({"measured": measured, "simulated": simulated}).dropna()
    error = both["simulated"] - both["measured"]
    return {
        "bias": float(error.mean() / both["measured"].mean()),
        "rmse": float((error**2).mean() ** 0.5 / both["measured"].mean()),
        "correlation": float(both["simulated"].corr(both["measured"])),
    }


def process_station(station: Station, config: Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, clean, simulate and aggregate one station."""
    path = config.paths.raw / station.file
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run 'solar-potential download' first.")
    verify(path, load_checksums())

    data = load_station(path)
    clock = clock_error_minutes(data["GHI"], station)
    if abs(clock) > MAX_CLOCK_ERROR:
        raise ValueError(f"{station.name}: clock is {clock:.0f} min from solar geometry")
    sun = solar_geometry(pd.DatetimeIndex(data.index), station)
    flags = flag_irradiance(data, sun)
    daylight = sun["zenith"] < 90
    cleaned = clean_irradiance(data, sun, flags, config.quality)

    soiling = daily_soiling_ratio(data, sun, config.soiling)
    # Days too dull to compare the modules take the level of the days around them.
    dust = soiling.interpolate(limit_direction="both")
    annual_yield, daily = {}, pd.DataFrame()
    for name, system in scenarios(config.pv_system).items():
        table = daily_table(cleaned, sun, simulate(cleaned, sun, system), config.quality)
        if name == "base":
            clean_yield = table["yield"].copy()
            validation = validate_plane(data["ModA"], table["plane"])
        if name != "kept_clean":
            table["yield"] *= dust.reindex(table.index)
        annual_yield[name] = annual_total(table, "yield", config.quality)
        if name == "base":
            daily = table.assign(yield_clean=clean_yield, soiling_ratio=soiling)
    rate = monthly_soiling_rate(soiling, config.soiling)
    clean_months = monthly_means(daily, "yield_clean", config.quality) * MONTH_DAYS
    cleaning = energy_lost_to_soiling(clean_months, rate, config.soiling)

    ghi = annual_total(daily, "ghi", config.quality)
    dhi = annual_total(daily, "dhi", config.quality)
    plane = annual_total(daily, "plane", config.quality)
    summary = {
        "name": station.name,
        "country": station.country,
        "start": str(daily.index.min().date()),
        "end": str(daily.index.max().date()),
        "minutes": len(data),
        "clock_error_minutes": clock,
        "days": len(daily),
        "valid_days": int(daily["ghi"].notna().sum()),
        "failed_daylight_share": {
            test: float(failed[daylight].mean()) for test, failed in flags.items()
        },
        "negative_night_share": float((data["GHI"][~daylight] < 0).mean()),
        "annual_ghi": ghi,
        "annual_dni": annual_total(daily, "dni", config.quality),
        "annual_dhi": dhi,
        "diffuse_share": dhi / ghi,
        "annual_yield": annual_yield,
        "model_check": validation,
        "soiling": {
            "annual_loss": 1 - annual_yield["base"] / annual_yield["kept_clean"],
            "worst_day_loss": float(1 - soiling.min()),
            "worst_day": f"{pd.Timestamp(str(soiling.idxmin())):%Y-%m-%d}",
            "daily_rate_by_month": rate.to_dict(),
            "loss_by_cleaning_interval": {
                str(days): column.to_dict() for days, column in cleaning.items()
            },
        },
        "plane": plane,
        "performance_ratio": annual_yield["base"] / plane,
        "daytime_temperature": float(daily["air_temperature"].mean()),
    }
    logger.info("%s: %.0f kWh/m² a year", station.name, ghi)
    return daily, summary


def run(config: Config, workers: int | None = None) -> dict[str, Any]:
    workers = workers or min(3, os.cpu_count() or 1)
    keys = list(config.stations)
    if workers == 1:
        outcome = [process_station(config.stations[key], config) for key in keys]
    else:
        with ProcessPoolExecutor(workers) as pool:
            outcome = list(
                pool.map(process_station, config.stations.values(), [config] * len(keys))
            )
    daily = {key: table for key, (table, _) in zip(keys, outcome, strict=True)}
    summaries = {key: summary for key, (_, summary) in zip(keys, outcome, strict=True)}

    results: dict[str, Any] = {
        "stations": summaries,
        "ranking": {
            name: sorted(keys, key=lambda key: -summaries[key]["annual_yield"][name])
            for name in scenarios(config.pv_system)
        },
        "comparison": {
            column: compare_all(daily, column, config.statistics).to_dict(orient="records")
            for column in ("ghi", "dni", "yield")
        },
    }
    out = config.paths.results
    (out / "daily").mkdir(parents=True, exist_ok=True)
    for key, table in daily.items():
        table.to_csv(out / "daily" / f"{key}.csv", float_format="%.4f")
    (out / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    from solar_potential.figures import draw_all

    draw_all(results, daily, config)
    return results
