"""Run the assessment: measurements in; daily tables, results and figures out."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pandas as pd

from solar_potential.aggregate import campaign_year_totals, daily_table, typical_annual_total
from solar_potential.compare import compare_all
from solar_potential.config import Config, PVSystem, Station
from solar_potential.download import load_checksums, raw_path, verify
from solar_potential.energy import simulate
from solar_potential.load import load_station
from solar_potential.quality import (
    clean_irradiance,
    clock_error_minutes,
    flag_irradiance,
    solar_geometry,
)

logger = logging.getLogger(__name__)

# Beyond this the time stamps are in the wrong zone and every sun-based check is meaningless.
MAX_CLOCK_ERROR = 20


def scenarios(base: PVSystem) -> dict[str, PVSystem]:
    """Plausible alternative designs, to see whether the site ranking depends on our choices."""
    return {
        "base": base,
        "flat": dataclasses.replace(base, tilt_degrees=0),
        "tilt_20": dataclasses.replace(base, tilt_degrees=20),
        "low_heat_loss_module": dataclasses.replace(base, temperature_coefficient=-0.0026),
        "high_heat_loss_module": dataclasses.replace(base, temperature_coefficient=-0.0045),
    }


def process_station(station: Station, config: Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, clean, simulate and aggregate one station."""
    paths = [raw_path(url, config.paths.raw) for url in station.files]
    absent = [path.name for path in paths if not path.exists()]
    if absent:
        raise FileNotFoundError(f"Missing {absent}. Run 'solar-potential download' first.")
    checksums = load_checksums()
    for path in paths:
        verify(path, checksums)

    data = load_station(paths)
    clock = clock_error_minutes(data["GHI"], station)
    if abs(clock) > MAX_CLOCK_ERROR:
        raise ValueError(f"{station.name}: clock is {clock:.0f} min from solar geometry")
    sun = solar_geometry(pd.DatetimeIndex(data.index), station)
    flags = flag_irradiance(data, sun)
    daylight = sun["zenith"] < 90
    cleaned = clean_irradiance(data, sun, flags, config.quality)

    annual_yield, daily = {}, pd.DataFrame()
    for name, system in scenarios(config.pv_system).items():
        table = daily_table(cleaned, sun, simulate(cleaned, sun, system), config.quality)
        annual_yield[name] = typical_annual_total(table, "yield", config.quality)
        if name == "base":
            daily = table

    ghi = typical_annual_total(daily, "ghi", config.quality)
    dhi = typical_annual_total(daily, "dhi", config.quality)
    plane = typical_annual_total(daily, "plane", config.quality)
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
        "annual_dni": typical_annual_total(daily, "dni", config.quality),
        "annual_dhi": dhi,
        "diffuse_share": dhi / ghi,
        "annual_ghi_by_year": campaign_year_totals(daily, "ghi"),
        "annual_yield": annual_yield,
        "annual_yield_by_year": campaign_year_totals(daily, "yield"),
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
            for column in ("ghi", "yield")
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
