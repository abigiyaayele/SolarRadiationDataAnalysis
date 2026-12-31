"""Estimate what a standard photovoltaic system would have produced from the measured weather."""

from __future__ import annotations

import pandas as pd
import pvlib

from solar_potential.config import PVSystem


def simulate(data: pd.DataFrame, sun: pd.DataFrame, system: PVSystem) -> pd.DataFrame:
    """Return plane-of-array irradiance (W/m²), cell temperature (°C) and AC output (W per kWp).

    Hay-Davies transposition, Faiman cell temperature (measured air temperature and wind) and the
    PVWatts DC model. Missing weather gives missing output, never zero output.
    """
    plane = pvlib.irradiance.get_total_irradiance(
        surface_tilt=system.tilt_degrees,
        surface_azimuth=system.azimuth_degrees,
        solar_zenith=sun["apparent_zenith"],
        solar_azimuth=sun["azimuth"],
        dni=data["DNI"],
        ghi=data["GHI"],
        dhi=data["DHI"],
        dni_extra=sun["extra"],
        albedo=system.albedo,
        model="haydavies",
    )["poa_global"]
    # Below the horizon the model divides by almost nothing; there is no energy there anyway.
    plane = plane.where(sun["zenith"] < 90, 0.0).clip(lower=0)
    cell = pvlib.temperature.faiman(plane, data["Tamb"], data["WS"].clip(lower=0))
    dc = pvlib.pvsystem.pvwatts_dc(
        plane, cell, pdc0=1000.0, gamma_pdc=system.temperature_coefficient
    )
    ac = dc * (1 - system.system_losses) * system.inverter_efficiency
    return pd.DataFrame({"plane": plane, "cell_temperature": cell, "ac": ac}, index=data.index)
