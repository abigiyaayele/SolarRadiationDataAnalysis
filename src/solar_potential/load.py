"""Read station files and enforce the schema the rest of the pipeline relies on."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

MEASUREMENTS = [
    "GHI", "DNI", "DHI", "ModA", "ModB", "Tamb", "RH", "WS", "WSgust", "WSstdev",
    "WD", "WDstdev", "BP", "Cleaning", "Precipitation", "TModA", "TModB",
]  # fmt: skip


class SchemaError(ValueError):
    """The file is not a station file in the published format."""


def read_station_file(path: Path) -> pd.DataFrame:
    """Return one-minute measurements indexed by the file's own local-time stamp.

    ``Comments`` is dropped as a column. It is empty in most files, so dropping *rows* with a
    missing value, as the original notebook did, deletes the entire data set.
    """
    # The first line is the header; some files carry a units line below it.
    frame = pd.read_csv(path, low_memory=False)
    missing = {"Timestamp", *MEASUREMENTS} - set(frame.columns)
    if missing:
        raise SchemaError(f"{path.name}: missing columns {sorted(missing)}")
    timestamps = pd.to_datetime(frame["Timestamp"], format="%Y-%m-%d %H:%M", errors="coerce")
    units_line = timestamps.isna() & (frame.index == 0)
    frame, timestamps = frame[~units_line], timestamps[~units_line]
    if timestamps.isna().any():
        raise SchemaError(f"{path.name}: {int(timestamps.isna().sum())} unreadable timestamps")
    try:
        values = frame[MEASUREMENTS].apply(pd.to_numeric)
    except ValueError as error:
        raise SchemaError(f"{path.name}: non-numeric measurement ({error})") from error
    values.index = pd.DatetimeIndex(timestamps, name="Timestamp")
    return values


def load_station(paths: Iterable[Path]) -> pd.DataFrame:
    """Join a station's yearly files into one gap-free minute index.

    Missing minutes become explicit NaN rows so that they count against data coverage.
    """
    frame = pd.concat([read_station_file(path) for path in paths]).sort_index()
    if frame.empty:
        raise SchemaError("no rows")
    duplicated = frame.index.duplicated(keep="first")
    if duplicated.any():
        conflicting = (
            len(frame[~frame.reset_index().duplicated().to_numpy()]) != (~duplicated).sum()
        )
        if conflicting:
            raise SchemaError("two different rows share a timestamp")
        frame = frame[~duplicated]
    return frame.asfreq("min")
