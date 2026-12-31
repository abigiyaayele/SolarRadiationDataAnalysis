import pandas as pd
import pytest

from solar_potential.load import MEASUREMENTS, SchemaError, load_station, read_station_file


def write(path, data: pd.DataFrame, **extra):
    data.assign(**extra).to_csv(path, date_format="%Y-%m-%d %H:%M")
    return path


def test_empty_comments_column_does_not_delete_rows(tmp_path, clear_week):
    """Regression: the original notebook and app lost every row through dropna()."""
    path = write(tmp_path / "a.csv", clear_week, Comments=None)
    loaded = read_station_file(path)
    assert len(loaded) == len(clear_week)
    assert list(loaded.columns) == MEASUREMENTS


def test_missing_column_is_named(tmp_path, clear_week):
    path = write(tmp_path / "a.csv", clear_week.drop(columns="DNI"))
    with pytest.raises(SchemaError, match="DNI"):
        read_station_file(path)


def test_text_in_a_measurement_is_rejected(tmp_path, clear_week):
    damaged = clear_week.astype(object)
    damaged.iloc[10, 0] = "broken"
    with pytest.raises(SchemaError, match="non-numeric"):
        read_station_file(write(tmp_path / "a.csv", damaged))


def test_unreadable_timestamp_is_rejected(tmp_path, clear_week):
    path = write(tmp_path / "a.csv", clear_week.head(20))
    path.write_text(path.read_text().replace("2022-03-01 00:05", "yesterday"))
    with pytest.raises(SchemaError, match="timestamp"):
        read_station_file(path)


def test_gap_between_files_becomes_missing_rows(tmp_path, clear_week):
    first = write(tmp_path / "a.csv", clear_week.iloc[:100])
    second = write(tmp_path / "b.csv", clear_week.iloc[130:200])
    joined = load_station([second, first])
    assert len(joined) == 200
    assert joined["GHI"].isna().sum() == 30


def test_identical_overlap_is_merged_but_conflict_is_an_error(tmp_path, clear_week):
    first = write(tmp_path / "a.csv", clear_week.iloc[:100])
    same = write(tmp_path / "b.csv", clear_week.iloc[90:150])
    assert len(load_station([first, same])) == 150
    different = write(tmp_path / "c.csv", clear_week.iloc[90:150] + 1)
    with pytest.raises(SchemaError, match="share a timestamp"):
        load_station([first, different])
