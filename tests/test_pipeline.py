"""End-to-end runs on synthetic files, through the same entry point a user calls."""

import json
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import ROOT, make_station_data
from streamlit.testing.v1 import AppTest

from solar_potential import download
from solar_potential.cli import main
from solar_potential.download import ChecksumError, fetch, verify


@pytest.fixture(scope="module")
def workspace(tmp_path_factory, config):
    """Two sites for 370 days. The second gets a third less direct sunlight."""
    folder = tmp_path_factory.mktemp("run")
    settings = yaml.safe_load((ROOT / "configs/assessment.yaml").read_text(encoding="utf-8"))
    kept = {key: settings["stations"][key] for key in ("malanville", "bumbuna")}
    for (key, station), cloud in zip(kept.items(), (1.0, 0.67), strict=True):
        station["file"] = f"{key}.csv"
        data = make_station_data(config.stations[key], "2022-01-01", 370, cloud, seed=len(key))
        (folder / "raw").mkdir(exist_ok=True)
        data.round(1).to_csv(folder / "raw" / f"{key}.csv", date_format="%Y-%m-%d %H:%M")
    settings["stations"] = kept
    settings["paths"] = {"raw": str(folder / "raw"), 
                         "results": str(folder / "reports")}  # fmt: skip
    settings["statistics"]["bootstrap_samples"] = 500
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(settings))
    assert main(["run", "--config", str(path), "--workers", "1"]) == 0
    return folder


def test_sunnier_site_ranks_first_in_every_scenario(workspace):
    results = json.loads((workspace / "reports/results.json").read_text(encoding="utf-8"))
    assert all(order == ["malanville", "bumbuna"] for order in results["ranking"].values())
    comparison = results["comparison"]["yield"][0]
    sign = 1 if comparison["first"] == "malanville" else -1
    assert min(sign * comparison["low"], sign * comparison["high"]) > 0
    assert 0.6 < results["stations"]["malanville"]["performance_ratio"] < 0.86


def test_reported_annual_total_matches_the_daily_file(workspace):
    results = json.loads((workspace / "reports/results.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(workspace / "reports/daily/malanville.csv")
    # 370 days are pooled by month, so the plain daily mean agrees only closely.
    assert results["stations"]["malanville"]["annual_ghi"] == pytest.approx(
        daily["ghi"].mean() * 365.25, rel=0.01
    )


def test_figures_are_written(workspace):
    assert len(list((workspace / "reports/figures").glob("*.png"))) >= 3


def test_missing_raw_file_gives_advice_not_a_traceback(workspace, tmp_path, caplog):
    settings = yaml.safe_load((workspace / "config.yaml").read_text())
    settings["paths"]["raw"] = str(tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings))
    assert main(["run", "--config", str(path), "--workers", "1"]) == 1
    assert "download" in caplog.text


def test_wrong_time_zone_stops_the_run(workspace, tmp_path, caplog):
    settings = yaml.safe_load((workspace / "config.yaml").read_text())
    settings["stations"]["malanville"]["utc_offset"] = 4
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings))
    assert main(["run", "--config", str(path), "--workers", "1"]) == 1
    assert "clock" in caplog.text


def test_changed_file_is_refused(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("changed")
    with pytest.raises(ChecksumError):
        verify(path, {"a.csv": "0" * 64})


def test_interrupted_download_leaves_no_data_file(tmp_path, monkeypatch):
    class Broken:
        def __enter__(self):
            return self

        def __exit__(self, *details):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield b"half"
            raise ConnectionError("lost")

    monkeypatch.setattr(download.requests, "get", lambda *a, **k: Broken())
    with pytest.raises(ConnectionError):
        fetch("https://example.invalid/a.csv", tmp_path / "a.csv")
    assert not (tmp_path / "a.csv").exists()


def test_archive_is_unpacked_by_name(workspace, tmp_path, monkeypatch, config):
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for station in config.stations.values():
            bundle.writestr(station.file, "data")
        bundle.writestr("../outside.csv", "unwanted")
    monkeypatch.setattr(download, "fetch", lambda url, target: shutil.copy(archive, target))
    raw = tmp_path / "raw"
    raw.mkdir()
    download.download_archive("https://example.invalid", config.stations.values(), raw, {})
    assert sorted(p.name for p in raw.iterdir()) == sorted(
        station.file for station in config.stations.values()
    )
    assert not (tmp_path / "outside.csv").exists()


@pytest.mark.skipif(not (ROOT / "reports/results.json").exists(), reason="no committed results")
def test_dashboard_opens_and_filters():
    app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=60).run()
    assert not app.exception
    app.multiselect[0].set_value(["malanville"]).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 1
    app.multiselect[0].set_value([]).run()
    assert app.info


def test_committed_results_are_complete():
    path = ROOT / "reports/results.json"
    if not path.exists():
        pytest.skip("no committed results")
    stations = json.loads(path.read_text(encoding="utf-8"))["stations"]
    assert all(np.isfinite(station["annual_ghi"]) for station in stations.values())
