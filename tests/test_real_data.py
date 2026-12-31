"""Checks on the downloaded files. Skipped until ``make data`` has been run."""

import json

import pandas as pd
import pytest
from conftest import ROOT

from solar_potential.load import load_station

NOTEBOOK = json.loads((ROOT / "tests/data/notebook_statistics.json").read_text())


@pytest.mark.parametrize("key", NOTEBOOK)
def test_files_are_the_ones_the_original_notebooks_used(config, key):
    """describe() output saved in the 2024 notebooks, to the last printed digit."""
    path = ROOT / "data/raw" / config.stations[key].file
    if not path.exists():
        pytest.skip("run 'make data' first")
    data = load_station(path)
    saved = pd.DataFrame(NOTEBOOK[key])
    actual = data.describe().loc[["count", "mean", "std", "min", "max"], saved.columns]
    pd.testing.assert_frame_equal(actual, saved.loc[actual.index], check_dtype=False, atol=6e-7)
