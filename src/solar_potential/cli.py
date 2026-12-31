"""Command line: ``solar-potential download | run | all``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import requests

from solar_potential.config import DEFAULT_CONFIG, load_config
from solar_potential.download import (
    CHECKSUM_FILE,
    ChecksumError,
    download_station,
    load_checksums,
    sha256,
)
from solar_potential.pipeline import run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="solar-potential", description=__doc__)
    parser.add_argument("command", choices=["download", "run", "all"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--workers", type=int, help="stations processed at once (default: up to 3)")
    parser.add_argument(
        "--record-checksums",
        action="store_true",
        help="accept the downloaded files as the new reference version",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        config = load_config(arguments.config)
        if arguments.command in ("download", "all"):
            known = {} if arguments.record_checksums else load_checksums()
            files = [
                path
                for station in config.stations.values()
                for path in download_station(station, config.paths.raw, known)
            ]
            if arguments.record_checksums:
                recorded = {path.name: sha256(path) for path in files}
                CHECKSUM_FILE.write_text(json.dumps(recorded, indent=2) + "\n")
        if arguments.command in ("run", "all"):
            results = run(config, arguments.workers)
            for place, key in enumerate(results["ranking"]["base"], start=1):
                station = results["stations"][key]
                print(
                    f"{place}. {station['name']}, {station['country']}: "
                    f"{station['annual_yield']['base']:,.0f} kWh per kWp a year, "
                    f"GHI {station['annual_ghi']:,.0f} kWh/m²"
                )
    except (OSError, ValueError, ChecksumError, requests.RequestException) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
