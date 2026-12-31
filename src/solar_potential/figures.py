"""Figures for the README and report. Every value plotted comes from the pipeline results."""

from __future__ import annotations

import calendar
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.dates import DateFormatter
from matplotlib.figure import Figure

from solar_potential.aggregate import monthly_means
from solar_potential.config import Config

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#338ced", "#0e3d7e"])


def style(axis: Axes, title: str) -> None:
    axis.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(colors=MUTED, length=0)
    axis.set_axisbelow(True)


def save(figure: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fixed metadata keeps the file identical between runs.
    figure.savefig(path, dpi=160, bbox_inches="tight", metadata={"Software": None})
    plt.close(figure)


def labels(results: dict[str, Any], keys: list[str]) -> list[str]:
    return [f"{results['stations'][k]['name']}, {results['stations'][k]['country']}" for k in keys]


def annual_resource(results: dict[str, Any]) -> Figure:
    keys = sorted(results["stations"], key=lambda key: results["stations"][key]["annual_ghi"])
    stations = [results["stations"][key] for key in keys]
    diffuse = [station["annual_dhi"] for station in stations]
    direct = [station["annual_ghi"] - station["annual_dhi"] for station in stations]
    figure, axis = plt.subplots(figsize=(8.5, 3.8))
    names = labels(results, keys)
    edge: dict[str, Any] = {"edgecolor": "white", "linewidth": 1.5, "height": 0.6}
    axis.barh(names, direct, color=ORANGE, label="Direct sunlight", **edge)
    axis.barh(names, diffuse, left=direct, color=BLUE, label="Diffuse sky light", **edge)
    for row, station in enumerate(stations):
        axis.text(station["annual_ghi"] + 20, row, f"{station['annual_ghi']:,.0f}", va="center")
    axis.set_xlabel("Global horizontal irradiation, kWh/m² a year", color=MUTED)
    axis.set_xlim(0, max(s["annual_ghi"] for s in stations) * 1.12)
    axis.legend(frameon=False, ncols=2, loc="upper left", bbox_to_anchor=(0, -0.18))
    style(axis, "Sunlight reaching the ground in the measured year")
    return figure


def monthly_yield(
    results: dict[str, Any], daily: dict[str, pd.DataFrame], config: Config
) -> Figure:
    keys = results["ranking"]["base"]
    table = pd.DataFrame({k: monthly_means(daily[k], "yield", config.quality) for k in keys}).T
    figure, axis = plt.subplots(figsize=(9.5, 3.6))
    image = axis.imshow(table.to_numpy(), cmap=SEQUENTIAL, aspect="auto")
    middle = (table.min().min() + table.max().max()) / 2
    for row in range(len(keys)):
        for column in range(12):
            value = float(table.to_numpy()[row, column])
            ink = "white" if value > middle else INK
            axis.text(column, row, f"{value:.1f}", ha="center", va="center", color=ink, fontsize=9)
    axis.set_xticks(range(12), list(calendar.month_abbr)[1:])
    axis.set_yticks(range(len(keys)), labels(results, keys))
    bar = figure.colorbar(image, ax=axis, pad=0.02)
    bar.outline.set_visible(False)  # type: ignore[operator]
    bar.set_label("kWh per kWp per day", color=MUTED)
    style(axis, "Simulated output by month, average day")
    axis.spines["bottom"].set_visible(False)
    return figure


def differences(results: dict[str, Any]) -> Figure:
    """Each site against the top-ranked one, with bootstrap intervals."""
    ranking = results["ranking"]["base"]
    best = ranking[0]
    rows = []
    for item in results["comparison"]["yield"]:
        if best not in (item["first"], item["second"]):
            continue
        sign = 1 if item["second"] == best else -1
        other = item["first"] if sign == 1 else item["second"]
        low, high = sorted((sign * item["low"], sign * item["high"]))
        rows.append((other, sign * item["difference"], low, high))
    rows.sort(key=lambda row: ranking.index(row[0]), reverse=True)
    figure, axis = plt.subplots(figsize=(8.5, 3.4))
    names = labels(results, [row[0] for row in rows])
    for position, (_, value, low, high) in enumerate(rows):
        axis.plot([low, high], [position] * 2, color=BLUE, linewidth=2, solid_capstyle="round")
        axis.plot(value, position, "o", color=BLUE, markersize=8, markeredgecolor="white")
    axis.set_yticks(range(len(rows)), names)
    axis.set_ylim(-0.6, len(rows) - 0.4)
    axis.axvline(0, color=MUTED, linewidth=1)
    axis.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    axis.set_xlabel("Difference in daily output, kWh per kWp, with 95% interval", color=MUTED)
    style(
        axis, f"Output compared with {results['stations'][best]['name']} on the same calendar days"
    )
    return figure


def dust(results: dict[str, Any], daily: dict[str, pd.DataFrame]) -> Figure:
    keys = results["ranking"]["base"]
    figure, axes = plt.subplots(
        len(keys), 1, figsize=(9, 1.9 * len(keys)), sharex=True, sharey=True
    )
    for axis, key in zip(axes, keys, strict=True):
        ratio = 100 * daily[key]["soiling_ratio"]
        axis.plot(ratio.index, ratio, color=BLUE, linewidth=1.5)
        axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        axis.yaxis.set_major_formatter("{x:.0f}%")
        style(axis, labels(results, [key])[0])
        axis.title.set_fontsize(10)
    axes[-1].xaxis.set_major_formatter(DateFormatter("%b %Y"))
    figure.suptitle(
        "Output of the rarely washed module, relative to the regularly washed one",
        x=0.06, ha="left", color=INK, fontsize=12,
    )  # fmt: skip
    figure.tight_layout()
    return figure


def draw_all(results: dict[str, Any], daily: dict[str, pd.DataFrame], config: Config) -> None:
    folder = config.paths.results / "figures"
    save(annual_resource(results), folder / "annual_resource.png")
    save(monthly_yield(results, daily, config), folder / "monthly_yield.png")
    save(differences(results), folder / "differences.png")
    save(dust(results, daily), folder / "soiling.png")
