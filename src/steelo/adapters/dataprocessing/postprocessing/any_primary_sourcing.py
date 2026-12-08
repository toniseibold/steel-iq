"""Visualize physical iron deliveries to European steelworks in the quota runs."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import pycountry

from .route_classification import DRI_COAL, DRI_GAS, DRI_HYDROGEN, technology_route_label
from .scenario_story_analysis import save

INK = "#233343"
MUTED = "#465766"
ROUTES = {
    "BF": ("BF", "#636363"),
    "BF+CCS": ("BF + CCS", "#b8b8b8"),
    DRI_GAS: ("NG DRI", "#f2c14e"),
    DRI_HYDROGEN: ("H₂ DRI", "#1f78b4"),
    DRI_COAL: ("Coal DRI", "#b75346"),
    "MOE": ("Molten oxide electrolysis", "#9467bd"),
}
SCOPES = {"eu": "EU-origin iron", "global": "Any-origin iron"}
PIE_QUOTA = 0.30


def source_mix(deliveries: pd.DataFrame, *, family: str = "dri") -> pd.DataFrame:
    """Aggregate the same delivered tonnes by country and production route across quota runs."""
    sources = deliveries.loc[deliveries.family.eq(family)].copy()
    sources["route"] = [technology_route_label(t, r) for t, r in zip(sources.technology, sources.reductant)]
    return sources.groupby(["scope", "year", "share", "source_iso3", "route"], as_index=False).allocated_volume.sum()


def route_styles(sourcing):
    routes = sourcing.route.unique()
    styles = {route: style for route, style in ROUTES.items() if route in routes}
    for i, route in enumerate(sorted(set(routes) - styles.keys())):
        styles[route] = (route, plt.get_cmap("tab20")(i % 20))
    return styles


def route_legend(fig, styles, *, y):
    fig.legend(
        handles=[Patch(facecolor=colour, label=label) for label, colour in styles.values()],
        loc="lower center",
        bbox_to_anchor=(0.53, y),
        ncol=len(styles),
        frameon=False,
        fontsize=8.5,
        labelcolor=INK,
    )


def draw_route_pies(fig, axes, years, sourcing, quota=PIE_QUOTA):
    selected = sourcing[sourcing.share.eq(quota)]
    styles = route_styles(selected)
    totals = selected.groupby(["year", "scope", "route"]).allocated_volume.sum()
    fig.text(
        0.53,
        0.355,
        f"Sources of iron at the {quota:.0%} quota",
        ha="center",
        fontsize=10,
        fontweight="bold",
        color=INK,
    )
    for year, axis in zip(years, axes):
        bounds = axis.get_position()
        for i, (scope, label) in enumerate(SCOPES.items()):
            center = bounds.x0 + bounds.width * (0.25 + 0.5 * i)
            pie = fig.add_axes((center - 0.056, 0.185, 0.112, 0.16))
            values = totals.get((year, scope), pd.Series(dtype=float)).reindex(styles, fill_value=0)
            values = values[values.gt(0)]
            if not values.empty:
                _, _, labels = pie.pie(
                    values,
                    colors=[styles[route][1] for route in values.index],
                    startangle=90,
                    counterclock=False,
                    autopct=lambda pct: f"{pct:.0f}%" if pct >= 9 else "",
                    pctdistance=0.63,
                    wedgeprops=dict(edgecolor="white", linewidth=0.65),
                )
                for text, route in zip(labels, values.index):
                    text.set(color="white" if route in {"BF", DRI_HYDROGEN, "MOE"} else INK, fontsize=8)
            else:
                pie.text(0.5, 0.5, "No iron deliveries", ha="center", va="center", color=MUTED, fontsize=8)
            pie.set_axis_off()
            fig.text(center, 0.173, label, ha="center", color=INK, fontsize=8.5)
    route_legend(fig, styles, y=0.116)


def country_label(code):
    labels = {"ARE": "UAE", "GBR": "United Kingdom", "RUS": "Russia", "USA": "United States"}
    return labels.get(code, getattr(pycountry.countries.get(alpha_3=code), "name", code))


def draw_country_and_route(sourcing: pd.DataFrame, output: Path, *, hydrogen: bool = False, missing=()):
    """Show country and route jointly at every modeled quota level."""
    styles = route_styles(sourcing)
    years = sorted(sourcing.year.unique())
    shares = sorted(sourcing.share.unique())
    positions = {share: i for i, share in enumerate(shares)}
    if hydrogen and set(styles) != {DRI_HYDROGEN}:
        raise ValueError("The hydrogen sourcing figure requires hydrogen DRI deliveries")
    largest_t = sourcing.groupby(["scope", "year", "share", "source_iso3"]).allocated_volume.sum()
    scale_mt = 10 * np.ceil(largest_t.max() / 0.94 / 1e7)
    fig, axes = plt.subplots(
        2,
        len(years),
        figsize=(11.8, 6.7 if hydrogen else 8.0),
        squeeze=False,
        gridspec_kw={"height_ratios": [4, 1]} if hydrogen else None,
    )
    fig.subplots_adjust(left=0.157, right=0.976, top=0.80, bottom=0.17, wspace=0.12, hspace=0.48 if hydrogen else 0.36)
    product = "H₂ DRI" if hydrogen else "Iron"
    title = (
        "Where Europe gets its hydrogen DRI" if hydrogen else "Where Europe gets its iron under the any-primary quotas"
    )
    recipient = "European EAFs" if hydrogen else "European steelworks"
    fig.text(
        0.055,
        0.96,
        title,
        color=INK,
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.055,
        0.896,
        f"EC–W  /  {product} delivered to {recipient}  /  Requested quota at the top of each column",
        color=MUTED,
        fontsize=9.5,
        va="top",
    )
    for row, (scope, label) in enumerate(SCOPES.items()):
        group = sourcing[sourcing.scope.eq(scope)]
        countries = sorted(group.source_iso3.unique(), key=country_label)
        country_positions = {code: i for i, code in enumerate(countries)}
        bar_height = min(0.64, 0.32 * len(countries)) if hydrogen else 0.64
        panel_scale = scale_mt
        if hydrogen:
            increment = 1 if scope == "eu" else 10
            panel_scale = increment * np.ceil(largest_t.loc[scope].max() / 0.94 / 1e6 / increment)
            label = f"{label.replace('iron', product)} · {panel_scale:.0f} Mt/year per full column width"
        for col, year in enumerate(years):
            axis = axes[row, col]
            selected = group[group.year.eq(year)]
            for (code, share), mix in selected.groupby(["source_iso3", "share"]):
                left = positions[share] + 0.03
                for route, (_, colour) in styles.items():
                    width = mix.loc[mix.route.eq(route), "allocated_volume"].sum() / 1e6 / panel_scale
                    if width > 0:
                        axis.barh(country_positions[code], width, left=left, height=bar_height, color=colour)
                        left += width
            for missing_scope, missing_share in missing:
                if missing_scope == scope and missing_share in positions:
                    left = positions[missing_share]
                    axis.axvspan(left, left + 1, color="#e1e7eb", alpha=0.55, zorder=-1)
            axis.set(
                xlim=(0, len(shares)),
                ylim=(len(countries) - 0.5, -0.5),
                xticks=np.arange(len(shares)) + 0.5,
                yticks=np.arange(len(countries)),
                yticklabels=[country_label(code) for code in countries] if col == 0 else [],
            )
            axis.set_xticklabels([f"{share:.0%}" for share in shares])
            axis.tick_params(
                axis="x",
                top=True,
                labeltop=True,
                bottom=False,
                labelbottom=False,
                length=0,
                colors=MUTED,
                labelsize=8,
                pad=2,
            )
            axis.tick_params(axis="y", length=0, colors=INK, labelsize=8)
            axis.set_title(str(year), loc="left", fontsize=11, color=INK, fontweight="bold", pad=13)
            for x in range(len(shares) + 1):
                axis.axvline(x, color="#e1e7eb", linewidth=0.65, zorder=0)
            axis.grid(axis="y", color="#eef1f3", linewidth=0.60, zorder=0)
            axis.set_axisbelow(True)
            for spine in axis.spines.values():
                spine.set_visible(False)
        bounds = axes[row, 0].get_position()
        fig.text(0.055, bounds.y1 + (0.057 if hydrogen else 0.045), label, color=INK, fontsize=10, fontweight="bold")
    if not hydrogen:
        route_legend(fig, styles, y=0.106)
    scale_note = (
        "Bar length gives physical H₂ DRI delivered. The two sourcing scopes use different volume scales."
        if hydrogen
        else f"Bar length gives physical iron delivered. One full column width represents {scale_mt:.0f} Mt/year."
    )
    fig.text(
        0.055,
        0.045,
        f"{scale_note}\n"
        "Country denotes the location of the ironmaking furnace. Deliveries include transfers within Europe."
        + (" Shaded columns indicate unavailable runs." if missing else ""),
        color=MUTED,
        fontsize=8.5,
        linespacing=1.45,
    )
    save(fig, output)
