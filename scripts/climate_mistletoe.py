#%%
from pathlib import Path
import cartopy.crs as ccrs
import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import city_funcs as cf
import interpolate_cru as interp
#%%
# --- Configuration ---
DATA_DIR = Path("../datasets")
OUT_DIR = Path("figures_mistletoe")

BG_COLOR = "#0b1936"
LAND_COLOR = "darkgreen"
WARM_COLOR = "#d92626"
COOL_COLOR = "#bde0fe"

NICE_GRID = np.array([0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0])
#%%
# --- Bubble Scaling & Legend Helpers ---
def scale_size(val, max_abs: float):
    """Map |anomaly| linearly to marker area (pt^2) so bubbles stay balanced per country."""
    return 18 + 220 * (np.abs(val) / max(max_abs, 1.0))


def _nice_levels(max_val: float, count: int) -> list[float]:
    if max_val <= 0:
        return []
    top = float(NICE_GRID[np.argmin(np.abs(NICE_GRID - max_val))])
    if count == 1:
        return [top]

    vals = []
    for target in np.linspace(top, top / count, count):
        v = float(NICE_GRID[np.argmin(np.abs(NICE_GRID - target))])
        if v not in vals:
            vals.append(v)
    return sorted(vals, reverse=True)


def build_legend_values(anoms: pd.Series) -> list[float]:
    pos = anoms[anoms >= 0]
    neg = -anoms[anoms < 0]

    if len(pos) > 0 and len(neg) == 0:
        return _nice_levels(float(pos.max()), 3)
    if len(neg) > 0 and len(pos) == 0:
        return [-v for v in reversed(_nice_levels(float(neg.max()), 3))]

    max_pos, max_neg = float(pos.max()), float(neg.max())
    if max_pos >= 2 * max_neg:
        n_pos, n_neg = 3, 1
    elif max_neg >= 2 * max_pos:
        n_pos, n_neg = 1, 3
    else:
        n_pos, n_neg = 2, 2

    pos_levels = _nice_levels(max_pos, n_pos)
    neg_levels = [-v for v in reversed(_nice_levels(max_neg, n_neg))]
    return pos_levels + neg_levels

#%%
# --- Plotting ---
def plot_climate_mistletoe(
    country_name: str,
    countries: gpd.GeoDataFrame,
    cities_df: pd.DataFrame,
    sampler: interp.CruSampler,
    target_year: int = 2025,
    top_n: int = 20,
    out_file: Path | str | None = None,
    seed: int = 42,
    show: bool = True,
) -> pd.DataFrame:
    mainland_gdf, iso_a2 = cf.get_country_mainland(countries, country_name)
    selected = cf.select_mainland_cities(cities_df, mainland_gdf, iso_a2, n=top_n)
    if selected.empty:
        raise ValueError(f"No cities found inside {country_name!r} mainland polygon.")

    plot_df = selected.copy()
    plot_df["anom"] = sampler.sample(plot_df)
    plot_df = plot_df.dropna(subset=["anom"]).sort_values(
        "anom", key=lambda s: s.abs(), ascending=False
    )
    max_abs = float(plot_df["anom"].abs().max())

    # Equal-area projection centered on mainland
    fig_w, fig_h = 6, 7
    centroid = mainland_gdf.to_crs("EPSG:6933").geometry.centroid.to_crs("EPSG:4326").iloc[0]
    proj = ccrs.LambertAzimuthalEqualArea(
        central_longitude=centroid.x, central_latitude=centroid.y
    )

    minx, miny, maxx, maxy = mainland_gdf.to_crs(proj).total_bounds
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    half_w = (maxx - minx) * 0.72
    half_h = (maxy - miny) * 0.75

    target_aspect = fig_w / fig_h
    if (half_w / half_h) < target_aspect:
        half_w = half_h * target_aspect
    else:
        half_h = half_w / target_aspect

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), subplot_kw={"projection": proj})
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(cx - half_w, cx + half_w)
    ax.set_ylim(cy - half_h, cy + half_h)
    ax.spines["geo"].set_visible(False)

    # Background snow (strictly behind map & text)
    rng = np.random.default_rng(seed)
    n_flakes = 140
    snow_rgba = np.column_stack([
        np.ones((n_flakes, 3)),
        rng.uniform(0.30, 0.90, n_flakes),
    ])
    ax.scatter(
        rng.uniform(0, 1, n_flakes),
        rng.uniform(0, 1, n_flakes),
        s=rng.uniform(2, 50, n_flakes),
        c=snow_rgba,
        edgecolors="none",
        transform=ax.transAxes,
        zorder=1,
    )

    # Country polygon & city bubbles
    ax.add_geometries(
        mainland_gdf.geometry,
        crs=ccrs.PlateCarree(),
        facecolor=LAND_COLOR,
        edgecolor="none",
        zorder=2,
    )
    ax.scatter(
        plot_df["lon"],
        plot_df["lat"],
        s=scale_size(plot_df["anom"], max_abs),
        c=np.where(plot_df["anom"] >= 0, WARM_COLOR, COOL_COLOR),
        edgecolors="w",
        linewidths=0.9,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )

    # Dynamic diverging legend
    legend_vals = build_legend_values(plot_df["anom"])
    handles = [
        ax.scatter(
            [], [],
            s=scale_size(v, max_abs),
            color=WARM_COLOR if v >= 0 else COOL_COLOR,
            edgecolors="w",
            linewidths=0.8,
            label=f"{v:+g} °C".replace("-", "\u2212"),
        )
        for v in legend_vals
    ]
    leg = ax.legend(
        handles=handles,
        title=r"T$_{2\sf{m}}$ anomaly",
        loc="center right",
        bbox_to_anchor=(1.05, 0.22),
        frameon=True,
        facecolor=BG_COLOR,
        edgecolor=(1, 1, 1, 0.35),
        framealpha=0.88,
        labelspacing=1.2,
        borderpad=0.8,
        labelcolor="w",
        title_fontsize=10,
        fontsize=9.5,
    )
    leg.get_title().set_color("w")
    leg.set_zorder(10)

    # Title & caption
    ax.text(
        0.03, 0.975, "The climate\nmistletoe",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=20, fontweight="bold",
        color="white",
        path_effects=[pe.withStroke(linewidth=3.5, foreground=WARM_COLOR)],
        zorder=10,
    )
    ax.text(
        0.015, 0.015,
        f"{country_name}: 2-m air temperature anomaly for Dec {target_year}\n"
        "with respect to 1991–2020 from CRU TS v4.10 (top 20 cities)",
        transform=ax.transAxes,
        color="w",
        fontsize=9.5,
        path_effects=[pe.withStroke(linewidth=1.5, foreground="k")],
        zorder=10,
    )

    ax.text(1., .7, 'Chart: Tiago Silva',
            rotation=90, color=COOL_COLOR,
            weight='bold', alpha=.5,
            transform=ax.transAxes,)

    if out_file is None:
        out_file = OUT_DIR / f"climate_mistletoe_{country_name.lower().replace(' ', '_')}.png"
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0, facecolor=BG_COLOR)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return plot_df

#%%
# --- run once (or loop over any list of countries) ---
if __name__ == "__main__":
    cities = cf.load_cities(DATA_DIR / "cities15000.txt")
    countries = gpd.read_file(DATA_DIR / "countries_10m.shp")
    dec_anom, target_year = interp.load_dec_anomaly(DATA_DIR / "cru_ts4.10.1901.2025.tmp.dat.nc")
    sampler = interp.CruSampler(dec_anom)

    for country in ["Canada", "Portugal", "Germany", "Austria", "Mexico", "People's Republic of China", 'Greece', 'India', 'Japan', 'Italy', 'Denmark', 'Netherlands', 'Vietnam', 'United Kingdom', 'Ireland', 'New Zealand', 'Australia', 'Nepal', 'Belgium', 'Slovenia', 'Norway', 'France', 'Serbia', 'Switzerland', 'Spain', 'Bangladesh']:
        plot_climate_mistletoe(country, countries, cities, sampler, target_year=target_year)
# %%
