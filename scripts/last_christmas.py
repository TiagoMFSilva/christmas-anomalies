#%%
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import cartopy.crs as ccrs

# --- configuration ---
DATA_DIR = Path("../datasets")
OUT_FILE = Path("last_christmas.png")
BG_COLOR = "#0b1936"
WARM_COLOR = "#d92626"
COOL_COLOR = "#bde0fe"
LAND_COLOR = "darkgreen"

#%%
def scale_size(val):
    """Map |anomaly| (°C) to marker area (pt^2) consistently for data and legend."""
    return 5 + 45 * np.abs(val)

# Load data and compute Dec 2025 anomaly vs. 1991-2020
stations = pd.read_parquet(DATA_DIR / "slim_stations.parquet").copy()
countries = gpd.read_file(DATA_DIR / "countries_10m.shp")
greenland = countries.loc[countries["NAME_EN"] == "Greenland", "geometry"]

df = pd.read_parquet(DATA_DIR / "carra_t2m_daily.parquet")
df.index = pd.DatetimeIndex(df.index)

dec_df = df[df.index.month == 12]
clim_1991_2020 = dec_df.loc["1991":"2020"].mean()
dec_2025 = dec_df.loc["2025"].mean()
anom = dec_2025 - clim_1991_2020

# Align stations with anomaly columns (normalize to str in case index is int)
stations.index = stations.index.astype(str)
anom.index = anom.index.astype(str)
plot_df = (
    stations.assign(anom=anom.to_numpy())
    .dropna(subset=["anom"])
    .sort_values("anom", key=lambda s: s.abs(), ascending=False)
)

# Map setup
proj = ccrs.NorthPolarStereo(central_longitude=-42, true_scale_latitude=70)
fig, ax = plt.subplots(figsize=(6, 7), subplot_kw={"projection": proj})

fig.patch.set_facecolor(BG_COLOR)
ax.set_facecolor(BG_COLOR)
ax.set_extent([-68, -22, 58.5, 84.5], crs=ccrs.PlateCarree())
ax.spines["geo"].set_visible(False)

# Background snow (reproducible, single vectorized call, behind everything)
rng = np.random.default_rng(42)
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

# Greenland and station anomaly bubbles
ax.add_geometries(
    greenland,
    crs=ccrs.PlateCarree(),
    facecolor=LAND_COLOR,
    edgecolor="none",
    zorder=2,
)

ax.scatter(
    plot_df["lon"],
    plot_df["lat"],
    s=scale_size(plot_df["anom"]),
    c=np.where(plot_df["anom"] >= 0, WARM_COLOR, COOL_COLOR),
    edgecolors="w",
    linewidths=0.9,
    transform=ccrs.PlateCarree(),
    zorder=4,
)

# legend and typography (all strictly above snow and map)
legend_vals = [7, 5, 3, 1]
handles = [
    ax.scatter(
        [], [],
        s=scale_size(v),
        c=WARM_COLOR if v >= 0 else COOL_COLOR,
        edgecolors="w",
        linewidths=0.8,
        label=f"{v:+d} °C",
    )
    for v in legend_vals
]

leg = ax.legend(
    handles=handles,
    title=r"T$_{2\sf{m}}$ anomaly",
    loc="center right",
    bbox_to_anchor=(0.99, 0.22),
    frameon=True,
    labelspacing=1.2,
    borderpad=0.8,
    labelcolor="k",
    title_fontsize=10,
    fontsize=9.5,
)
leg.get_title().set_color("k")
leg.set_zorder(10)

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
    "2-m air temperature anomaly for Dec 2025\n"
    "with respect to 1991–2020 from CARRA-1 at PROMICE sites",
    transform=ax.transAxes,
    color="w",
    fontsize=9.5,
    path_effects=[pe.withStroke(linewidth=1.5, foreground="k")],
    zorder=10,
)

plt.savefig(OUT_FILE, dpi=300, bbox_inches="tight", pad_inches=0, facecolor=BG_COLOR)
# plt.close(fig)
# %%
