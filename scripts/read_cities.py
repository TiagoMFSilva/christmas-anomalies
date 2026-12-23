#%%
import csv
from pathlib import Path
from pyproj import CRS
from shapely import union_all
import cartopy.crs as ccrs
import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import xarray as xr
#%%

# --- Configuration ---
DATA_DIR = Path("../datasets")
OUT_DIR = Path("../figures")

BG_COLOR = "#0b1936"
LAND_COLOR = "darkgreen"
WARM_COLOR = "#d92626"
COOL_COLOR = "#bde0fe"

GEONAMES_COLS = [
    "geonameid", "name", "asciiname", "alternatenames", "lat", "lon",
    "feature_class", "feature_code", "iso_a2", "cc2", "admin1", "admin2",
    "admin3", "admin4", "population", "elevation", "dem", "timezone", "mod_date",
]
NICE_GRID = np.array([0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0])

#%%
# --- One-time Data Loaders ---
def load_cities(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=GEONAMES_COLS,
        usecols=["name", "lat", "lon", "iso_a2", "feature_code", "population"],
        dtype={
            "name": "string",
            "lat": "float64",
            "lon": "float64",
            "iso_a2": "string",
            "feature_code": "string",
            "population": "int64",
        },
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        encoding="utf-8",
    )
    return df[df["feature_code"] != "PPLX"].reset_index(drop=True)


def load_dec_anomaly(path: Path, clim_start: int = 1991, clim_end: int = 2020) -> tuple[xr.DataArray, int]:
    with xr.open_dataset(path) as ds:
        dec = ds["tmp"].sel(time=ds["time"].dt.month == 12)
        clim_mask = (dec["time"].dt.year >= clim_start) & (dec["time"].dt.year <= clim_end)
        dec_clim = dec.sel(time=clim_mask).mean(dim="time")
        last_dec = dec.isel(time=-1)
        target_year = int(last_dec["time"].dt.year.item())
        anom = (last_dec - dec_clim).transpose("lat", "lon").load()
    return anom, target_year


# --- Spatial & Sampling Helpers ---
def _to_xyz(lat_deg, lon_deg):
    lat_r, lon_r = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    return np.column_stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r),
    ])


class CruSampler:
    """Bilinearly samples a 2D CRU field with a prebuilt nearest-land-cell fallback."""

    def __init__(self, anom_da: xr.DataArray):
        self.da = anom_da
        grid = anom_da.values
        lon2d, lat2d = np.meshgrid(anom_da["lon"].values, anom_da["lat"].values)
        valid = ~np.isnan(grid)
        self._valid_vals = grid[valid]
        self._tree = cKDTree(_to_xyz(lat2d[valid], lon2d[valid]))

    def sample(self, pts_df: pd.DataFrame) -> np.ndarray:
        lats = pts_df["lat"].to_numpy()
        lons = pts_df["lon"].to_numpy()
        vals = self.da.interp(
            lat=xr.DataArray(lats, dims="city"),
            lon=xr.DataArray(lons, dims="city"),
        ).to_numpy()

        missing = np.isnan(vals)
        if missing.any():
            _, idx = self._tree.query(_to_xyz(lats[missing], lons[missing]))
            vals[missing] = self._valid_vals[idx]
        return vals

def _extract_iso_a2(geom_country: gpd.GeoDataFrame) -> str | None:
    """Return a valid 2-letter ISO code if present in the shapefile, else None."""
    col_map = {c.upper(): c for c in geom_country.columns}
    for key in ("ISO_A2_EH", "ISO_A2", "ISO2", "CCA2"):
        col = col_map.get(key)
        if col is None:
            continue
        val = geom_country[col].iloc[0]
        if pd.notna(val):
            code = str(val).strip().upper()
            if len(code) == 2 and code.isalpha():  # rejects "-99", "", etc.
                return code
    return None

def get_country_mainland(
    countries: gpd.GeoDataFrame,
    country_name: str,
    max_gap_km: float = 250.0,
    coastal_km: float = 50.0,
    min_area_frac: float = 0.002,
) -> tuple[gpd.GeoDataFrame, str]:
    """Keep the main landmass plus chained major islands and nearby coastal islands."""
    geom_country = countries[countries["NAME_EN"] == country_name]
    if geom_country.empty:
        raise ValueError(f"Country {country_name!r} not found in shapefile.")

    iso_a2 = _extract_iso_a2(geom_country)

    exploded = geom_country.explode(index_parts=False).reset_index(drop=True)
    if len(exploded) == 1:
        return exploded, iso_a2

    # Pick largest piece first, then project locally so Arctic distances aren't distorted
    largest_idx = int(exploded.to_crs("EPSG:6933").area.idxmax())
    center = exploded.iloc[[largest_idx]].to_crs("EPSG:6933").geometry.centroid.to_crs("EPSG:4326").iloc[0]
    local_crs = CRS.from_proj4(
        f"+proj=laea +lat_0={center.y} +lon_0={center.x} +datum=WGS84 +units=m"
    )

    geoms_m = exploded.to_crs(local_crs).geometry
    areas = geoms_m.area.to_numpy()
    min_major_area = areas[largest_idx] * min_area_frac
    max_gap_m = max_gap_km * 1_000
    coastal_m = coastal_km * 1_000

    # BFS over major islands; attach smaller coastal islands as non-chaining leaves
    kept = {largest_idx}
    frontier = {largest_idx}

    while frontier:
        frontier_geom = union_all(geoms_m.iloc[list(frontier)].to_numpy())
        remaining = [i for i in range(len(exploded)) if i not in kept]
        if not remaining:
            break

        dists = geoms_m.iloc[remaining].distance(frontier_geom).to_numpy()
        new_major = {
            idx for idx, d in zip(remaining, dists)
            if d <= max_gap_m and areas[idx] >= min_major_area
        }
        new_coastal = {
            idx for idx, d in zip(remaining, dists)
            if d <= coastal_m
        }

        kept.update(new_major | new_coastal)
        frontier = new_major

    # Dissolve kept pieces into a single 1-row GeoDataFrame (compatible with downstream code)
    core_geom = union_all(exploded.geometry.iloc[sorted(kept)].to_numpy())
    core_gdf = gpd.GeoDataFrame(
        geom_country.iloc[[0]].drop(columns="geometry").reset_index(drop=True),
        geometry=[core_geom],
        crs=countries.crs,
    )
    return core_gdf, iso_a2

def select_mainland_cities(
    cities_df: pd.DataFrame,
    mainland_gdf: gpd.GeoDataFrame,
    iso_a2: str,
    n: int = 20,
    min_frac: float = 0.065,
    buffer_m: float = 5_000,
) -> gpd.GeoDataFrame:
    """Select up to `n` most populous mainland cities spaced across the country."""
    sub = cities_df[cities_df["iso_a2"] == iso_a2]
    if sub.empty:
        return gpd.GeoDataFrame(sub, geometry=[], crs="EPSG:4326")

    gdf = gpd.GeoDataFrame(
        sub,
        geometry=gpd.points_from_xy(sub["lon"], sub["lat"]),
        crs="EPSG:4326",
    )

    mainland_m = mainland_gdf.to_crs("EPSG:6933")
    mainland_buf = mainland_m.buffer(buffer_m).to_crs("EPSG:4326").iloc[0]
    inside = gdf[gdf.geometry.within(mainland_buf)].sort_values("population", ascending=False)
    if inside.empty:
        return inside

    minx, miny, maxx, maxy = mainland_m.total_bounds
    min_dist_m = max(25_000, np.hypot(maxx - minx, maxy - miny) * min_frac)

    pts_m = inside.to_crs("EPSG:6933")
    kept_idx, kept_xy = [], []
    for idx, row in pts_m.iterrows():
        x, y = row.geometry.x, row.geometry.y
        if all(np.hypot(x - kx, y - ky) >= min_dist_m for kx, ky in kept_xy):
            kept_idx.append(idx)
            kept_xy.append((x, y))
        if len(kept_idx) == n:
            break

    return inside.loc[kept_idx]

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
    sampler: CruSampler,
    target_year: int = 2025,
    top_n: int = 20,
    out_file: Path | str | None = None,
    seed: int = 42,
    show: bool = True,
) -> pd.DataFrame:
    mainland_gdf, iso_a2 = get_country_mainland(countries, country_name)
    selected = select_mainland_cities(cities_df, mainland_gdf, iso_a2, n=top_n)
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
            weight='bold',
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
    cities = load_cities(DATA_DIR / "cities15000.txt")
    countries = gpd.read_file(DATA_DIR / "countries_10m.shp")
    dec_anom, target_year = load_dec_anomaly(DATA_DIR / "cru_ts4.10.1901.2025.tmp.dat.nc")
    sampler = CruSampler(dec_anom)

    for country in ["Canada", "Portugal", "Germany", "Austria", "Mexico", "People's Republic of China", 'Brazil', 'India', 'Japan', 'Italy', 'Denmark', 'Netherlands', 'Vietnam', 'United Kingdom', 'Ireland', 'New Zealand', 'Australia', 'Nepal', 'Belgium', 'Slovenia', 'Norway', 'France']:
        plot_climate_mistletoe(country, countries, cities, sampler, target_year=target_year)
# %%
