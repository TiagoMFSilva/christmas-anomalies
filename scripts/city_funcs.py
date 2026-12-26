#%%
import csv
from pathlib import Path
from pyproj import CRS
from shapely import union_all
import geopandas as gpd
import numpy as np
import pandas as pd

GEONAMES_COLS = [
    "geonameid", "name", "asciiname", "alternatenames", "lat", "lon",
    "feature_class", "feature_code", "iso_a2", "cc2", "admin1", "admin2",
    "admin3", "admin4", "population", "elevation", "dem", "timezone", "mod_date",
]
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
