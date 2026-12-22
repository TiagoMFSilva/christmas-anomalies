#%%
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

#%%
def _latlon_to_ecef(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Convert lat/lon (degrees) to 3D unit-sphere coordinates."""
    lat_r = np.deg2rad(lat)
    lon_r = np.deg2rad(lon)
    cos_lat = np.cos(lat_r)
    return np.column_stack([
        cos_lat * np.cos(lon_r),
        cos_lat * np.sin(lon_r),
        np.sin(lat_r),
    ])


def build_station_weights(
    ds_grid: xr.Dataset,
    stations: pd.DataFrame,  # columns: ['site', 'lat', 'lon']
    k: int = 4,
    land_mask: np.ndarray | None = None,
) -> dict:
    """Precompute grid indices and IDW weights ONCE for all stations."""
    lat2d = ds_grid["latitude"].values
    lon2d = ds_grid["longitude"].values
    y_dim, x_dim = ds_grid["latitude"].dims

    flat_lat = lat2d.ravel()
    flat_lon = lon2d.ravel()

    # Optional: restrict to land/ice cells (e.g. CARRA lsm > 0.5)
    valid = (land_mask.ravel() > 0.5) if land_mask is not None else np.ones(flat_lat.size, dtype=bool)
    valid_idx = np.flatnonzero(valid)

    tree = cKDTree(_latlon_to_ecef(flat_lat[valid_idx], flat_lon[valid_idx]))
    station_xyz = _latlon_to_ecef(stations["lat"].to_numpy(), stations["lon"].to_numpy())
    dists, nn_pos = tree.query(station_xyz, k=k)

    if k == 1:
        dists = dists[:, None]
        nn_pos = nn_pos[:, None]

    iy, ix = np.unravel_index(valid_idx[nn_pos], lat2d.shape)

    # Inverse-distance weights with safe handling for exact grid matches
    exact = dists == 0
    with np.errstate(divide="ignore"):
        w = np.where(exact, 1.0, 1.0 / dists)
    w = np.where(exact.any(axis=1, keepdims=True), exact.astype(float), w)
    w = w / w.sum(axis=1, keepdims=True)

    sites = stations["site"].to_numpy()
    return {
        "y_dim": y_dim,
        "x_dim": x_dim,
        "iy": xr.DataArray(iy, dims=("site", "neighbor"), coords={"site": sites}),
        "ix": xr.DataArray(ix, dims=("site", "neighbor"), coords={"site": sites}),
        "weights": xr.DataArray(w, dims=("site", "neighbor"), coords={"site": sites}),
    }


def extract_month(ds: xr.Dataset, var: str, grid_weights: dict) -> pd.DataFrame:
    """Extract and interpolate all stations across all timesteps of one CARRA file."""
    da = ds[var].load()
    vals = da.isel({
        grid_weights["y_dim"]: grid_weights["iy"],
        grid_weights["x_dim"]: grid_weights["ix"],
    })

    # Re-normalize weights if any neighbor is NaN (never zero-fill temperatures!)
    w = grid_weights["weights"].where(vals.notnull(), 0.0)
    w_sum = w.sum("neighbor")
    interp = (vals.fillna(0.0) * w).sum("neighbor") / w_sum.where(w_sum > 0)

    time_dim = next(d for d in da.dims if "time" in d)
    df = interp.transpose(time_dim, "site").to_pandas()
    df.index = pd.DatetimeIndex(df.index)
    return df

#%%