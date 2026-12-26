#%%
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import xarray as xr
#%%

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
