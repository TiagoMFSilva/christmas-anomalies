#%%
from functools import lru_cache
from pathlib import Path
import numpy as np
import xarray as xr

LOCAL_DATA_DIR = Path("../datasets") 
CARRA_DIR = Path("/tempdata/ecmwf/CARRA")

SINGLE_LEVEL_VARS = {"r2m", "sp", "vsi", "vsw", "tirf", "titspf"}
ROOT_LEVEL_VARS = {"t2m", "swe"}

DIR_MAP = {
    "t": "temperature",
    "r": "relative_humidity",
    "t2m": "2m_temperature",
    "r2m": "2m_relative_humidity",
    "swe": "snow_depth_water_equivalent",
    "sp": "surface_pressure",
    "vsi": "volumetric_soil_ice",
    "vsw": "volumetric_soil_moisture",
    "tirf": "time_integral_liquid_precip_flux",
    "titspf": "time_integral_solid_precip_flux",
    "ws": "wind_speed",
    "wd": "wind_direction",
    "z": "geopotential",
    "w": "geometric_vertical_velocity",
}


@lru_cache(maxsize=1)
def get_alpha_trig():
    """Reads and caches (cos(alpha), sin(alpha)) for wind rotation."""
    alpha_rad = np.deg2rad(np.genfromtxt(LOCAL_DATA_DIR / "alpha.csv"))
    return np.cos(alpha_rad), np.sin(alpha_rad)


@lru_cache(maxsize=64)
def get_reference_coords(filepath: str):
    """Loads and caches the 1991 latitude/longitude arrays."""
    with xr.open_dataset(filepath) as ds:
        return ds["latitude"].load(), ds["longitude"].load()


def _standardize(ds: xr.Dataset) -> xr.Dataset:
    if "longitude" in ds:
        ds["longitude"] = ((ds["longitude"] + 180) % 360) - 180
    if "valid_time" in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    return ds


def read_carra(varx, year=None, month=None, elevation="", correct_wind=True):
    if varx == "masks":
        return _standardize(xr.open_dataset(LOCAL_DATA_DIR / "CARRA_masks.nc"))

    if year is None or month is None:
        raise ValueError(f"'year' and 'month' are required for {varx!r}")

    yr, mo = int(year), int(month)
    date_str = f"{yr}_{mo:02d}"
    needs_coord_correction = (yr, mo) >= (2022, 7)

    # Determine elevation path only when a non-empty string is passed
    if isinstance(elevation, str) and elevation:
        extra_path = "height_levels/" if elevation.endswith("_m") else "pressure_levels/"
    else:
        elevation = ""
        extra_path = ""

    # Read U and V components
    if varx in {"u", "v", "u10", "v10"}:
        if "10" in varx:
            var1_dir, var2_dir = "10m_u_component_of_wind", "10m_v_component_of_wind"
            var1, var2 = "u10m", "v10m"
            extra_path, elevation = "", ""
        else:
            var1_dir, var2_dir = "u_component_of_wind", "v_component_of_wind"
            var1, var2 = "u", "v"
            extra_path = "pressure_levels/"

        base_path = CARRA_DIR / extra_path
        f1 = base_path / var1_dir / f"{var1}_{date_str}{elevation}.nc"
        f2 = base_path / var2_dir / f"{var2}_{date_str}{elevation}.nc"

        u = xr.open_dataset(f1)[var1.replace("m", "")]
        v = xr.open_dataset(f2)[var2.replace("m", "")]

        if correct_wind:
            cos_a, sin_a = get_alpha_trig()
            u, v = (u * cos_a) + (v * sin_a), (v * cos_a) - (u * sin_a)

        u = u.to_dataset(name="u")
        v = v.to_dataset(name="v")

        if extra_path == "pressure_levels/" and "pressure_level" in u.dims:
            u = u.isel(pressure_level=0)
            v = v.isel(pressure_level=0)

        if needs_coord_correction:
            ref_file = str(base_path / var1_dir / f"{var1}_1991_01{elevation}.nc")
            lat, lon = get_reference_coords(ref_file)
            u["latitude"], u["longitude"] = lat, lon
            v["latitude"], v["longitude"] = lat, lon

        return _standardize(u), _standardize(v)

    # Read Single / Scalar Variables
    if varx not in DIR_MAP:
        raise ValueError(f"Unknown CARRA variable: {varx!r}")

    var_dir = DIR_MAP[varx]
    if varx in SINGLE_LEVEL_VARS:
        extra_path, elevation = "single_levels/", ""
    elif varx in ROOT_LEVEL_VARS:
        extra_path, elevation = "", ""

    folder = CARRA_DIR / extra_path / var_dir
    dataset = xr.open_dataset(folder / f"{varx}_{date_str}{elevation}.nc")

    if extra_path == "pressure_levels/" and "pressure_level" in dataset.dims:
        dataset = dataset.isel(pressure_level=0)

    # Rename ws before attaching coordinates so lat/lon can't be picked by mistake
    if varx == "ws" and varx not in dataset.data_vars:
        candidates = [k for k in dataset.data_vars if k not in {"latitude", "longitude"}]
        if candidates:
            dataset = dataset.rename({candidates[0]: varx})

    if needs_coord_correction:
        ref_file = str(folder / f"{varx}_1991_01{elevation}.nc")
        lat, lon = get_reference_coords(ref_file)
        dataset["latitude"], dataset["longitude"] = lat, lon

    return _standardize(dataset)