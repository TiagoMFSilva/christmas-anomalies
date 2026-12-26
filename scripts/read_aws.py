#%%
from pathlib import Path
import pandas as pd
import scripts.interpolation_promice as interp
import read_data as rd
#%%

data_dir = Path("../datasets")
out_path = Path("../datasets/carra_t2m_daily.parquet")
out_path.parent.mkdir(parents=True, exist_ok=True)  # fail fast if path is unwritable

meta_df = pd.read_csv(data_dir / "AWS_sites_metadata.csv")

# Set your station ID column as index so Parquet columns have real station names
# e.g. meta_df = meta_df.set_index("stid")
col_map = {
    "site_id": "site",
    "latitude_last_valid": "lat",
    "longitude_last_valid": "lon",
    "altitude_last_valid": "z",
}
stations_df = (
    meta_df[list(col_map)]
    .rename(columns=col_map)
    .dropna(subset=["lat", "lon"])
)

stations_df.to_parquet(data_dir / "slim_stations.parquet", index=False)
#%%
# Build weights once from the static CARRA mask/grid file
with rd.read_carra("masks") as omask:
    lsm = omask["lsm"].squeeze().values  # add `> 0.5` if build_station_weights expects bool
    grid_weights = interp.build_station_weights(
        omask, stations_df, k=4, land_mask=lsm
    )

#%%
# Read each monthly file once for all stations
monthly_frames = []
missing_months = []

for yr in range(1991, 2026):
    for mt in range(1, 13):
        print(f"Reading {yr}-{mt:02d}...")
        try:
            with rd.read_carra("t2m", yr, mt) as ds:
                monthly_frames.append(interp.extract_month(ds, "t2m", grid_weights))
        except FileNotFoundError:
            missing_months.append(f"{yr}-{mt:02d}")
#%%
if missing_months:
    print(f"Skipped {len(missing_months)} missing months: {missing_months[:5]}...")

# Single concatenation -> deduplicated wide DataFrame -> daily mean
t2m_all = pd.concat(monthly_frames).sort_index()
t2m_all = t2m_all[~t2m_all.index.duplicated(keep="first")]

t2m_daily = t2m_all.resample("D").mean()
t2m_daily.columns = t2m_daily.columns.astype(str)  # Parquet requires string column names

# %%
t2m_daily.to_parquet(out_path)
# %%
