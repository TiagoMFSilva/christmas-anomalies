# 🎄 The climate mistletoe

Generate holiday-themed climate postcards for any country in the world. Each card maps **December 2025 2-m air temperature anomalies** (relative to the **1991–2020** baseline) from **CRU TS v4.10** across a country's major cities: red ornaments for warmer-than-normal conditions, blue for cooler.

<p align="center">
  <img src="scripts/figures/climate_mistletoe_canada.png" width="30%" alt="Canada Climate Mistletoe" />
  <img src="scripts/figures/climate_mistletoe_portugal.png" width="30%" alt="Portugal Climate Mistletoe" />
  <img src="scripts/figures/climate_mistletoe_germany.png" width="30%" alt="Germany Climate Mistletoe" />
</p>

---

## ✨ Features

* **Works for any country:** Automatically centers a `LambertAzimuthalEqualArea` projection and aspect-ratio-matched framing on the target country.
* **Smart island-hopping polygon filter:** Keeps major archipelagos and nearby coastal islands (e.g., Canada's Arctic Archipelago, Japan's main islands, New Zealand, Denmark) while dropping distant overseas territories that would distort the frame.
* **Well-spaced city selection:** Picks up to the top 20 most populous cities inside the country with an adaptive minimum-distance filter so metro suburbs don't stack on top of each other, with automatic spatial fallback when ISO-2 codes are missing (`-99` entries).
* **Coastal-safe CRU interpolation:** Bilinearly interpolates the 0.5° CRU TS v4.10 land grid onto city coordinates and falls back to the nearest valid land cell via a spherical `cKDTree` for coastal or island cities.
* **Dynamic diverging legend:** Automatically adjusts bubble scaling and legend levels to match each country's warm and cool anomaly range.

---

## 🛠️ Installation

Using **conda / mamba** is recommended because `cartopy`, `geopandas`, and `shapely` rely on compiled geospatial libraries (GEOS, PROJ):

```bash
conda create -n climate-mistletoe python=3.11
conda activate climate-mistletoe
conda install -c conda-forge numpy pandas xarray netcdf4 scipy geopandas "shapely>=2.0" pyproj cartopy matplotlib pillow
```

Or with `pip` (Python ≥ 3.10):

```bash
pip install numpy pandas xarray netCDF4 scipy geopandas "shapely>=2.0" pyproj cartopy matplotlib pillow
```

---

## 📦 Data Setup

All datasets are free and offline. Create a `datasets/` folder (matching `DATA_DIR` in the script) and place the following three files inside:

```text
.
├── climate_mistletoe.py
├── datasets/
│   ├── cru_ts4.10.1901.2025.tmp.dat.nc
│   ├── cities15000.txt
│   └── countries_10m.shp   (+ .dbf, .prj, .shx)
└── output/
```

### 1. CRU TS v4.10 Monthly Temperature (`tmp`)
Download and decompress the global 0.5° land temperature NetCDF from the Climatic Research Unit (UEA):

```bash
mkdir -p datasets && cd datasets
wget [https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/cruts.2604091129.v4.10/tmp/cru_ts4.10.1901.2025.tmp.dat.nc.gz](https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/cruts.2604091129.v4.10/tmp/cru_ts4.10.1901.2025.tmp.dat.nc.gz)
gunzip cru_ts4.10.1901.2025.tmp.dat.nc.gz
```

*(Note: CRU TS covers all global land areas except Antarctica.)*

### 2. GeoNames Populated Places (`cities15000.txt`)
Contains all cities worldwide with population > 15,000 plus capitals:

```bash
wget [https://download.geonames.org/export/dump/cities15000.zip](https://download.geonames.org/export/dump/cities15000.zip)
unzip cities15000.zip
```

### 3. Natural Earth 10m Countries
Download the **Admin 0 – Countries (1:10m)** shapefile from [Natural Earth](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/), unzip it into `datasets/`, and either rename the files to `countries_10m.*` or update the shapefile filename in `climate_mistletoe.py` (default Natural Earth filename: `ne_10m_admin_0_countries.shp`).

---

## 🚀 Usage

### Generate Postcards

Edit the country list at the bottom of `climate_mistletoe.py` (matching Natural Earth's `NAME_EN` field) and run:

```bash
python climate_mistletoe.py
```

Or call `plot_climate_mistletoe` from a notebook or script:

```python
from pathlib import Path
import geopandas as gpd
from climate_mistletoe import (
    CruSampler,
    load_cities,
    load_dec_anomaly,
    plot_climate_mistletoe,
)

DATA_DIR = Path("datasets")

cities = load_cities(DATA_DIR / "cities15000.txt")
countries = gpd.read_file(DATA_DIR / "countries_10m.shp")
dec_anom, target_year = load_dec_anomaly(DATA_DIR / "cru_ts4.10.1901.2025.tmp.dat.nc")
sampler = CruSampler(dec_anom)

for country in ["Canada", "Portugal", "Germany", "Japan", "Norway", "Brazil"]:
    plot_climate_mistletoe(
        country,
        countries,
        cities,
        sampler,
        target_year=target_year,
        show=False,  # closes each figure after saving (recommended for batches)
    )
```

### Bundle Postcards into a LinkedIn Carousel PDF

```python
from pathlib import Path
from PIL import Image

imgs = [Image.open(p).convert("RGB") for p in sorted(Path("output").glob("*.png"))]
imgs[0].save("climate_mistletoe_postcards.pdf", save_all=True, append_images=imgs[1:])
```

### Key Parameters You Can Tweak

| Parameter | Where | Default | What it controls |
| :--- | :--- | :--- | :--- |
| `top_n` | `plot_climate_mistletoe` | `20` | Maximum number of city ornaments per country |
| `min_frac` | `select_mainland_cities` | `0.065` | Minimum city spacing as a fraction of country diagonal |
| `max_gap_km` | `get_country_mainland` | `250.0` | Maximum water gap to keep chained major islands (increase e.g. to `650` for Malaysia) |
| `min_area_frac` | `get_country_mainland` | `0.002` | Minimum island size (relative to largest polygon) eligible to chain further islands |
| `seed` | `plot_climate_mistletoe` | `42` | Random seed for reproducible background snow placement |

---

## ⚠️ A Note on Interpretation

A single December anomaly reflects **weather and regional atmospheric circulation**, not a long-term climate trend on its own. These postcards are meant as a visual, place-based way to explore recent seasonal variability against the standard WMO **1991–2020** climate normal.

---

## 📚 Data Sources & Attribution

* **CRU TS v4.10:** Climatic Research Unit, University of East Anglia (ODbL).
  > Harris, I., Osborn, T. J., Jones, P., & Lister, D. (2020). Version 4 of the CRU TS monthly high-resolution gridded multivariate climate dataset. *Scientific Data*, 7(1), 109. https://doi.org/10.1038/s41597-020-0453-3
* **Natural Earth:** 1:10m Cultural Vectors (Public Domain). https://www.naturalearthdata.com/
* **GeoNames:** `cities15000` geographical database (CC BY 4.0). https://www.geonames.org/

---

## 🤝 Share Your Postcard

Made a card for your home country, region, or local station network? Share it with **#ClimateMistletoe** or open a PR to add support for custom regions, Southern Hemisphere winter (JJA), or alternative reanalyses (ERA5, CARRA).

## 📄 License

This code is released under the [MIT License](LICENSE). Please retain the upstream attributions above when sharing figures generated from CRU TS, Natural Earth, and GeoNames data.