#%%
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # must run before importing pyplot for safe multiprocessing

import cartopy.crs as ccrs
import geopandas as gpd
import matplotlib.cm as mcm
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import city_funcs as cf
import interpolate_cru as interp
#%%
# --- Configuration ---
DATA_DIR = Path("../datasets")
OUT_DIR = Path("frames_parallel")

CITY = "Nuuk"
BAND_WIDTH = 5.0 #2.0      # degrees north/south of city_lat
FRAME_STEP = 1        # 1 = 361 frames (smooth 12 s spin); set to 2 for a quick test
FPS = 30
DPI = 200             # 6x8 in * 200 dpi = 1200x1600 px (even dims for H.264)
INTRO_HOLD_SEC = 1.0  # pause on the starting city
OUTRO_HOLD_SEC = 2.0  # pause once the full circle completes

# Styling
BG_COLOR = "#0b1936"
OCEAN_COLOR = "#071226"
LAND_COLOR = "#1b314b"
BORDER_COLOR = "#315073"
ACCENT_COLOR = "#bde0fe"

# Load 30-year anomaly (set months=(12, 1, 2) for DJF winter, or None for annual)
CLIM_PERIOD = (1996, 2025)
BASE_PERIOD = (1961, 1990)
MONTHS = (12, 1, 2)  # None -> Annual mean; (6, 7, 8) -> JJA winter
SEASON_LABEL = "Winter (DJF)" if MONTHS == (12, 1, 2) else (
    "Winter (JJA)" if MONTHS == (6, 7, 8) else "Annual"
)

# Per-worker state populated once per process
_STATE: dict = {}
#%%
    
def _fmt_lon(lon: float) -> str:
    lon = ((lon + 180) % 360) - 180
    if np.isclose(lon, 0, atol=0.5):
        return "0°"
    if np.isclose(abs(lon), 180, atol=0.5):
        return "180°"
    return f"{abs(lon):.0f}°{'E' if lon > 0 else 'W'}"


def _cursor_color(val: float, cmap, norm):
    """Map land anomalies to the shared colormap; fall back to OCEAN_COLOR over water."""
    return cmap(norm(val)) if np.isfinite(val) else OCEAN_COLOR


def select_bar_cities(
    cities_df: pd.DataFrame,
    city_lat: float,
    city_lon: float,
    band_width: float,
    step_deg: float = 20.0,
    lon_tol: float = 6.0,
    max_chars: int = 10,
) -> pd.DataFrame:
    """Pick the largest city with <= max_chars in the band near every `step_deg` of longitude."""
    band = cities_df[
        cities_df["lat"].between(city_lat - band_width, city_lat + band_width)
        & (cities_df["name"].str.len() <= max_chars)
    ].copy()
    if band.empty:
        return band

    band["east_x"] = (band["lon"] - city_lon) % 360

    picked = []
    for center in np.arange(0, 360, step_deg):
        ang_dist = np.abs(((band["east_x"] - center + 180) % 360) - 180)
        cand = band[ang_dist <= lon_tol]
        if not cand.empty:
            picked.append(cand.sort_values("population", ascending=False).iloc[0])

    if not picked:
        return band.iloc[0:0]

    return (
        pd.DataFrame(picked)
        .drop_duplicates(subset=["name", "lat", "lon"])
        .sort_values("east_x")
        .reset_index(drop=True)
    )


def _init_worker(state: dict) -> None:
    """Load shared read-only arrays once per worker process."""
    global _STATE
    _STATE = state
    _STATE["cmap"] = plt.get_cmap("RdBu_r")
    _STATE["norm"] = mcolors.Normalize(vmin=-state["vmax"], vmax=state["vmax"])
    _STATE["guide_lons"] = np.linspace(-180, 180, 361)


def _render_step(step: int) -> Path:
    """Render one frame rotated `step` degrees east of the anchor city."""
    s = _STATE
    city = s["city"]
    city_lat = s["city_lat"]
    city_lon = s["city_lon"]
    band_width = s["band_width"]
    anom_lons = s["anom_lons"]
    anom_lats = s["anom_lats"]
    anom_vals = s["anom_vals"]
    east_dist = s["east_dist"]
    bar_x = s["bar_x"]
    bar_y = s["bar_y"]
    bar_width = s["bar_width"]
    bar_cities = s["bar_cities"]
    y_lim = s["y_lim"]
    cmap = s["cmap"]
    norm = s["norm"]

    cl = ((city_lon + step + 180) % 360) - 180
    anom_iter = np.where(east_dist[None, :] <= step, anom_vals, np.nan)

    proj = ccrs.Orthographic(central_longitude=cl, central_latitude=city_lat)
    fig = plt.figure(figsize=(6, 8), facecolor=BG_COLOR)

    # Spinning globe
    ax = fig.add_axes([0.06, 0.375, 0.88, 0.525], projection=proj)
    ax.set_global()
    ax.set_facecolor(OCEAN_COLOR)
    ax.spines["geo"].set_edgecolor("#4b6f9c")
    ax.spines["geo"].set_linewidth(1.2)

    ax.add_geometries(
        s["geoms"],
        crs=ccrs.PlateCarree(),
        facecolor=LAND_COLOR,
        edgecolor=BORDER_COLOR,
        linewidth=0.35,
        zorder=2,
    )

    ax.pcolormesh(
        anom_lons,
        anom_lats,
        anom_iter,
        cmap=cmap,
        norm=norm,
        shading="auto",
        transform=ccrs.PlateCarree(),
        zorder=3,
    )

    for lat_edge in (city_lat - band_width, city_lat + band_width):
        ax.plot(
            s["guide_lons"],
            np.full_like(s["guide_lons"], lat_edge),
            color="white",
            alpha=0.30,
            linewidth=0.7,
            linestyle="--",
            transform=ccrs.PlateCarree(),
            zorder=4,
        )

    # Anchor city marker (visible on front hemisphere)
    delta_lon = abs(((city_lon - cl + 180) % 360) - 180)
    if delta_lon < 65:
        ax.scatter(
            city_lon, city_lat,
            s=45, color="white", edgecolors="#d92626", linewidths=1.5,
            transform=ccrs.PlateCarree(), zorder=6,
        )
        ax.text(
            city_lon, city_lat + band_width + 2.2, city,
            color="white", fontsize=9.5, fontweight="bold", ha="center", va="bottom",
            path_effects=[pe.withStroke(linewidth=2.0, foreground=BG_COLOR)],
            transform=ccrs.PlateCarree(), zorder=7,
        )

    # Globe brush head (matches land anomaly; ocean background over water)
    if 0 < step < 360:
        lat_idx = int(np.argmin(np.abs(anom_lats - city_lat)))
        lon_idx = int(np.argmin(np.abs(((anom_lons - cl + 180) % 360) - 180)))
        pt_val = float(anom_vals[lat_idx, lon_idx])
        ax.scatter(
            cl, city_lat,
            s=36,
            color=_cursor_color(pt_val, cmap, norm),
            edgecolors="white",
            linewidths=1.0,
            transform=ccrs.PlateCarree(),
            zorder=6,
        )

    # Colorbar (uses ScalarMappable so frame 0 with all-NaN still renders cleanly)
    cax = fig.add_axes([0.18, 0.315, 0.64, 0.015])
    sm = mcm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="both")
    cb.ax.set_title(r"T$_{2\sf{m}}$ anomaly (°C)", color="white", fontsize=9.5, pad=4)
    cb.ax.tick_params(colors="white", labelsize=8.5, length=3)
    cb.outline.set_edgecolor((1, 1, 1, 0.35))

    # Synced anomaly bar chart
    ax_bar = fig.add_axes([0.11, 0.105, 0.81, 0.160], facecolor=OCEAN_COLOR)
    ax_bar.set_xlim(0, 360)
    ax_bar.set_ylim(-y_lim, y_lim)
    ax_bar.axhline(0, color="white", linewidth=0.8, alpha=0.55, zorder=2)
    ax_bar.grid(axis="y", color="white", alpha=0.12, linewidth=0.6, zorder=1)

    revealed = (bar_x <= step) & np.isfinite(bar_y)
    if revealed.any():
        x_vis = bar_x[revealed]
        y_vis = bar_y[revealed]
        ax_bar.bar(
            x_vis,
            y_vis,
            width=bar_width,
            color=cmap(norm(y_vis)),
            edgecolor="none",
            align="center",
            zorder=3,
        )

    if 0 < step < 360:
        col_val = float(bar_y[np.argmin(np.abs(bar_x - step))])
        ax_bar.axvline(
            step,
            color=_cursor_color(col_val, cmap, norm),
            linewidth=1.1,
            alpha=0.85,
            zorder=4,
        )

    # Reveal city names (lowest 1% of frame, tilted) + dotted leader to 0 °C
    y_text = -y_lim + 0.01 * (2 * y_lim)
    vis_cities = bar_cities[bar_cities["east_x"] <= step]
    if not vis_cities.empty:
        xs = vis_cities["east_x"].to_numpy(dtype=float)
        ax_bar.vlines(
            xs, ymin=y_text, ymax=0.0,
            colors="white", linestyles=":", linewidths=0.75, alpha=0.65, zorder=4,
        )
        ax_bar.scatter(
            xs, np.zeros_like(xs),
            s=9, color="white", edgecolors=OCEAN_COLOR, linewidths=0.4, zorder=5,
        )
        for _, row in vis_cities.iterrows():
            ax_bar.text(
                float(row["east_x"]) + 1.5,
                y_text,
                row["name"],
                rotation=35,
                rotation_mode="anchor",
                ha="left",
                va="bottom",
                fontsize=6.8,
                color="white",
                alpha=0.92,
                clip_on=False,
                path_effects=[pe.withStroke(linewidth=1.8, foreground=OCEAN_COLOR)],
                zorder=6,
            )

    xticks = [0, 90, 180, 270, 360]
    ax_bar.set_xticks(xticks)
    ax_bar.set_xticklabels([_fmt_lon(city_lon + t) for t in xticks], color="white", fontsize=8.5)
    ax_bar.tick_params(axis="y", colors="white", labelsize=8.5, length=3)
    ax_bar.tick_params(axis="x", colors="white", length=3)
    ax_bar.set_ylabel("°C", color="white", fontsize=9, rotation=0, labelpad=10, va="center")

    for spine in ("top", "right"):
        ax_bar.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax_bar.spines[spine].set_color((1, 1, 1, 0.35))
        ax_bar.spines[spine].set_linewidth(0.8)

    # Typography (fixed figure coordinates prevent video jitter)
    lat_hemi = f"{abs(city_lat):.1f}°{'N' if city_lat >= 0 else 'S'}"
    fig.text(
        0.04, 0.965, "The climate parallel",
        ha="left", va="top", fontsize=20, fontweight="bold", color="white",
        path_effects=[pe.withStroke(linewidth=3.0, foreground="#d92626")],
    )
    fig.text(
        0.04, 0.920, f"Following {city}'s latitude ({lat_hemi}) around the globe",
        ha="left", va="top", fontsize=10.5, color=ACCENT_COLOR,
    )
    fig.text(
        0.04, 0.020,
        f"{SEASON_LABEL} {CLIM_PERIOD[0]}–{CLIM_PERIOD[1]} vs. {BASE_PERIOD[0]}–{BASE_PERIOD[1]} (CRU TS v4.10)  •  Band: ±{band_width:g}°",
        ha="left", va="bottom", fontsize=8.5, color="white", alpha=0.8,
    )
    fig.text(
        0.96, 0.020, "Chart: Tiago Silva",
        ha="right", va="bottom", fontsize=8.5, fontweight="bold",
        color=ACCENT_COLOR, alpha=0.65,
    )

    out_file = s["frames_dir"] / f"step_{step:03d}.png"
    fig.savefig(out_file, dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)
    return out_file

def _resolve_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is not None:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise FileNotFoundError(
            "ffmpeg not found. Run `uv add imageio-ffmpeg` or install system ffmpeg."
        ) from exc

def encode_mp4(
    frame_paths: list[Path],
    out_mp4: Path,
    spin_sec: float = 20.0,
    fps: int = 30,
    intro_hold_sec: float = 1.0,
    outro_hold_sec: float = 2.0,
) -> None:
    """Stitch ordered PNG frames into a H.264 MP4 via ffmpeg."""
    ffmpeg_bin = _resolve_ffmpeg()

    concat_file = out_mp4.parent / f"{out_mp4.stem}_concat.txt"
    frame_dur = spin_sec / max(1, len(frame_paths) - 1)

    lines = []
    for i, path in enumerate(frame_paths):
        safe = path.resolve().as_posix().replace("'", "'\\''")
        if i == 0 and intro_hold_sec > 0:
            dur = intro_hold_sec
        elif i == len(frame_paths) - 1 and outro_hold_sec > 0:
            dur = outro_hold_sec
        else:
            dur = frame_dur
        lines.append(f"file '{safe}'\n")
        lines.append(f"duration {dur:.6f}\n")

    last_safe = frame_paths[-1].resolve().as_posix().replace("'", "'\\''")
    lines.append(f"file '{last_safe}'\n")
    concat_file.write_text("".join(lines), encoding="utf-8")

    cmd = [
        ffmpeg_bin, "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-vf", f"fps={fps},pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "18", "-movflags", "+faststart",
        str(out_mp4),
    ]
    try:
        subprocess.run(cmd, check=True)
    finally:
        concat_file.unlink(missing_ok=True)


def build_parallel_video(
    city: str,
    band_width: float = 2.0,
    frame_step: int = 1,
    fps: int = 30,
    max_workers: int | None = None,
) -> Path:
    cities = cf.load_cities(DATA_DIR / "cities15000.txt")
    countries = gpd.read_file(DATA_DIR / "countries_50m.shp")
    clim_anom = interp.load_clim_anomaly(
    DATA_DIR / "cru_ts4.10.1901.2025.tmp.dat.nc",
    clim_start=CLIM_PERIOD[0],
    clim_end=CLIM_PERIOD[1],
    base_start=BASE_PERIOD[0],
    base_end=BASE_PERIOD[1],
    months=MONTHS,
    )

    match = cities[cities["name"] == city].sort_values("population", ascending=False)
    if match.empty:
        raise ValueError(f"City {city!r} not found.")
    city_lat = float(match.iloc[0]["lat"])
    city_lon = float(match.iloc[0]["lon"])

    anom_band = (
        clim_anom.sortby("lat")
        .sel(lat=slice(city_lat - band_width, city_lat + band_width))
        .transpose("lat", "lon")
        .load()
    )

    anom_lons = anom_band["lon"].to_numpy()
    anom_lats = anom_band["lat"].to_numpy()
    anom_vals = anom_band.to_numpy()
    east_dist = (anom_lons - city_lon) % 360

    profile_1d = np.nanmean(anom_vals, axis=0)
    order = np.argsort(east_dist)
    bar_x = east_dist[order]
    bar_y = profile_1d[order]
    bar_width = float(np.median(np.diff(bar_x))) * 1.12

    # 
    vmax = max(1.0, float(np.ceil(np.nanpercentile(np.abs(anom_vals), 98) * 2) / 2))
    max_bar = float(np.nanmax(np.abs(bar_y))) if np.isfinite(bar_y).any() else vmax
    y_lim = max(vmax, float(np.ceil(max_bar * 1.15 * 2) / 2))

    bar_cities = select_bar_cities(
        cities, city_lat, city_lon, band_width, step_deg=20.0, lon_tol=6.0, max_chars=10
    )

    slug = "".join(c if c.isalnum() else "_" for c in city.lower()).strip("_")
    frames_dir = OUT_DIR / f"frames_{slug}"
    frames_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = OUT_DIR / f"climate_parallel_{slug}.mp4"

    state = {
        "city": city,
        "city_lat": city_lat,
        "city_lon": city_lon,
        "band_width": band_width,
        "geoms": list(countries.geometry),
        "anom_lons": anom_lons,
        "anom_lats": anom_lats,
        "anom_vals": anom_vals,
        "east_dist": east_dist,
        "bar_x": bar_x,
        "bar_y": bar_y,
        "bar_width": bar_width,
        "bar_cities": bar_cities[["east_x", "name"]].copy(),
        "vmax": vmax,
        "y_lim": y_lim,
        "frames_dir": frames_dir,
    }

    steps = list(range(0, 361, frame_step))
    if steps[-1] != 360:
        steps.append(360)

    workers = max_workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"Rendering {len(steps)} frames for {city} using {workers} workers...")

    rendered: dict[int, Path] = {}
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(state,)
    ) as pool:
        futures = {pool.submit(_render_step, step): step for step in steps}
        for idx, fut in enumerate(as_completed(futures), start=1):
            step = futures[fut]
            rendered[step] = fut.result()
            if idx % 30 == 0 or idx == len(steps):
                print(f"  [{idx:>3}/{len(steps)}] rendered")

    ordered_paths = [rendered[step] for step in steps]
    print(f"Encoding {out_mp4}...")
    encode_mp4(
        ordered_paths,
        out_mp4,
        fps=fps,
        intro_hold_sec=INTRO_HOLD_SEC,
        outro_hold_sec=OUTRO_HOLD_SEC,
    )
    print(f"Done -> {out_mp4}")
    return out_mp4

if __name__ == "__main__":
    build_parallel_video(
        city=CITY,
        band_width=BAND_WIDTH,
        frame_step=FRAME_STEP,
        fps=FPS,
    )
# %%
