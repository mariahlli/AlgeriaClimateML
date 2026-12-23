"""
Download ERA5-Land hourly accumulated data (00:00 UTC = daily total of previous day),
compute monthly means of daily means, and replace the corrupted period
(2022-09 .. 2024-02) in algeria_climate_clipped.nc.

Usage:
    pip install "cdsapi>=0.7.7" xarray netcdf4
    python src/restore_from_hourly.py                  # download + aggregate + merge
    python src/restore_from_hourly.py --skip-download  # aggregate + merge only
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_DIR / "data" / "raw"
DATA_PROCESSED = PROJECT_DIR / "data" / "processed"
ORIGINAL = DATA_PROCESSED / "algeria_climate_clipped.nc"
if not ORIGINAL.exists():
    ORIGINAL = DATA_RAW / "algeria_climate_clipped.nc"
if not ORIGINAL.exists():
    raise FileNotFoundError(
        f"Clipped monthly dataset not found at {DATA_PROCESSED} or {DATA_RAW}; "
        "run src/download_data.py and src/clip_to_algeria.py first."
    )
RAW_DIR = DATA_RAW / "era5land_hourly_00"
LEGACY_RAW_DIR = PROJECT_DIR / "era5land_hourly_00"
OUTPUT = DATA_RAW / "algeria_climate_clipped_fixed.nc"

WIN_START, WIN_END = "2022-09-01", "2024-02-01"
# All 7 accumulated variables in your file (t2m, d2m, u10, v10, sp are instantaneous and clean)
FIX_VARS = ["slhf", "ssr", "str", "sshf", "e", "ro", "tp"]

CDS_VARIABLES = [
    "surface_latent_heat_flux",
    "surface_net_solar_radiation",
    "surface_net_thermal_radiation",
    "surface_sensible_heat_flux",
    "total_evaporation",
    "runoff",
    "total_precipitation",
]

# Includes clean margin months (2022-08 and 2024-03) for verification,
# plus 2024-04-01 00:00 which holds the daily accumulation for 2024-03-31.
CHUNKS = [
    ("2022", ["08", "09", "10", "11", "12"], [f"{d:02d}" for d in range(1, 32)]),
    ("2023", ["01", "02", "03", "04", "05", "06"], [f"{d:02d}" for d in range(1, 32)]),
    ("2023", ["07", "08", "09", "10", "11", "12"], [f"{d:02d}" for d in range(1, 32)]),
    ("2024", ["01", "02", "03"], [f"{d:02d}" for d in range(1, 32)]),
    ("2024", ["04"], ["01"]),
]


def download_chunks():
    import cdsapi

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()

    for idx, (year, months, days) in enumerate(CHUNKS, 1):
        out_file = RAW_DIR / f"era5land_00_{year}_{months[0]}_{months[-1]}.nc"
        if out_file.exists() or (LEGACY_RAW_DIR / out_file.name).exists():
            print(f"[{idx}/{len(CHUNKS)}] Already exists, skipping: {out_file.name}")
            continue

        print(f"[{idx}/{len(CHUNKS)}] Downloading {year} months {months[0]}..{months[-1]} (00:00 UTC)...")
        request = {
            "variable": CDS_VARIABLES,
            "year": year,
            "month": months,
            "day": days,
            "time": ["00:00"],
            "area": [38, -9, 18, 12],  # N, W, S, E
            "data_format": "netcdf",
            "download_format": "unarchived",
        }
        client.retrieve("reanalysis-era5-land", request, str(out_file))


def open_chunk(path: Path) -> xr.Dataset:
    # Handle the case where CDS returns a zip archive even when unarchived is requested
    if zipfile.is_zipfile(path):
        extract_dir = RAW_DIR / path.stem
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as zf:
            zf.extractall(extract_dir)
        nc_files = sorted(extract_dir.glob("*.nc"))
        ds = xr.merge([xr.open_dataset(f).load() for f in nc_files])
    else:
        ds = xr.open_dataset(path).load()

    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    drop = [v for v in ("expver", "number", "step", "surface") if v in ds.coords or v in ds.variables]
    return ds.drop_vars(drop)


def build_monthly_from_hourly() -> xr.Dataset:
    files_by_name = {
        path.name: path
        for folder in (LEGACY_RAW_DIR, RAW_DIR)
        for path in folder.glob("era5land_00_*.nc")
    }
    files = [files_by_name[name] for name in sorted(files_by_name)]
    if not files:
        raise FileNotFoundError(f"No downloaded files found in {RAW_DIR}/")

    daily = xr.concat([open_chunk(f) for f in files], dim="time").sortby("time")

    # ERA5-Land 00:00 UTC holds the 24h accumulation of the PREVIOUS day -> shift back 1 day
    daily["time"] = pd.to_datetime(daily["time"].values) - pd.Timedelta(days=1)

    # Keep only complete months (2022-08 through 2024-03)
    daily = daily.sel(time=slice("2022-08-01", "2024-03-31"))

    # Verify every month has all of its calendar days (including 29 days for Feb 2024)
    counts = pd.Series(pd.to_datetime(daily["time"].values)).dt.to_period("M").value_counts().sort_index()
    for period, n_days in counts.items():
        if n_days != period.days_in_month:
            raise ValueError(f"Incomplete month {period}: got {n_days} days, expected {period.days_in_month}")

    # Monthly mean of daily accumulations (matches ERA5-Land stream='moda')
    monthly = daily[FIX_VARS].resample(time="MS").mean()
    return monthly


def main():
    if "--skip-download" not in sys.argv:
        download_chunks()

    ds = xr.open_dataset(ORIGINAL).load()
    monthly = build_monthly_from_hourly()

    # Align lat/lon grid with original file
    monthly = monthly.reindex(
        latitude=ds.latitude,
        longitude=ds.longitude,
        method="nearest",
        tolerance=1e-3,
    )

    # 1) Sanity check on clean margin months (2022-08 and 2024-03)
    outside = [
        t for t in monthly.time.values
        if t in ds.time.values
        and not (pd.Timestamp(WIN_START) <= pd.Timestamp(t) <= pd.Timestamp(WIN_END))
    ]
    print(f"\nSanity check on {len(outside)} clean margin months (should be ~0):")
    for v in FIX_VARS:
        a = ds[v].sel(time=outside)
        b = monthly[v].sel(time=outside)
        rel = float(np.nanmax(np.abs(a - b)) / (np.nanmax(np.abs(a)) + 1e-30))
        print(f"  {v:5s} {rel:.2e}")

    # 2) Patch 2022-09 .. 2024-02 while preserving the original Algeria land mask
    win = pd.date_range(WIN_START, WIN_END, freq="MS")
    mask = ds["t2m"].isel(time=0).notnull()
    for v in FIX_VARS:
        fixed = monthly[v].sel(time=win).where(mask)
        ds[v].loc[dict(time=win)] = fixed.values.astype(ds[v].dtype)

    # 3) Verify climatological ratio inside the patched window is back to ~1.0
    w = np.cos(np.deg2rad(ds.latitude))
    am = ds[FIX_VARS].weighted(w).mean(["latitude", "longitude"]).to_dataframe()[FIX_VARS]
    am.index = pd.to_datetime(am.index)
    ref = am[(am.index < WIN_START) | (am.index > pd.Timestamp(WIN_END) + pd.offsets.MonthEnd(0))]
    ratio = am.loc[win].div(ref.groupby(ref.index.month).median().reindex(win.month).to_numpy())
    print("\nMean ratio to normal inside 2022-09..2024-02 (should be ~1.0):")
    print(ratio.mean().round(2).to_string())

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(OUTPUT)
    print(f"\nSaved {OUTPUT}")


if __name__ == "__main__":
    main()