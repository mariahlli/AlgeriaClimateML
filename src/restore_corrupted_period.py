"""
Replace the corrupted months (2022-09 .. 2024-02) of algeria_climate_clipped.nc
with authentic ERA5-Land monthly means from the Copernicus Climate Data Store.

Same product as your file: ERA5-Land monthly averaged data (monthly means of
daily means, "stream = moda"), 0.1 deg grid.

Usage:
    pip install "cdsapi>=0.7.2" xarray netcdf4
    python restore_corrupted_period.py                # download + merge
    python restore_corrupted_period.py --skip-download  # merge only (file already downloaded)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ORIGINAL = Path("/Users/maria/Desktop/dataminingproject/data/raw/algeria_climate_clipped.nc")            # your current file
DOWNLOAD = Path("/Users/maria/Desktop/dataminingproject/data/raw/era5land_2022_2024_raw.nc")              # what CDS returns
OUTPUT   = Path("/Users/maria/Desktop/dataminingproject/data/raw/algeria_climate_clipped_fixed.nc")       # corrected file (original is untouched)

WIN_START, WIN_END = "2022-09-01", "2024-02-01"           # corrupted months (monthly timestamps)
FIX_VARS = ["slhf", "ssr", "str", "sshf", "e"]            # the 5 corrupted variables

CDS_VARIABLES = [
    "2m_temperature", "2m_dewpoint_temperature",
    "surface_latent_heat_flux", "surface_net_solar_radiation",
    "surface_net_thermal_radiation", "surface_sensible_heat_flux",
    "runoff", "total_evaporation",
    "10m_u_component_of_wind", "10m_v_component_of_wind",
    "surface_pressure", "total_precipitation",
]


def download():
    import cdsapi
    request = {
        "product_type": "monthly_averaged_reanalysis",    # NOT "..._by_hour_of_day"
        "variable": CDS_VARIABLES,
        "year": ["2022", "2023", "2024"],                 # a few months of margin on both sides
        "month": [f"{m:02d}" for m in range(1, 13)],
        "time": "00:00",
        "area": [38, -9, 18, 12],                         # N, W, S, E = your file's bounding box
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    cdsapi.Client().retrieve("reanalysis-era5-land-monthly-means", request, str(DOWNLOAD))


def load_new():
    new = xr.open_dataset(DOWNLOAD)
    if "valid_time" in new.dims or "valid_time" in new.coords:
        new = new.rename({"valid_time": "time"})
    new = new.drop_vars([v for v in ("expver", "number") if v in new.coords or v in new.variables])
    new["time"] = pd.to_datetime(new["time"].values).to_period("M").to_timestamp()   # first of month
    return new


def main():
    if "--skip-download" not in sys.argv:
        download()

    ds = xr.open_dataset(ORIGINAL).load()
    new = load_new()
    new = new.reindex_like(ds[["t2m"]].isel(time=0, drop=True), method="nearest", tolerance=1e-3)

    # 1) sanity check: outside the window the original and the download must agree
    outside = [t for t in new.time.values
               if t in ds.time.values and not (pd.Timestamp(WIN_START) <= pd.Timestamp(t) <= pd.Timestamp(WIN_END))]
    print(f"Check on {len(outside)} clean months that exist in both files (relative difference, should be ~0):")
    for v in FIX_VARS + ["t2m"]:
        a = ds[v].sel(time=outside); b = new[v].sel(time=outside)
        rel = float(np.nanmax(np.abs(a - b)) / (np.nanmax(np.abs(a)) + 1e-30))
        print(f"  {v:5s} {rel:.2e}")

    # 2) replace the 5 corrupted variables in the window, keep the original land mask
    win = pd.date_range(WIN_START, WIN_END, freq="MS")
    mask = ds["t2m"].isel(time=0).notnull()
    for v in FIX_VARS:
        fixed = new[v].sel(time=win).where(mask)
        ds[v].loc[dict(time=win)] = fixed.values

    # 3) check: the window should now look normal (ratio to the same calendar month elsewhere ~ 1)
    w = np.cos(np.deg2rad(ds.latitude))
    am = ds[FIX_VARS].weighted(w).mean(["latitude", "longitude"]).to_dataframe()[FIX_VARS]
    am.index = pd.to_datetime(am.index)
    ref = am[(am.index < WIN_START) | (am.index > pd.Timestamp(WIN_END) + pd.offsets.MonthEnd(0))]
    ratio = am.loc[win].div(ref.groupby(ref.index.month).median().reindex(win.month).to_numpy())
    print("\nMean ratio to normal inside the window (was ~0.5 before):")
    print(ratio.mean().round(2).to_string())

    ds.to_netcdf(OUTPUT)
    print(f"\nSaved {OUTPUT}")


if __name__ == "__main__":
    main()
