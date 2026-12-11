"""
Multi-Source Real Meteorological & Land-Surface Data Ingestion Engine.
Fetches real daily ECMWF ERA5 / ERA5-Land reanalysis and live 7-day forecasts
via Open-Meteo APIs (including independent ERA5 reference ET0 and soil thermal/moisture states).
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

from hydra.config import (
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    RAW_DATA_DIR,
    RESERVOIRS,
    ReservoirProfile,
)

logger = logging.getLogger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"

DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
    "wind_speed_10m_mean",
    "shortwave_radiation_sum",
    "precipitation_sum",
    "surface_pressure_mean",
    "et0_fao_evapotranspiration",
    "vapour_pressure_deficit_max",
]

FORECAST_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
    "shortwave_radiation_sum",
    "precipitation_sum",
    "surface_pressure_mean",
    "et0_fao_evapotranspiration",
    "vapour_pressure_deficit_max",
]


def _parse_openmeteo_daily(data: dict) -> pd.DataFrame:
    if "daily" not in data:
        raise ValueError("Open-Meteo response missing 'daily' payload.")

    df = pd.DataFrame(data["daily"])
    units = data.get("daily_units", {})

    rename_map = {
        "time": "date",
        "temperature_2m_max": "temp_max_c",
        "temperature_2m_min": "temp_min_c",
        "temperature_2m_mean": "temp_mean_c",
        "relative_humidity_2m_mean": "humidity_pct",
        "wind_speed_10m_max": "wind_10m_max_ms",
        "wind_speed_10m_mean": "wind_10m_mean_ms",
        "shortwave_radiation_sum": "solar_rad_mj",
        "precipitation_sum": "precip_mm",
        "surface_pressure_mean": "pressure_hpa",
        "et0_fao_evapotranspiration": "era5_et0_mm",
        "vapour_pressure_deficit_max": "vpd_max_kpa",
    }
    df.rename(columns=rename_map, inplace=True)
    df["date"] = pd.to_datetime(df["date"])

    # Convert wind speeds from km/h to m/s if needed
    for raw_col, col in [
        ("wind_speed_10m_max", "wind_10m_max_ms"),
        ("wind_speed_10m_mean", "wind_10m_mean_ms"),
    ]:
        if col in df.columns:
            unit = str(units.get(raw_col, "km/h")).lower()
            if "km/h" in unit:
                df[col] = df[col] / 3.6

    if "wind_10m_mean_ms" not in df.columns or df["wind_10m_mean_ms"].isnull().all():
        df["wind_10m_mean_ms"] = df["wind_10m_max_ms"] * 0.68

    # FAO-56 logarithmic wind height conversion from 10m to 2m: u2 = u10 * 0.748
    df["wind_2m_ms"] = (df["wind_10m_mean_ms"] * 0.748).clip(lower=0.2).round(3)
    df["wind_10m_ms"] = df["wind_10m_mean_ms"].clip(lower=0.25).round(3)

    # Clean missing values via time interpolation + ffill/bfill
    num_cols = [c for c in df.columns if c != "date"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[num_cols] = df[num_cols].interpolate(method="linear", limit_direction="both").ffill().bfill()

    # Cyclical calendar features (strictly exogenous, zero leakage)
    doy = df["date"].dt.dayofyear.values
    df["doy"] = doy
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25).round(5)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25).round(5)

    return df


def fetch_historical_weather(
    profile: ReservoirProfile,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetches real 10-year daily ERA5 reanalysis for a reservoir profile."""
    cache_path = RAW_DATA_DIR / f"{profile.key}_era5_{start_date}_{end_date}.csv"
    if use_cache and cache_path.exists():
        df = pd.read_csv(cache_path, parse_dates=["date"])
        if len(df) > 365:
            return df

    params = {
        "latitude": profile.lat,
        "longitude": profile.lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": DAILY_VARS,
        "timezone": "auto",
    }
    last_err: Optional[Exception] = None
    for attempt in range(6):
        try:
            resp = requests.get(ARCHIVE_URL, params=params, timeout=45)
            if resp.status_code == 429:
                wait_s = 15 * (attempt + 1)
                print(f"  [Rate limit 429] Waiting {wait_s}s before retry...")
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            df = _parse_openmeteo_daily(resp.json())
            df["reservoir_key"] = profile.key
            df.to_csv(cache_path, index=False)
            logger.info("Saved %d ERA5 records for %s to %s", len(df), profile.name, cache_path)
            return df
        except Exception as exc:
            last_err = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch ERA5 data for {profile.name}: {last_err}")


def fetch_live_forecast(
    lat: float,
    lon: float,
    days: int = 7,
) -> pd.DataFrame:
    """Fetches live N-day forecast from Open-Meteo for real-time Digital Twin inference."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "forecast_days": days,
        "daily": FORECAST_DAILY_VARS,
        "timezone": "auto",
    }
    resp = requests.get(FORECAST_URL, params=params, timeout=20)
    resp.raise_for_status()
    return _parse_openmeteo_daily(resp.json())


def fetch_elevation(lat: float, lon: float, default_elev: float = 300.0) -> float:
    """Fetches terrain elevation (m ASL) for arbitrary coordinates via Open-Meteo Elevation API."""
    try:
        resp = requests.get(
            ELEVATION_URL,
            params={"latitude": round(lat, 4), "longitude": round(lon, 4)},
            timeout=10,
        )
        resp.raise_for_status()
        elev_list = resp.json().get("elevation")
        if elev_list and elev_list[0] is not None:
            return float(elev_list[0])
    except Exception as exc:
        logger.warning("Elevation lookup failed for (%.4f, %.4f): %s", lat, lon, exc)
    return float(default_elev)


def fetch_weather_by_coords(
    lat: float,
    lon: float,
    start_date: str = "2020-01-01",
    end_date: str = DEFAULT_END_DATE,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetches daily ERA5 reanalysis from Open-Meteo for any arbitrary (lat, lon) coordinate."""
    coord_key = f"custom_{lat:.3f}_{lon:.3f}".replace("-", "m")
    cache_path = RAW_DATA_DIR / f"{coord_key}_era5_{start_date}_{end_date}.csv"
    if use_cache and cache_path.exists():
        df = pd.read_csv(cache_path, parse_dates=["date"])
        if len(df) > 180:
            return df

    params = {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "start_date": start_date,
        "end_date": end_date,
        "daily": DAILY_VARS,
        "timezone": "auto",
    }
    last_err: Optional[Exception] = None
    for attempt in range(4):
        try:
            resp = requests.get(ARCHIVE_URL, params=params, timeout=45)
            if resp.status_code == 429:
                wait_s = 10 * (attempt + 1)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            df = _parse_openmeteo_daily(resp.json())
            df["reservoir_key"] = coord_key
            df.to_csv(cache_path, index=False)
            return df
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch ERA5 data for ({lat:.4f}, {lon:.4f}): {last_err}")


def fetch_all_reservoirs(
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    use_cache: bool = True,
) -> dict[str, pd.DataFrame]:
    """Downloads and caches 10-year ERA5 datasets for all 4 climatic benchmark reservoirs."""
    datasets: dict[str, pd.DataFrame] = {}
    for key, profile in RESERVOIRS.items():
        print(f"[Ingestion] Fetching ERA5 reanalysis ({start_date} -> {end_date}) for {profile.name} ({profile.climate_zone})...")
        cache_path = RAW_DATA_DIR / f"{profile.key}_era5_{start_date}_{end_date}.csv"
        need_sleep = not (use_cache and cache_path.exists())
        df = fetch_historical_weather(profile, start_date=start_date, end_date=end_date, use_cache=use_cache)
        datasets[key] = df
        yrs = max(1.0, len(df) / 365.25)
        print(f"  -> Loaded {len(df)} daily rows ({yrs:.1f} yrs) | Mean T={df['temp_mean_c'].mean():.1f}C | Mean ERA5 ET0={df['era5_et0_mm'].mean():.2f} mm/day | Annual Rain={df['precip_mm'].sum()/yrs:.0f} mm/yr")
        if need_sleep:
            time.sleep(2.5)
    return datasets


if __name__ == "__main__":
    fetch_all_reservoirs()
