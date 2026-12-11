"""
Custom Location Reservoir Feasibility & Hydro-Climatic Suitability Engine.

Constructs a hypothetical ReservoirProfile for any arbitrary (lat, lon) coordinate,
runs the coupled 1D thermal-lag + H-A-V bathymetry + Darcy-Boussinesq aquifer
simulation on real Open-Meteo ERA5 weather, and scores reservoir viability.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from hydra.config import ReservoirProfile
from hydra.physics.aquifer_coupling import run_coupled_hydrology_simulation


@dataclass(frozen=True)
class GeologyPreset:
    key: str
    label: str
    aquifer_k_mday: float
    aquifer_sy: float
    runoff_coeff: float
    description: str


GEOLOGY_PRESETS: dict[str, GeologyPreset] = {
    "basalt": GeologyPreset(
        key="basalt",
        label="Weathered Basalt (Deccan-type)",
        aquifer_k_mday=4.2,
        aquifer_sy=0.06,
        runoff_coeff=0.35,
        description="Moderate permeability & runoff; typical of semi-arid volcanic plateaus.",
    ),
    "clay_shale": GeologyPreset(
        key="clay_shale",
        label="Clay / Low-Permeability Shale",
        aquifer_k_mday=0.9,
        aquifer_sy=0.03,
        runoff_coeff=0.48,
        description="Low subsurface seepage loss & high surface runoff; ideal bed sealing.",
    ),
    "granite": GeologyPreset(
        key="granite",
        label="Fractured Granite / Gneiss",
        aquifer_k_mday=5.5,
        aquifer_sy=0.07,
        runoff_coeff=0.28,
        description="Moderate-high fracture seepage; common in peninsular shield basins.",
    ),
    "alluvial": GeologyPreset(
        key="alluvial",
        label="Alluvial Sand & Loam",
        aquifer_k_mday=9.5,
        aquifer_sy=0.14,
        runoff_coeff=0.18,
        description="High seepage & infiltration; strong aquifer recharge but higher storage loss.",
    ),
}


def build_custom_profile(
    lat: float,
    lon: float,
    elevation_m: float,
    capacity_mcm: float = 120.0,
    max_area_km2: float = 18.0,
    catchment_area_km2: float = 600.0,
    dam_height_m: float = 24.0,
    geology_key: str = "basalt",
    daily_demand_mcm: float = 0.45,
) -> ReservoirProfile:
    """Builds a synthetic ReservoirProfile anchored at the picked coordinates and elevation."""
    geo = GEOLOGY_PRESETS.get(geology_key, GEOLOGY_PRESETS["basalt"])
    base_elev = float(elevation_m)
    dead_level = base_elev + max(2.0, dam_height_m * 0.20)
    frl_level = base_elev + dam_height_m
    ground_elev = frl_level + 2.5
    # Approximate wetted perimeter from circular/elongated basin geometry
    bank_length_km = round(float(2.4 * np.sqrt(np.pi * max(max_area_km2, 1.0))), 2)

    return ReservoirProfile(
        key=f"custom_{lat:.3f}_{lon:.3f}".replace("-", "m"),
        name=f"Custom Site ({lat:.3f}°, {lon:.3f}°)",
        region="User-Selected Location",
        climate_zone="On-Demand ERA5 Site",
        lat=round(float(lat), 4),
        lon=round(float(lon), 4),
        elevation_m=round(base_elev, 1),
        dead_level_m=round(dead_level, 1),
        frl_m=round(frl_level, 1),
        max_capacity_mcm=float(capacity_mcm),
        max_area_km2=float(max_area_km2),
        shape_exponent_p=2.35,
        catchment_area_km2=float(catchment_area_km2),
        runoff_coeff=geo.runoff_coeff,
        aquifer_k_mday=geo.aquifer_k_mday,
        aquifer_sy=geo.aquifer_sy,
        bank_length_km=bank_length_km,
        aquifer_dist_m=380.0,
        ground_elev_m=round(ground_elev, 1),
        daily_demand_mcm=float(daily_demand_mcm),
        annual_pumping_m=0.0045,
    )


def evaluate_reservoir_suitability(
    raw_weather_df: pd.DataFrame,
    profile: ReservoirProfile,
) -> tuple[pd.DataFrame, dict]:
    """
    Runs coupled hydrology simulation for a custom location and computes a
    0-100 hydro-climatic & water-balance reservoir suitability assessment.
    """
    sim_df = run_coupled_hydrology_simulation(raw_weather_df, profile, initial_fill_ratio=0.65)
    years = max(len(sim_df) / 365.25, 0.5)

    annual_precip_mm = float(sim_df["precip_mm"].sum() / years)
    mean_evap_mm_day = float(sim_df["evap_lake_mm"].mean())
    annual_evap_mm = mean_evap_mm_day * 365.25
    net_p_minus_e_mm = annual_precip_mm - annual_evap_mm

    annual_inflow_mcm = float(sim_df["inflow_mcm"].sum() / years)
    annual_evap_loss_mcm = float(sim_df["evap_vol_mcm"].sum() / years)
    annual_seep_loss_mcm = float(np.maximum(sim_df["seep_vol_mcm"], 0.0).sum() / years)

    inflow_to_cap_ratio = annual_inflow_mcm / max(profile.max_capacity_mcm, 1e-6)
    evap_loss_pct_cap = (annual_evap_loss_mcm / max(profile.max_capacity_mcm, 1e-6)) * 100.0
    seep_loss_pct_cap = (annual_seep_loss_mcm / max(profile.max_capacity_mcm, 1e-6)) * 100.0
    reliability_pct = float((sim_df["storage_pct"] > 20.0).mean() * 100.0)

    # Sub-scores (0-100 each)
    # 1. Inflow adequacy: can catchment fill the reservoir at least ~1.2x/yr?
    inflow_score = float(np.clip(inflow_to_cap_ratio / 1.5 * 100.0, 0.0, 100.0))
    # 2. Storage reliability across dry seasons
    reliability_score = float(np.clip(reliability_pct, 0.0, 100.0))
    # 3. Evaporative efficiency (penalize if >45% of capacity evaporates annually)
    evap_eff_score = float(np.clip(100.0 - evap_loss_pct_cap * 1.6, 0.0, 100.0))
    # 4. Seepage retention (penalize high subsurface leakage)
    seep_eff_score = float(np.clip(100.0 - seep_loss_pct_cap * 3.0, 0.0, 100.0))

    overall_score = round(
        0.35 * inflow_score + 0.30 * reliability_score + 0.20 * evap_eff_score + 0.15 * seep_eff_score,
        1,
    )

    if overall_score >= 75:
        verdict = "Highly Suitable"
        verdict_color = "#059669"
    elif overall_score >= 55:
        verdict = "Moderately Suitable"
        verdict_color = "#0284c7"
    elif overall_score >= 35:
        verdict = "Marginal (High Loss / Low Inflow)"
        verdict_color = "#d97706"
    else:
        verdict = "Unsuitable (Severe Deficit / Arid)"
        verdict_color = "#dc2626"

    notes = []
    if inflow_to_cap_ratio < 0.7:
        notes.append("Catchment inflow is low relative to target capacity; consider a smaller dam or larger catchment.")
    else:
        notes.append(f"Catchment yields ~{inflow_to_cap_ratio:.1f}x gross capacity per year.")

    if evap_loss_pct_cap > 30.0:
        notes.append(f"High open-water evaporation ({evap_loss_pct_cap:.1f}% of capacity/yr); deeper basin geometry recommended.")
    else:
        notes.append(f"Evaporative loss is manageable ({evap_loss_pct_cap:.1f}% of capacity/yr).")

    if seep_loss_pct_cap > 12.0:
        notes.append(f"Significant aquifer seepage ({seep_loss_pct_cap:.1f}% of capacity/yr) due to permeable geology.")

    metrics = {
        "suitability_score": overall_score,
        "verdict": verdict,
        "verdict_color": verdict_color,
        "annual_precip_mm": round(annual_precip_mm, 1),
        "mean_temp_c": round(float(sim_df["temp_mean_c"].mean()), 1),
        "mean_evap_mm_day": round(mean_evap_mm_day, 2),
        "annual_evap_mm": round(annual_evap_mm, 1),
        "net_p_minus_e_mm": round(net_p_minus_e_mm, 1),
        "annual_inflow_mcm": round(annual_inflow_mcm, 2),
        "annual_evap_loss_mcm": round(annual_evap_loss_mcm, 2),
        "annual_seep_loss_mcm": round(annual_seep_loss_mcm, 2),
        "evap_loss_pct_cap": round(evap_loss_pct_cap, 1),
        "seep_loss_pct_cap": round(seep_loss_pct_cap, 1),
        "reliability_pct": round(reliability_pct, 1),
        "mean_gw_depth_bgl_m": round(float(sim_df["gw_depth_bgl_m"].mean()), 2),
        "min_gw_depth_bgl_m": round(float(sim_df["gw_depth_bgl_m"].min()), 2),
        "max_gw_depth_bgl_m": round(float(sim_df["gw_depth_bgl_m"].max()), 2),
        "subscores": {
            "Inflow Adequacy": round(inflow_score, 1),
            "Storage Reliability": round(reliability_score, 1),
            "Evap Efficiency": round(evap_eff_score, 1),
            "Seepage Retention": round(seep_eff_score, 1),
        },
        "notes": notes,
    }
    return sim_df, metrics
