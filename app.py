"""
HYDRA-PINN v2.0 — Interactive 3D/2D Reservoir Evaporation, Dynamic Bathymetry
& Groundwater Table Digital Twin Dashboard.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch

from hydra.config import (
    DEFAULT_RESERVOIR_KEY,
    FIGURES_DIR,
    HISTORICAL_CASES,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PUNE_DAILY_DEMAND_LITERS,
    RESERVOIRS,
)
from hydra.data.ingestion import fetch_elevation, fetch_live_forecast, fetch_weather_by_coords
from hydra.models.pinn_model import HydraPINN
from hydra.models.trainer import RAW_FEATURES, SEQ_LEN, prepare_coupled_features
from hydra.physics.aquifer_coupling import run_coupled_hydrology_simulation
from hydra.physics.bathymetry import ReservoirBathymetry
from hydra.physics.suitability import (
    GEOLOGY_PRESETS,
    build_custom_profile,
    evaluate_reservoir_suitability,
)
from hydra.physics.thermal_lake import simulate_thermal_lake_and_physics

try:
    import folium
    from streamlit_folium import st_folium
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False

st.set_page_config(
    page_title="HYDRA-PINN v2.0 | Reservoir & Groundwater Digital Twin",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .hero-banner {
        background: linear-gradient(120deg, #0f172a 0%, #0f4c81 60%, #0284c7 100%);
        color: #ffffff;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        box-shadow: 0 6px 20px rgba(15, 76, 129, 0.18);
    }
    .hero-title {
        font-size: 2.0rem;
        font-weight: 800;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.5px;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #e0f2fe;
        margin: 0;
    }
    .kpi-card {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 5px solid #0284c7;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.8rem;
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 700;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-val {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0f172a;
        margin-top: 2px;
    }
    .kpi-delta {
        font-size: 0.8rem;
        color: #0284c7;
        font-weight: 600;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    bundle_path = MODELS_DIR / "hydra_pinn_bundle.pt"
    if not bundle_path.exists():
        return None
    return torch.load(bundle_path, map_location="cpu", weights_only=False)


@st.cache_data
def load_tables():
    lb = pd.read_csv(MODELS_DIR / "leaderboard.csv") if (MODELS_DIR / "leaderboard.csv").exists() else None
    pb = pd.read_csv(MODELS_DIR / "physics_benchmark.csv") if (MODELS_DIR / "physics_benchmark.csv").exists() else None
    cc = pd.read_csv(MODELS_DIR / "cross_climate_benchmark.csv") if (MODELS_DIR / "cross_climate_benchmark.csv").exists() else None
    tp = pd.read_csv(MODELS_DIR / "khadakwasla_test_predictions.csv", parse_dates=["date"]) if (MODELS_DIR / "khadakwasla_test_predictions.csv").exists() else None
    summary = None
    if (MODELS_DIR / "experiment_summary.json").exists():
        with open(MODELS_DIR / "experiment_summary.json") as f:
            summary = json.load(f)
    return lb, pb, cc, tp, summary


@st.cache_data
def load_reservoir_dataset(key: str) -> pd.DataFrame:
    path = PROCESSED_DATA_DIR / f"{key}_coupled_dataset.csv"
    return pd.read_csv(path, parse_dates=["date"])


def run_pinn_7day_forecast(bundle: dict, res_key: str, hist_df: pd.DataFrame, live_df: pd.DataFrame) -> pd.DataFrame:
    """Runs autoregressive 7-day HYDRA-PINN inference anchored on the latest 14-day window."""
    rm = bundle["reservoir_models"][res_key]
    profile = RESERVOIRS[res_key]
    x_scaler = rm["x_scaler"]
    y_scaler = rm["y_scaler"]

    model = HydraPINN(input_dim=len(RAW_FEATURES), hidden_dim=80, num_layers=2)
    model.load_state_dict(rm["state_dict"])
    model.eval()

    hist_prep = prepare_coupled_features(hist_df)
    window_df = hist_prep.tail(SEQ_LEN - 1).copy()

    cur_lvl = float(hist_df["water_level_m"].iloc[-1])
    cur_gw = float(hist_df["gw_depth_bgl_m"].iloc[-1])
    cur_evap = float(hist_df["evap_lake_mm"].iloc[-1])
    cur_inflow = float(hist_df["inflow_mcm"].iloc[-1])

    preds_evap, preds_lvl, preds_gw = [], [], []
    seq_rows = window_df[RAW_FEATURES].values.astype(np.float32).tolist()

    for _, row in live_df.iterrows():
        # Update expected daily inflow dynamically from forecasted rainfall
        rain_mm = float(row["precip_mm"])
        est_inflow = max(0.01, 0.65 * cur_inflow + rain_mm * 0.001 * profile.catchment_area_km2 * profile.runoff_coeff * 0.5)
        feat_vec = [
            float(row["temp_max_c"]),
            float(row["temp_min_c"]),
            float(row["temp_mean_c"]),
            float(row["humidity_pct"]),
            float(row["wind_10m_ms"]),
            float(row["solar_rad_mj"]),
            rain_mm,
            float(row["pressure_hpa"]),
            float(row["sin_doy"]),
            float(row["cos_doy"]),
            cur_lvl,
            cur_gw,
            cur_evap,
            est_inflow,
        ]
        seq_rows.append(feat_vec)
        win_arr = np.asarray(seq_rows[-SEQ_LEN:], dtype=np.float32)
        win_scaled = x_scaler.transform(win_arr).astype(np.float32)[None, :, :]

        with torch.no_grad():
            pred_s = model(torch.tensor(win_scaled)).numpy()
        pred_raw = y_scaler.inverse_transform(pred_s)[0]

        p_evap = float(np.clip(pred_raw[0], 0.3, 16.5))
        p_lvl = float(pred_raw[1])
        p_gw = float(np.clip(pred_raw[2], 0.4, 100.0))

        preds_evap.append(round(p_evap, 2))
        preds_lvl.append(round(p_lvl, 3))
        preds_gw.append(round(p_gw, 3))

        cur_evap, cur_lvl, cur_gw, cur_inflow = p_evap, p_lvl, p_gw, est_inflow

    out = live_df.copy()
    out["pred_evap_mm"] = preds_evap
    out["pred_level_m"] = preds_lvl
    out["pred_gw_bgl_m"] = preds_gw
    out["evap_lo95"] = np.clip(out["pred_evap_mm"] - rm["q95_evap"], 0.1, None).round(2)
    out["evap_hi95"] = (out["pred_evap_mm"] + rm["q95_evap"]).round(2)
    out["lvl_lo95"] = (out["pred_level_m"] - rm["q95_level"]).round(3)
    out["lvl_hi95"] = (out["pred_level_m"] + rm["q95_level"]).round(3)
    out["gw_lo95"] = np.clip(out["pred_gw_bgl_m"] - rm["q95_gw"], 0.2, None).round(3)
    out["gw_hi95"] = (out["pred_gw_bgl_m"] + rm["q95_gw"]).round(3)
    return out


# ==================== HEADER & SIDEBAR ====================
st.markdown(
    """
<div class="hero-banner">
    <div class="hero-title">🌊 HYDRA-PINN v2.0 — Coupled Reservoir &amp; Groundwater Digital Twin</div>
    <div class="hero-sub">Dual-Domain Physics-Informed Deep Learning with 1D Thermal Stratification, Dynamic 3D Bathymetry (H-A-V) &amp; Darcy-Boussinesq Aquifer Seepage</div>
</div>
""",
    unsafe_allow_html=True,
)

bundle = load_bundle()
leaderboard_df, physics_bench_df, cross_climate_df, test_preds_df, summary = load_tables()

st.sidebar.title("🏞️ Reservoir Digital Twin")
res_options = {f"{p.name} ({p.climate_zone})": k for k, p in RESERVOIRS.items()}
selected_label = st.sidebar.selectbox("Select Target Reservoir:", list(res_options.keys()), index=0)
res_key = res_options[selected_label]
profile = RESERVOIRS[res_key]
bathy = ReservoirBathymetry(profile)
hist_df = load_reservoir_dataset(res_key)

st.sidebar.markdown(
    f"""
**📍 Coordinates:** `{profile.lat}°N, {profile.lon}°E`  
**🌡️ Climate Zone:** `{profile.climate_zone}`  
**📏 Level Range:** `{profile.dead_level_m} – {profile.frl_m} m ASL`  
**💧 Gross Capacity:** `{profile.max_capacity_mcm:,.1f} MCM`  
**📐 Max Surface Area:** `{profile.max_area_km2:,.1f} km²`  
**🪨 Aquifer $K$ / $S_y$:** `{profile.aquifer_k_mday} m/d` / `{profile.aquifer_sy}`
"""
)
st.sidebar.markdown("---")
st.sidebar.caption("Data: 26-Year Real ECMWF ERA5 Reanalysis (2000–2025, 56,982 daily records across 6 dams) • Architecture: PyTorch 1D-Conv + Bi-LSTM + Attention PINN")

tabs = st.tabs([
    "🌐 Live 7-Day Digital Twin",
    "🏔️ 3D Bathymetry & Aquifer",
    "🔥 Thermal Hysteresis & Physics",
    "🏆 PINN Leaderboard & Ablations",
    "🧠 Explainable AI & Conformal UQ",
    "🌍 6-Dam Cross-Climate",
    "📌 Real Drought & Flood Cases",
    "🧪 CMIP6 Climate & Stress Lab",
    "🗺️ Custom Site & Suitability",
])

# ==================== TAB 1: LIVE 7-DAY DIGITAL TWIN ====================
with tabs[0]:
    st.subheader(f"🗓️ Live 7-Day Coupled Forecast — {profile.name} ({profile.region})")
    if bundle is None:
        st.error("Trained model bundle not found. Run `python -m hydra.models.trainer` first.")
    else:
        try:
            with st.spinner("Fetching live Open-Meteo forecast & running HYDRA-PINN inference..."):
                live_raw = fetch_live_forecast(profile.lat, profile.lon, days=7)
                live_fc = run_pinn_7day_forecast(bundle, res_key, hist_df, live_raw)
                live_fc["dyn_area_km2"] = bathy.level_to_area(live_fc["pred_level_m"].values).round(3)
                live_fc["evap_vol_mcm"] = (live_fc["pred_evap_mm"] * live_fc["dyn_area_km2"] * 0.001).round(4)
                live_fc["evap_vol_ml"] = (live_fc["evap_vol_mcm"] * 1000.0).round(1)
                # Static v1 overestimation check
                static_vol_mcm = (live_fc["pred_evap_mm"] * profile.max_area_km2 * 0.001).sum()
                dyn_vol_mcm = live_fc["evap_vol_mcm"].sum()
                area_bias_pct = ((static_vol_mcm - dyn_vol_mcm) / max(dyn_vol_mcm, 1e-6)) * 100.0

            tot_evap_mm = live_fc["pred_evap_mm"].sum()
            pune_days = (dyn_vol_mcm * 1e9) / PUNE_DAILY_DEMAND_LITERS
            end_lvl = live_fc["pred_level_m"].iloc[-1]
            end_gw = live_fc["pred_gw_bgl_m"].iloc[-1]

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(f"<div class='kpi-card'><div class='kpi-label'>7-Day Evaporation Depth</div><div class='kpi-val'>{tot_evap_mm:.2f} mm</div><div class='kpi-delta'>Mean {tot_evap_mm/7:.2f} mm/day</div></div>", unsafe_allow_html=True)
            with c2:
                st.markdown(f"<div class='kpi-card'><div class='kpi-label'>Dynamic Volumetric Loss</div><div class='kpi-val'>{dyn_vol_mcm:.3f} MCM</div><div class='kpi-delta'>{pune_days:.2f} Days Pune Supply (v1 static bias: +{area_bias_pct:.1f}%)</div></div>", unsafe_allow_html=True)
            with c3:
                st.markdown(f"<div class='kpi-card'><div class='kpi-label'>Day-7 Reservoir Level</div><div class='kpi-val'>{end_lvl:.2f} m ASL</div><div class='kpi-delta'>Dynamic Area: {live_fc['dyn_area_km2'].iloc[-1]:.2f} km²</div></div>", unsafe_allow_html=True)
            with c4:
                st.markdown(f"<div class='kpi-card'><div class='kpi-label'>Day-7 Groundwater Table</div><div class='kpi-val'>{end_gw:.2f} m BGL</div><div class='kpi-delta'>Coupled Darcy Aquifer Well</div></div>", unsafe_allow_html=True)

            fig_fc = go.Figure()
            x_d = live_fc["date"].dt.strftime("%a %d %b")
            fig_fc.add_trace(go.Scatter(x=x_d, y=live_fc["evap_hi95"], mode="lines", line=dict(width=0), showlegend=False))
            fig_fc.add_trace(go.Scatter(
                x=x_d, y=live_fc["evap_lo95"], mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor="rgba(2, 132, 199, 0.18)", name="95% Conformal Uncertainty Band"
            ))
            fig_fc.add_trace(go.Scatter(
                x=x_d, y=live_fc["pred_evap_mm"], mode="lines+markers",
                line=dict(color="#0284c7", width=3), name="HYDRA-PINN Evaporation (mm/day)"
            ))
            fig_fc.add_trace(go.Bar(
                x=x_d, y=live_fc["precip_mm"], name="Forecast Rainfall (mm)",
                marker_color="rgba(16, 185, 129, 0.45)", yaxis="y2"
            ))
            fig_fc.update_layout(
                title="7-Day Coupled Evaporation Forecast with 95% Split Conformal Prediction Bounds",
                yaxis=dict(title="Open-Water Evaporation (mm/day)"),
                yaxis2=dict(title="Rainfall (mm)", overlaying="y", side="right", showgrid=False),
                template="plotly_white", height=420, legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig_fc, use_container_width=True)

            st.dataframe(
                live_fc[["date", "temp_mean_c", "humidity_pct", "solar_rad_mj", "pred_evap_mm", "evap_lo95", "evap_hi95", "pred_level_m", "dyn_area_km2", "pred_gw_bgl_m", "evap_vol_ml"]],
                use_container_width=True,
            )
        except Exception as e:
            st.warning(f"Live Open-Meteo forecast temporarily unavailable ({e}). Displaying latest 7-day historical state instead.")
            st.dataframe(hist_df.tail(7)[["date", "temp_mean_c", "evap_lake_mm", "water_level_m", "surface_area_km2", "gw_depth_bgl_m"]], use_container_width=True)

# ==================== TAB 2: 3D BATHYMETRY & AQUIFER CROSS-SECTION ====================
with tabs[1]:
    st.subheader(f"🏔️ Interactive 3D Reservoir Bathymetry & Coupled Aquifer Cross-Section — {profile.name}")
    fill_pct = st.slider("Simulate Reservoir Storage Fill (% of Gross Capacity):", min_value=10, max_value=100, value=int(hist_df["storage_pct"].iloc[-1]), step=2)
    sim_vol = profile.max_capacity_mcm * (fill_pct / 100.0)
    sim_lvl = bathy.storage_to_level(sim_vol)
    sim_area = bathy.storage_to_area(sim_vol)
    sim_depth = bathy.storage_to_mean_depth(sim_vol)
    sim_ndwi = bathy.ndwi_water_fraction(sim_vol)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Active Storage", f"{sim_vol:.1f} MCM", f"{fill_pct}% Full")
    m2.metric("Water Surface Elevation", f"{sim_lvl:.2f} m ASL", f"Mean Depth: {sim_depth:.1f} m")
    m3.metric("Dynamic Exposed Area", f"{sim_area:.2f} km²", f"NDWI Footprint: {sim_ndwi*100:.1f}%")
    m4.metric("Static-Area Bias Avoided", f"{((profile.max_area_km2 - sim_area)/max(sim_area,0.1))*100:.1f}%", "vs. v1 fixed area")

    col3d, col2d = st.columns([1.25, 1.0])
    with col3d:
        X, Y, Z = bathy.generate_3d_basin_mesh(grid_n=48)
        Z_water = np.where(Z <= sim_lvl, sim_lvl, np.nan)
        fig3d = go.Figure()
        fig3d.add_trace(go.Surface(
            x=X, y=Y, z=Z, colorscale="Earth", opacity=0.92, showscale=False, name="Basin Bathymetry"
        ))
        fig3d.add_trace(go.Surface(
            x=X, y=Y, z=Z_water, colorscale=[[0, "rgba(2,132,199,0.72)"], [1, "rgba(56,189,248,0.72)"]],
            showscale=False, name="Water Surface"
        ))
        fig3d.update_layout(
            title=f"3D Reservoir Basin Mesh (Water Level = {sim_lvl:.2f} m ASL)",
            scene=dict(xaxis_title="East-West (km)", yaxis_title="North-South (km)", zaxis_title="Elevation (m ASL)"),
            height=470, margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig3d, use_container_width=True)

    with col2d:
        # 2D Coupled Reservoir - Dam Wall - Darcy-Dupuit Phreatic Aquifer Cross-Section
        dist_m = np.linspace(0, profile.aquifer_dist_m * 1.5, 60)
        h_base = profile.dead_level_m - 12.0
        gw_well_head = sim_lvl - 2.2 - 0.12 * (profile.frl_m - sim_lvl)
        # Dupuit-Forchheimer unconfined phreatic surface profile from dam bank to observation well
        h0_sq = max(sim_lvl - h_base, 1.0) ** 2
        h1_sq = max(gw_well_head - h_base, 1.0) ** 2
        phreatic_asl = h_base + np.sqrt(np.maximum(1.0, h0_sq - (h0_sq - h1_sq) * (dist_m / (profile.aquifer_dist_m * 1.5))))
        ground_line = np.full_like(dist_m, profile.ground_elev_m)

        fig_aq = go.Figure()
        # Reservoir side (-200m to 0m)
        fig_aq.add_trace(go.Scatter(x=[-200, 0, 0, -200], y=[profile.dead_level_m, profile.dead_level_m, sim_lvl, sim_lvl], fill="toself", fillcolor="rgba(2,132,199,0.55)", line=dict(color="#0284c7"), name="Reservoir Water"))
        # Dam wall
        fig_aq.add_trace(go.Scatter(x=[-15, 15, 5, -5], y=[profile.dead_level_m, profile.dead_level_m, profile.frl_m + 3, profile.frl_m + 3], fill="toself", fillcolor="#64748b", line=dict(color="#334155"), name="Dam Embankment"))
        # Ground surface & aquifer phreatic line
        fig_aq.add_trace(go.Scatter(x=dist_m, y=ground_line, mode="lines", line=dict(color="#78350f", width=2.5), name="Ground Surface"))
        fig_aq.add_trace(go.Scatter(x=dist_m, y=phreatic_asl, mode="lines", fill="tonexty", fillcolor="rgba(180,83,9,0.12)", line=dict(color="#7c3aed", width=3, dash="dash"), name="Groundwater Phreatic Table"))
        fig_aq.add_trace(go.Scatter(x=[profile.aquifer_dist_m], y=[gw_well_head], mode="markers+text", marker=dict(size=11, color="#7c3aed"), text=[f"Well: {profile.ground_elev_m - gw_well_head:.1f}m BGL"], textposition="top center", name="Observation Well"))
        fig_aq.update_layout(
            title="Coupled Reservoir–Aquifer Cross-Section (Darcy-Boussinesq)",
            xaxis_title="Distance from Dam Bank (m)", yaxis_title="Elevation (m ASL)",
            template="plotly_white", height=470, legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_aq, use_container_width=True)

    # Disentanglement historical chart
    st.markdown("### 💧 Disentangling Natural Losses: Atmospheric Evaporation vs. Subsurface Aquifer Seepage")
    recent = hist_df.tail(730)
    fig_dis = go.Figure()
    fig_dis.add_trace(go.Scatter(x=recent["date"], y=recent["evap_vol_mcm"], stackgroup="one", name="Atmospheric Evaporative Loss (MCM/day)", line=dict(color="#f97316")))
    fig_dis.add_trace(go.Scatter(x=recent["date"], y=np.maximum(recent["seep_vol_mcm"], 0.0), stackgroup="one", name="Subsurface Aquifer Seepage (MCM/day)", line=dict(color="#0ea5e9")))
    fig_dis.update_layout(template="plotly_white", height=340, yaxis_title="Daily Natural Loss (MCM/day)")
    st.plotly_chart(fig_dis, use_container_width=True)

# ==================== TAB 3: THERMAL HYSTERESIS & 5-PHYSICS BENCHMARKS ====================
with tabs[2]:
    st.subheader("🔥 1D Deep-Lake Thermal Stratification (G ≠ 0) & 5-Physics Benchmarks")
    m_avg = hist_df.groupby("month")[["temp_mean_c", "water_temp_c", "heat_flux_g_mj", "evap_lake_mm", "phys_fao56_pm_mm", "phys_finch_open_mm"]].mean().reset_index()

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        fig_hys = go.Figure()
        fig_hys.add_trace(go.Scatter(
            x=m_avg["temp_mean_c"], y=m_avg["water_temp_c"], mode="lines+markers+text",
            text=[f"M{m}" for m in m_avg["month"]], textposition="top center",
            line=dict(color="#0284c7", width=3), name="Thermal Lag Loop"
        ))
        tmin, tmax = m_avg["temp_mean_c"].min() - 1, m_avg["temp_mean_c"].max() + 1
        fig_hys.add_trace(go.Scatter(x=[tmin, tmax], y=[tmin, tmax], mode="lines", line=dict(color="gray", dash="dash"), name="1:1 No-Lag Line"))
        fig_hys.update_layout(title="Seasonal Thermal Hysteresis: Air Temp vs. Water Temp", xaxis_title="Mean Air Temp (°C)", yaxis_title="Reservoir Surface Water Temp (°C)", template="plotly_white", height=400)
        st.plotly_chart(fig_hys, use_container_width=True)

    with col_h2:
        fig_g = go.Figure(go.Bar(
            x=m_avg["month"], y=m_avg["heat_flux_g_mj"],
            marker_color=["#ef4444" if v > 0 else "#3b82f6" for v in m_avg["heat_flux_g_mj"]],
        ))
        fig_g.update_layout(title="Monthly Water-Body Heat Storage Flux G (MJ/m²/day)", xaxis_title="Month", yaxis_title="G > 0 Warming | G < 0 Heat Release", template="plotly_white", height=400)
        st.plotly_chart(fig_g, use_container_width=True)

    if physics_bench_df is not None:
        st.markdown("### ⚖️ Classical Hydrological Physics Equations Benchmark (2024–2025 Test Set)")
        st.dataframe(physics_bench_df.style.highlight_max(subset=["R2", "NSE", "KGE"], color="#d1fae5").highlight_min(subset=["RMSE", "MAE"], color="#d1fae5"), use_container_width=True)

# ==================== TAB 4: PINN LEADERBOARD & ABLATIONS ====================
with tabs[3]:
    st.subheader("🏆 HYDRA-PINN Multi-Task Leaderboard & Formal Ablation Study (Khadakwasla 2024–2025 Held-Out Test)")
    if leaderboard_df is not None:
        st.dataframe(
            leaderboard_df.style.highlight_max(subset=["Evap_R2", "Evap_KGE", "Level_R2", "GW_R2"], color="#d1fae5")
            .highlight_min(subset=["Evap_RMSE", "Level_RMSE_m", "GW_RMSE_m", "Mono_Violation_pct"], color="#d1fae5"),
            use_container_width=True,
        )

        c_a, c_b = st.columns(2)
        with c_a:
            fig_kge = px.bar(leaderboard_df.sort_values("Evap_KGE"), x="Evap_KGE", y="Model", orientation="h", color="Evap_KGE", color_continuous_scale="Blues", title="Evaporation Kling-Gupta Efficiency (KGE)", text_auto=".4f")
            fig_kge.update_layout(template="plotly_white", height=380)
            st.plotly_chart(fig_kge, use_container_width=True)
        with c_b:
            fig_mv = px.bar(leaderboard_df.sort_values("Mono_Violation_pct", ascending=False), x="Mono_Violation_pct", y="Model", orientation="h", color="Mono_Violation_pct", color_continuous_scale="RdYlGn_r", title="Thermodynamic Monotonicity Violation Rate (%) Under +2°C", text_auto=".2f")
            fig_mv.update_layout(template="plotly_white", height=380)
            st.plotly_chart(fig_mv, use_container_width=True)

    if test_preds_df is not None:
        target_view = st.radio("Inspect Coupled Test-Set Predictions:", ["Open-Water Evaporation (mm/day)", "Reservoir Water Level (m ASL)", "Groundwater Table Depth (m BGL)"], horizontal=True)
        fig_t = go.Figure()
        if "Evaporation" in target_view:
            fig_t.add_trace(go.Scatter(x=test_preds_df["date"], y=test_preds_df["evap_lake_mm"], name="Observed Reference", line=dict(color="#0f172a", width=1.6)))
            fig_t.add_trace(go.Scatter(x=test_preds_df["date"], y=test_preds_df["HYDRA_PINN_evap"], name="HYDRA-PINN (Full Physics)", line=dict(color="#0284c7", width=1.5)))
            fig_t.add_trace(go.Scatter(x=test_preds_df["date"], y=test_preds_df["BiLSTM_NoPhys_evap"], name="Bi-LSTM (No Physics)", line=dict(color="#ef4444", width=1.1, dash="dot")))
        elif "Water Level" in target_view:
            fig_t.add_trace(go.Scatter(x=test_preds_df["date"], y=test_preds_df["water_level_m"], name="Observed Water Level", line=dict(color="#0f172a", width=1.8)))
            fig_t.add_trace(go.Scatter(x=test_preds_df["date"], y=test_preds_df["HYDRA_PINN_level"], name="HYDRA-PINN Level", line=dict(color="#059669", width=1.6, dash="dash")))
        else:
            fig_t.add_trace(go.Scatter(x=test_preds_df["date"], y=test_preds_df["gw_depth_bgl_m"], name="Observed GW Depth", line=dict(color="#0f172a", width=1.8)))
            fig_t.add_trace(go.Scatter(x=test_preds_df["date"], y=test_preds_df["HYDRA_PINN_gw"], name="HYDRA-PINN GW Depth", line=dict(color="#7c3aed", width=1.6, dash="dash")))
        fig_t.update_layout(template="plotly_white", height=400, title=f"2024–2025 Held-Out Test Set: {target_view}")
        st.plotly_chart(fig_t, use_container_width=True)

# ==================== TAB 5: XAI & CONFORMAL UNCERTAINTY ====================
with tabs[4]:
    st.subheader("🧠 Mechanistic Explainable AI (Integrated Gradients) & Conformal Prediction")
    if summary is not None:
        conf = summary["conformal"]
        cc1, cc2, cc3 = st.columns(3)
        cc1.metric("Evaporation 95% Conformal Band", f"±{conf['conformal_evap']['q_95']} mm/d", f"Verified Coverage: {conf['conformal_evap']['cov_95']}%")
        cc2.metric("Water Level 95% Conformal Band", f"±{conf['conformal_level']['q_95']} m", f"Verified Coverage: {conf['conformal_level']['cov_95']}%")
        cc3.metric("Groundwater 95% Conformal Band", f"±{conf['conformal_gw']['q_95']} m BGL", f"Verified Coverage: {conf['conformal_gw']['cov_95']}%")

        xai = summary["xai"]
        x_col1, x_col2 = st.columns(2)
        with x_col1:
            t_choice = st.selectbox("Select Target for Feature Attribution:", ["evap_lake_mm", "water_level_m", "gw_depth_bgl_m"])
            imp_df = pd.DataFrame(list(xai["feature_importance_pct"][t_choice].items()), columns=["Feature", "Attribution (%)"]).sort_values("Attribution (%)")
            fig_imp = px.bar(imp_df, x="Attribution (%)", y="Feature", orientation="h", color="Attribution (%)", color_continuous_scale="Teal", title=f"Integrated Gradients Attribution — {t_choice}")
            fig_imp.update_layout(template="plotly_white", height=420)
            st.plotly_chart(fig_imp, use_container_width=True)

        with x_col2:
            attn_df = pd.DataFrame(list(xai["temporal_attention_weights"].items()), columns=["Lag Step", "Attention Weight"])
            fig_att = px.line(attn_df, x="Lag Step", y="Attention Weight", markers=True, title="14-Day Temporal Memory Attention Profile (HYDRA-PINN)")
            fig_att.update_layout(template="plotly_white", height=420)
            st.plotly_chart(fig_att, use_container_width=True)

        # Seasonal Attribution Table
        st.markdown("### 🌦️ Seasonal Shift in Evaporation Drivers (Summer vs. Monsoon vs. Winter)")
        seas_df = pd.DataFrame(xai["seasonal_evap_attribution_pct"])
        st.dataframe(seas_df.style.background_gradient(cmap="Blues"), use_container_width=True)

# ==================== TAB 6: MULTI-CLIMATIC 6-DAM GENERALIZATION ====================
with tabs[5]:
    st.subheader("🌍 Cross-Climatic Generalization Across 6 Indian Hydrological Regimes (26-Year ERA5)")
    if cross_climate_df is not None:
        st.dataframe(cross_climate_df.style.highlight_max(subset=["Evap_R2", "Evap_KGE", "Level_R2", "GW_R2"], color="#d1fae5"), use_container_width=True)
        fig_cc = px.bar(
            cross_climate_df.melt(id_vars=["Reservoir", "Climate"], value_vars=["Evap_R2", "Level_R2", "GW_R2"], var_name="Target", value_name="Test R²"),
            x="Reservoir", y="Test R²", color="Target", barmode="group",
            title="HYDRA-PINN Multi-Task Held-Out Test R² Across 6 Climatic Zones (2023–2025)",
            text_auto=".3f",
        )
        fig_cc.update_layout(template="plotly_white", height=420, yaxis_range=[0.7, 1.02])
        st.plotly_chart(fig_cc, use_container_width=True)

# ==================== TAB 7: REAL HISTORICAL DROUGHT & FLOOD CASE STUDIES ====================
with tabs[6]:
    st.subheader("📌 Real Historical Indian Drought, Heatwave & Flood Case Studies (2000–2025 ERA5)")
    case_titles = {c["title"]: c for c in HISTORICAL_CASES}
    sel_case_title = st.selectbox("Select Real Historical Hydrological Event:", list(case_titles.keys()))
    case = case_titles[sel_case_title]
    c_prof = RESERVOIRS[case["reservoir_key"]]
    c_df = load_reservoir_dataset(case["reservoir_key"])
    ev_df = c_df[(c_df["date"] >= case["start_date"]) & (c_df["date"] <= case["end_date"])].copy()

    st.info(f"**{case['title']}** — *{c_prof.name} ({c_prof.region}, {c_prof.climate_zone})*  \n{case['description']}")

    ec1, ec2, ec3, ec4 = st.columns(4)
    ec1.metric("Peak Daily Evaporation", f"{ev_df['evap_lake_mm'].max():.2f} mm/d", f"Mean: {ev_df['evap_lake_mm'].mean():.2f} mm/d")
    ec2.metric("Storage Swing", f"{ev_df['storage_pct'].min():.1f}% – {ev_df['storage_pct'].max():.1f}%", f"Min Level: {ev_df['water_level_m'].min():.1f} m ASL")
    ec3.metric("Groundwater Table Range", f"{ev_df['gw_depth_bgl_m'].min():.1f} – {ev_df['gw_depth_bgl_m'].max():.1f} m BGL", "Coupled Aquifer Response")
    ec4.metric("Total Evap Volume Lost", f"{ev_df['evap_vol_mcm'].sum():.2f} MCM", f"Evap Share: {ev_df['evap_share_pct'].mean():.1f}%")

    fig_case = go.Figure()
    fig_case.add_trace(go.Scatter(x=ev_df["date"], y=ev_df["water_level_m"], name="Reservoir Water Level (m ASL)", line=dict(color="#0284c7", width=2.4)))
    fig_case.add_trace(go.Scatter(x=ev_df["date"], y=ev_df["evap_lake_mm"], name="Open-Water Evaporation (mm/day)", line=dict(color="#f97316", width=1.6), yaxis="y2"))
    fig_case.update_layout(
        title=f"Coupled Hydrological Signature: {case['title']}",
        yaxis=dict(title="Reservoir Water Level (m ASL)"),
        yaxis2=dict(title="Evaporation (mm/day)", overlaying="y", side="right", showgrid=False),
        template="plotly_white", height=390, legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig_case, use_container_width=True)

    fig_case_gw = go.Figure()
    fig_case_gw.add_trace(go.Scatter(x=ev_df["date"], y=ev_df["gw_depth_bgl_m"], name="Groundwater Table Depth (m BGL)", line=dict(color="#7c3aed", width=2.2)))
    fig_case_gw.add_trace(go.Bar(x=ev_df["date"], y=ev_df["precip_mm"], name="Daily Rainfall (mm)", marker_color="rgba(16,185,129,0.45)", yaxis="y2"))
    fig_case_gw.update_yaxes(autorange="reversed", title="GW Depth Below Ground (m BGL)")
    fig_case_gw.update_layout(
        title="Riparian Groundwater Table Response & Rainfall Recharge",
        yaxis2=dict(title="Rainfall (mm)", overlaying="y", side="right", showgrid=False),
        template="plotly_white", height=340, legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig_case_gw, use_container_width=True)

# ==================== TAB 8: CMIP6 CLIMATE & GROUNDWATER STRESS LAB ====================
with tabs[7]:
    st.subheader(f"🧪 CMIP6 Climate Warming & Aquifer Pumping Stress Simulator — {profile.name}")
    s1, s2, s3 = st.columns(3)
    with s1:
        t_delta = st.slider("CMIP6 Temperature Warming (°C):", 0.0, 4.5, 2.0, step=0.5)
    with s2:
        p_deficit = st.slider("Monsoon Rainfall Shift (%):", -40, 20, -15, step=5)
    with s3:
        pump_mult = st.slider("Groundwater Pumping Stress (×):", 0.5, 2.0, 1.3, step=0.1)

    base_2yr = hist_df.tail(730).copy()
    stress_df = run_coupled_hydrology_simulation(
        base_2yr[["date", "temp_max_c", "temp_min_c", "temp_mean_c", "humidity_pct", "wind_10m_ms", "wind_2m_ms", "solar_rad_mj", "precip_mm", "pressure_hpa", "era5_et0_mm", "doy", "month", "year", "sin_doy", "cos_doy"]],
        profile=profile,
        initial_fill_ratio=float(base_2yr["storage_pct"].iloc[0] / 100.0),
        temp_delta_c=t_delta,
        precip_scale=1.0 + p_deficit / 100.0,
        pumping_scale=pump_mult,
    )

    d_evap = ((stress_df["evap_lake_mm"].mean() - base_2yr["evap_lake_mm"].mean()) / base_2yr["evap_lake_mm"].mean()) * 100.0
    d_lvl = stress_df["water_level_m"].min() - base_2yr["water_level_m"].min()
    d_gw = stress_df["gw_depth_bgl_m"].max() - base_2yr["gw_depth_bgl_m"].max()

    k1, k2, k3 = st.columns(3)
    k1.metric("Mean Evaporation Shift", f"{stress_df['evap_lake_mm'].mean():.2f} mm/d", f"{d_evap:+.1f}% vs Baseline")
    k2.metric("Minimum Reservoir Level", f"{stress_df['water_level_m'].min():.2f} m ASL", f"{d_lvl:+.2f} m drop")
    k3.metric("Deepest Groundwater Table", f"{stress_df['gw_depth_bgl_m'].max():.2f} m BGL", f"{d_gw:+.2f} m deeper")

    fig_st = go.Figure()
    fig_st.add_trace(go.Scatter(x=base_2yr["date"], y=base_2yr["gw_depth_bgl_m"], name="Baseline Groundwater Table (m BGL)", line=dict(color="#0284c7", width=2)))
    fig_st.add_trace(go.Scatter(x=stress_df["date"], y=stress_df["gw_depth_bgl_m"], name=f"Stressed (+{t_delta}°C, {p_deficit}% Rain, {pump_mult}× Pump)", line=dict(color="#ef4444", width=2)))
    fig_st.update_yaxes(autorange="reversed", title="Depth Below Ground Level (m BGL)")
    fig_st.update_layout(title="Simulated Groundwater Table Drawdown Under Compound Climate + Pumping Stress", template="plotly_white", height=400)
    st.plotly_chart(fig_st, use_container_width=True)

# ==================== TAB 9: CUSTOM SITE EXPLORER & RESERVOIR SUITABILITY ====================
with tabs[8]:
    st.subheader("🗺️ Any-Location Weather, Water Table & Reservoir Feasibility Explorer")
    st.caption(
        "Click anywhere on the map or enter coordinates to fetch real Open-Meteo ERA5 weather, "
        "7-day live forecast, terrain elevation, and physics-simulated water-table & reservoir suitability."
    )

    if "custom_lat" not in st.session_state:
        st.session_state["custom_lat"] = 19.0760
    if "custom_lon" not in st.session_state:
        st.session_state["custom_lon"] = 73.8777

    map_col, ctrl_col = st.columns([1.45, 1.0])

    with map_col:
        if HAS_FOLIUM:
            m = folium.Map(
                location=[st.session_state["custom_lat"], st.session_state["custom_lon"]],
                zoom_start=5,
                tiles="OpenStreetMap",
            )
            for rk, rp in RESERVOIRS.items():
                folium.CircleMarker(
                    location=[rp.lat, rp.lon],
                    radius=6,
                    color="#0284c7",
                    fill=True,
                    fill_color="#0284c7",
                    popup=f"{rp.name} ({rp.climate_zone})",
                    tooltip=rp.name,
                ).add_to(m)

            folium.Marker(
                location=[st.session_state["custom_lat"], st.session_state["custom_lon"]],
                popup=f"Selected Site ({st.session_state['custom_lat']:.4f}, {st.session_state['custom_lon']:.4f})",
                tooltip="Selected Custom Location",
                icon=folium.Icon(color="red", icon="tint", prefix="fa"),
            ).add_to(m)

            map_data = st_folium(m, height=380, width=None, key="custom_site_map")
            if map_data and map_data.get("last_clicked"):
                clicked_lat = round(float(map_data["last_clicked"]["lat"]), 4)
                clicked_lon = round(float(map_data["last_clicked"]["lng"]), 4)
                if (
                    abs(clicked_lat - st.session_state["custom_lat"]) > 1e-4
                    or abs(clicked_lon - st.session_state["custom_lon"]) > 1e-4
                ):
                    st.session_state["custom_lat"] = clicked_lat
                    st.session_state["custom_lon"] = clicked_lon
                    st.rerun()
        else:
            st.info("Install `folium` and `streamlit-folium` to enable click-to-pick on the interactive map.")

    with ctrl_col:
        c_lat = st.number_input("Latitude (°N / -°S)", min_value=-60.0, max_value=75.0, value=float(st.session_state["custom_lat"]), step=0.05, format="%.4f")
        c_lon = st.number_input("Longitude (°E / -°W)", min_value=-180.0, max_value=180.0, value=float(st.session_state["custom_lon"]), step=0.05, format="%.4f")
        st.session_state["custom_lat"] = c_lat
        st.session_state["custom_lon"] = c_lon

        lookback_yrs = st.selectbox("ERA5 Historical Window:", [3, 5, 10], index=1, format_func=lambda y: f"Last {y} Years ({2025 - y + 1}–2025)")
        geo_options = {g.label: k for k, g in GEOLOGY_PRESETS.items()}
        geo_label = st.selectbox("Subsurface / Aquifer Geology:", list(geo_options.keys()), index=0)
        geo_key = geo_options[geo_label]
        st.caption(GEOLOGY_PRESETS[geo_key].description)

        with st.expander("⚙️ Proposed Reservoir Design Parameters", expanded=False):
            p_cap = st.slider("Target Gross Capacity (MCM):", 10.0, 2000.0, 120.0, step=10.0)
            p_area = st.slider("Max Surface Area at FRL (km²):", 2.0, 250.0, 18.0, step=2.0)
            p_catch = st.slider("Catchment Area (km²):", 50.0, 10000.0, 600.0, step=50.0)
            p_height = st.slider("Dam Height (m):", 8.0, 120.0, 24.0, step=2.0)
            p_demand = st.slider("Daily Release Demand (MCM/day):", 0.05, 10.0, 0.45, step=0.05)

        analyze_clicked = st.button("🔍 Analyze Location & Suitability", type="primary", use_container_width=True)

    if analyze_clicked or "custom_site_result" in st.session_state:
        params_sig = (round(c_lat, 4), round(c_lon, 4), lookback_yrs, geo_key, p_cap, p_area, p_catch, p_height, p_demand)
        if analyze_clicked or st.session_state.get("custom_site_sig") != params_sig:
            start_yr = 2025 - lookback_yrs + 1
            with st.spinner(f"Fetching Open-Meteo ERA5 weather & elevation for ({c_lat:.3f}°, {c_lon:.3f}°)..."):
                try:
                    elev_m = fetch_elevation(c_lat, c_lon)
                    raw_weather = fetch_weather_by_coords(c_lat, c_lon, start_date=f"{start_yr}-01-01", end_date="2025-12-31")
                    custom_prof = build_custom_profile(
                        lat=c_lat,
                        lon=c_lon,
                        elevation_m=elev_m,
                        capacity_mcm=p_cap,
                        max_area_km2=p_area,
                        catchment_area_km2=p_catch,
                        dam_height_m=p_height,
                        geology_key=geo_key,
                        daily_demand_mcm=p_demand,
                    )
                    sim_df, suit = evaluate_reservoir_suitability(raw_weather, custom_prof)
                    try:
                        live_site_fc = fetch_live_forecast(c_lat, c_lon, days=7)
                    except Exception:
                        live_site_fc = None
                    st.session_state["custom_site_result"] = (custom_prof, sim_df, suit, live_site_fc, elev_m)
                    st.session_state["custom_site_sig"] = params_sig
                except Exception as exc:
                    st.error(f"Could not fetch weather data for ({c_lat:.4f}, {c_lon:.4f}): {exc}")

        if "custom_site_result" in st.session_state:
            custom_prof, sim_df, suit, live_site_fc, elev_m = st.session_state["custom_site_result"]

            st.markdown(
                f"""
                <div style="padding:14px 18px; border-radius:10px; border-left:6px solid {suit['verdict_color']}; background:#f8fafc; margin:10px 0;">
                    <div style="font-size:1.15rem; font-weight:700; color:#0f172a;">
                        Reservoir Suitability Score: <span style="color:{suit['verdict_color']};">{suit['suitability_score']} / 100 — {suit['verdict']}</span>
                    </div>
                    <div style="font-size:0.9rem; color:#475569; margin-top:4px;">
                        Location: {custom_prof.lat}°N, {custom_prof.lon}°E • Terrain Elevation: {elev_m:.1f} m ASL • Geology: {GEOLOGY_PRESETS[geo_key].label}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Annual Rainfall (ERA5)", f"{suit['annual_precip_mm']:,.0f} mm/yr", f"Mean T: {suit['mean_temp_c']} °C")
            m2.metric("Open-Water Evap", f"{suit['mean_evap_mm_day']:.2f} mm/d", f"{suit['evap_loss_pct_cap']:.1f}% cap/yr")
            m3.metric("Net P − E Balance", f"{suit['net_p_minus_e_mm']:+,.0f} mm/yr")
            m4.metric("Storage Reliability", f"{suit['reliability_pct']:.1f}%", "Days > 20% fill")
            m5.metric("Sim. Water Table", f"{suit['mean_gw_depth_bgl_m']:.2f} m BGL", f"{suit['min_gw_depth_bgl_m']:.1f}–{suit['max_gw_depth_bgl_m']:.1f} m")

            for note in suit["notes"]:
                st.info(note)

            sc_col1, sc_col2 = st.columns([1, 1.8])
            with sc_col1:
                sub_df = pd.DataFrame({
                    "Criterion": list(suit["subscores"].keys()),
                    "Score": list(suit["subscores"].values()),
                })
                fig_sub = px.bar(
                    sub_df,
                    x="Score",
                    y="Criterion",
                    orientation="h",
                    range_x=[0, 100],
                    color="Score",
                    color_continuous_scale="RdYlGn",
                    title="Suitability Sub-Scores (0–100)",
                    text_auto=".1f",
                )
                fig_sub.update_layout(template="plotly_white", height=320, showlegend=False)
                st.plotly_chart(fig_sub, use_container_width=True)

            with sc_col2:
                fig_site = make_subplots(specs=[[{"secondary_y": True}]])
                fig_site.add_trace(
                    go.Scatter(x=sim_df["date"], y=sim_df["storage_pct"], name="Simulated Storage (%)", line=dict(color="#0284c7", width=2)),
                    secondary_y=False,
                )
                fig_site.add_trace(
                    go.Scatter(x=sim_df["date"], y=sim_df["gw_depth_bgl_m"], name="Simulated Water Table (m BGL)", line=dict(color="#7c3aed", width=1.8)),
                    secondary_y=True,
                )
                fig_site.update_yaxes(title_text="Reservoir Storage (%)", range=[0, 105], secondary_y=False)
                fig_site.update_yaxes(title_text="Water Table Depth (m BGL)", autorange="reversed", secondary_y=True)
                fig_site.update_layout(title="Simulated Reservoir Storage & Riparian Water Table Trajectory", template="plotly_white", height=320, legend=dict(orientation="h", y=1.15))
                st.plotly_chart(fig_site, use_container_width=True)

            # Monthly Climate & Evaporation Profile + 7-Day Live Forecast
            w_col1, w_col2 = st.columns(2)
            with w_col1:
                monthly = sim_df.groupby("month", as_index=False).agg(
                    precip_mm=("precip_mm", "sum"),
                    evap_mm=("evap_lake_mm", "sum"),
                    temp_mean_c=("temp_mean_c", "mean"),
                )
                yrs = max(len(sim_df) / 365.25, 0.5)
                monthly["precip_mm"] = (monthly["precip_mm"] / yrs).round(1)
                monthly["evap_mm"] = (monthly["evap_mm"] / yrs).round(1)
                fig_m = go.Figure()
                fig_m.add_trace(go.Bar(x=monthly["month"], y=monthly["precip_mm"], name="Monthly Rainfall (mm)", marker_color="#0ea5e9"))
                fig_m.add_trace(go.Bar(x=monthly["month"], y=monthly["evap_mm"], name="Monthly Lake Evap (mm)", marker_color="#f97316"))
                fig_m.update_layout(barmode="group", title="Mean Monthly Rainfall vs. Lake Evaporation (ERA5 + Thermal Model)", xaxis_title="Month", yaxis_title="mm / month", template="plotly_white", height=340)
                st.plotly_chart(fig_m, use_container_width=True)

            with w_col2:
                if live_site_fc is not None and not live_site_fc.empty:
                    st.markdown("**🌦️ Live 7-Day Open-Meteo Weather Forecast at Selected Site**")
                    fc_view = live_site_fc[["date", "temp_mean_c", "humidity_pct", "wind_10m_ms", "precip_mm", "era5_et0_mm"]].copy()
                    fc_view["date"] = fc_view["date"].dt.strftime("%Y-%m-%d")
                    fc_view.columns = ["Date", "Temp (°C)", "RH (%)", "Wind (m/s)", "Rain (mm)", "Ref ET0 (mm/d)"]
                    st.dataframe(fc_view.round(2), use_container_width=True, hide_index=True)
                else:
                    st.warning("Live 7-day forecast unavailable for this location.")

            st.caption(
                "Note: Weather, ET0, and terrain elevation are real Open-Meteo ERA5/DEM data for the selected coordinates. "
                "Water-table depth and reservoir storage are physics-simulated using your chosen dam & geology parameters."
            )
