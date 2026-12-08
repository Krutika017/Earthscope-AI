"""
EarthScope AI: An Intelligent Earth Observation and Environmental Monitoring Platform
=====================================================================================
Clean, Aesthetic, Location-Driven & Calendar-Driven Dashboard:
1. Interactive Calendar Date Picker (2016-01-01 to 2036-12-31):
   - Pick ANY particular day on the calendar and see that exact day's weather, groundwater,
     soil moisture, land surface temp, vegetation NDVI, AQI, and 24-hour diurnal curve.
2. First Page displays the Live 3D Satellite / 3D Temperature Globe + Google/Phone Place Profile
   + ALL 12 Core Parameters for the selected place and selected calendar date:
   Temperature, Land Surface Temp, Annual & Daily Rainfall, Soil Moisture, Groundwater Depth,
   Air Quality (AQI), Urban Cover, Forest Cover, Cropland Cover, Water Bodies,
   Vegetation NDVI, and Soil Erosion Rate.
3. Live Ocean & Marine Monitoring + River/Ocean Search Explorer:
   - Enter or select ANY River, Ocean, or Sea on Earth (e.g., Ganges, Amazon, Nile, Krishna/Mula-Mutha,
     Pacific Ocean, Indian Ocean, Arabian Sea, Bay of Bengal, Atlantic, Mediterranean, Dead Sea, etc.)
   - Shows complete Groundwater & Aquifer results, Ocean & Marine Chemistry (Sea Level, Salt Level / Salinity PSU,
     pH Level, Dissolved Oxygen, Chlorophyll-a, Turbidity, Euphotic Sunlight Depth, Waves & Currents),
     and explicitly evaluates whether **Underwater Aquatic Life is Possible or Not** (0–100 Habitability Gauge
     + Key Aquatic Species + 0–200m Underwater Vertical Depth Profile).
"""

from datetime import date
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd

from data_engine import (
    GLOBAL_RIVERS_AND_OCEANS,
    generate_global_earth_time_machine_dataset,
    search_and_add_custom_place,
    fetch_google_style_place_profile,
    fetch_calendar_day_observations,
    fetch_live_ocean_monitoring,
    analyze_river_or_ocean_query,
    predict_global_rain_thunderstorm_and_wind,
    fetch_selected_place_live_rain_wind_prediction,
    predict_soil_and_regional_farming_zones,
    generate_location_spatial_grid,
    fetch_live_global_disasters,
    haversine_km,
)
from ml_models import run_time_machine_forecast
from visualizations import (
    METRIC_LABELS,
    build_webgl_satellite_globe_html,
    build_live_satellite_map,
    build_hourly_weather_phone_chart,
    build_nearest_hazards_distance_chart,
    build_rain_thunderstorm_wind_prediction_chart,
    build_regional_farming_suitability_map,
    build_soil_farming_zones_bar_chart,
    build_live_ocean_waves_and_currents_chart,
    build_live_ocean_sst_and_period_chart,
    build_live_global_ocean_buoy_map,
    build_aquatic_life_viability_gauge,
    build_underwater_depth_profile_chart,
    build_realtime_river_or_ocean_map,
    build_river_water_quality_profile_chart,
    plot_earth_time_machine_suite,
    plot_location_satellite_raster_grid,
)

st.set_page_config(
    page_title="EarthScope AI — Live 3D Satellite, Calendar & Ocean Explorer",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean high-contrast glassmorphic dark UI theme (guarantees crisp readability on all displays)
st.markdown(
    """
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background: radial-gradient(circle at top, #0f172a 0%, #060b16 100%) !important;
        color: #f8fafc !important;
    }
    [data-testid="stSidebar"] {
        background: #0b1222 !important;
        color: #f8fafc !important;
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0;
    }
    h1, h2, h3, h4, p, span, label {
        color: #f8fafc;
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.94) !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
        border-radius: 14px !important;
        padding: 12px 15px !important;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.45) !important;
    }
    div[data-testid="stMetricLabel"] p, div[data-testid="stMetricLabel"] {
        color: #cbd5e1 !important;
        font-size: 0.80rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] div, div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.50rem !important;
        font-weight: 800 !important;
    }
    div[data-testid="stMetricDelta"] div, div[data-testid="stMetricDelta"] {
        font-size: 0.78rem !important;
        font-weight: 600 !important;
    }
    /* Clean pill navigation bar (prevents ghost/double tab rendering & speeds up loading) */
    div[role="radiogroup"] {
        background: rgba(15, 23, 42, 0.92);
        border: 1px solid rgba(56, 189, 248, 0.32);
        border-radius: 12px;
        padding: 6px 12px;
        gap: 16px;
    }
    .phone-card {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.97) 0%, rgba(30, 41, 59, 0.94) 100%);
        border: 1px solid rgba(56, 189, 248, 0.40);
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
        margin-bottom: 14px;
    }
    .phone-temp-big {
        font-size: 2.55rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.05;
    }
    .phone-pill {
        display: inline-block;
        background: rgba(56, 189, 248, 0.18);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.45);
        padding: 3px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .phone-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 9px;
        margin-top: 12px;
    }
    .phone-tile {
        background: rgba(15, 23, 42, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 8px 11px;
    }
    .phone-tile-label {
        font-size: 0.72rem;
        color: #cbd5e1;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .phone-tile-val {
        font-size: 0.98rem;
        font-weight: 700;
        color: #ffffff;
        margin-top: 2px;
    }
    .param-section-header {
        background: linear-gradient(90deg, rgba(56,189,248,0.20) 0%, rgba(15,23,42,0) 100%);
        border-left: 4px solid #38bdf8;
        padding: 9px 14px;
        border-radius: 6px;
        margin: 14px 0 10px 0;
        font-weight: 700;
        color: #ffffff;
    }
    .life-verdict-box {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.58) 0%, rgba(15, 23, 42, 0.95) 100%);
        border: 1px solid #10b981;
        border-radius: 16px;
        padding: 16px 20px;
        margin-bottom: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=900, show_spinner=False)
def load_base_data_v7():
    df_global = generate_global_earth_time_machine_dataset()
    disasters_df = fetch_live_global_disasters()
    return df_global, disasters_df


@st.cache_data(ttl=180, show_spinner=False)
def cached_place_profile(
    city: str,
    country: str,
    lat: float,
    lon: float,
    fallback_aqi: int = 85,
    elev_m: float = 200.0,
    urban_pct: float = 45.0,
    waqi_token: str = "",
):
    return fetch_google_style_place_profile(
        city=city,
        country=country,
        lat=lat,
        lon=lon,
        fallback_aqi=fallback_aqi,
        elev_m=elev_m,
        urban_pct=urban_pct,
        waqi_token=waqi_token,
    )


@st.cache_data(ttl=180, show_spinner=False)
def cached_calendar_day(date_iso: str, loc_dict: dict):
    return fetch_calendar_day_observations(date.fromisoformat(date_iso), pd.Series(loc_dict))


@st.cache_data(ttl=600, show_spinner=False)
def cached_global_rain(_n_rows: int, df: pd.DataFrame, year: int):
    return predict_global_rain_thunderstorm_and_wind(df, year=year)


@st.cache_data(ttl=600, show_spinner=False)
def cached_place_rain(lat: float, lon: float, location_name: str, _rain_key: int, global_rain_df: pd.DataFrame):
    return fetch_selected_place_live_rain_wind_prediction(
        lat=lat, lon=lon, location_name=location_name, global_rain_df=global_rain_df
    )


@st.cache_data(ttl=600, show_spinner=False)
def cached_soil(loc_dict: dict, year: int):
    return predict_soil_and_regional_farming_zones(pd.Series(loc_dict), year=year)


@st.cache_data(ttl=600, show_spinner=False)
def cached_river_ocean(query: str):
    return analyze_river_or_ocean_query(query)


@st.cache_data(ttl=600, show_spinner=False)
def cached_live_ocean(lat: float, lon: float, location_name: str):
    return fetch_live_ocean_monitoring(lat=lat, lon=lon, location_name=location_name)


@st.cache_data(ttl=600, show_spinner=False)
def cached_time_machine(_df_hash: int, df: pd.DataFrame, location_name: str):
    return run_time_machine_forecast(df, location_name=location_name)


df_base, disasters_df = load_base_data_v7()
if "df_global_v7" not in st.session_state:
    st.session_state["df_global_v7"] = df_base.copy()

# ---------------------------------------------------------------------------
# SIDEBAR: PLACE SEARCH, CALENDAR DATE PICKER & 3D GLOBE CONTROLS
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🌍 **EarthScope AI**")
st.sidebar.caption("Select any city, pick any calendar date (2016–2036), or search any River & Ocean.")

if st.sidebar.button("🔄 Refresh Live Readings Now", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

custom_query = st.sidebar.text_input(
    "🔍 Search Any City or Place on Earth",
    placeholder="e.g., Manali, Shimla, Leh, Jaisalmer, Pune...",
    help="Type any city or place worldwide and press Enter.",
)

if custom_query:
    df_updated, matched_place = search_and_add_custom_place(custom_query, st.session_state["df_global_v7"])
    st.session_state["df_global_v7"] = df_updated
else:
    matched_place = None

df_global = st.session_state["df_global_v7"]
all_locations = sorted(df_global["location"].unique().tolist())
pune_default = "Pune, Maharashtra, India"
if matched_place in all_locations:
    default_idx = all_locations.index(matched_place)
elif pune_default in all_locations:
    default_idx = all_locations.index(pune_default)
else:
    default_idx = 0

selected_location = st.sidebar.selectbox(
    "📍 Select Place / City",
    options=all_locations,
    index=default_idx,
)

# INTERACTIVE CALENDAR DATE PICKER (2016-01-01 to 2036-12-31)
st.sidebar.markdown("### 📅 Calendar Date Explorer")
today_clamped = min(date(2036, 12, 31), max(date(2016, 1, 1), date.today()))
selected_date = st.sidebar.date_input(
    "Select Particular Date (2016–2036)",
    value=today_clamped,
    min_value=date(2016, 1, 1),
    max_value=date(2036, 12, 31),
    help="Pick any calendar day between Jan 1, 2016 and Dec 31, 2036 to inspect that exact day's environmental & weather parameters.",
)
selected_year = int(selected_date.year)
st.sidebar.caption(f"🗓️ Active Calendar Date: **`{selected_date.strftime('%B %d, %Y')}`** (Year `{selected_year}`)")

st.sidebar.markdown("---")
globe_mode = st.sidebar.radio(
    "🛰️ 3D Globe View Mode",
    [
        "WebGL 3D Satellite Globe (NASA Texture)",
        "⛈️ 3D Rain, Thunderstorm & Wind Prediction Globe View",
        "🌡️ 3D Temperature Thermal Globe View",
        "Esri Live Satellite Hybrid Map",
    ],
    index=0,
)

metric_options = list(METRIC_LABELS.keys())
globe_metric = st.sidebar.selectbox(
    "🎨 3D Globe Color Layer",
    options=metric_options,
    format_func=lambda k: METRIC_LABELS[k][0],
    index=0 if globe_mode.startswith("🌡️") else (7 if globe_mode.startswith("⛈️") else 2),
)

if globe_mode.startswith("WebGL") or globe_mode.startswith("🌡️") or globe_mode.startswith("⛈️"):
    globe_style = st.sidebar.selectbox(
        "🌎 Satellite Texture Style",
        ["Satellite Day (Blue Marble)", "Satellite Night City Lights", "Terrain Topology"],
        index=1 if globe_mode.startswith("🌡️") else 0,
    )
    auto_rotate = st.sidebar.checkbox("🔄 Auto-Rotate 3D Globe", value=True)
else:
    globe_style = "Satellite Day (Blue Marble)"
    auto_rotate = False

show_labels = st.sidebar.checkbox("🏷️ Show City & Country Names on Globe", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🚨 Active Hazards on Globe")
st.sidebar.caption("🌋 Volcanic Eruptions • 🌀 Cyclones • 🌊 Floods • 🔥 Wildfires • 🟠 Earthquakes")
hazard_types = ["All Active Events"] + sorted(disasters_df["event_type"].unique().tolist())
selected_hazard_filter = st.sidebar.selectbox("Filter Active Globe Events:", hazard_types, index=0)

if selected_hazard_filter == "All Active Events":
    filtered_disasters = disasters_df.copy()
else:
    filtered_disasters = disasters_df[disasters_df["event_type"] == selected_hazard_filter].copy()

with st.sidebar.expander("🔑 Live CPCB/WAQI Ground AQI Token (Optional)", expanded=False):
    waqi_user_token = st.text_input(
        "WAQI API Token",
        value="",
        type="password",
        placeholder="Paste free token from aqicn.org/data-platform/token",
        help="Optional: connects directly to street-level CPCB/EPA ground AQI sensors via WAQI. Without a token, EarthScope AI uses urban-calibrated live Copernicus CAMS AQI.",
    )

# ---------------------------------------------------------------------------
# CLEAN 3-PAGE NAVIGATION BAR (ONLY RENDERS ACTIVE PAGE -> FAST & ZERO DOUBLE-TAB GHOSTING)
# ---------------------------------------------------------------------------
PAGE_1 = "🌐 1. Live 3D Globe, Rain/Wind Predictor & 12 Core Parameters"
PAGE_2 = "🌊 2. Live Ocean Monitoring, River/Ocean Search & Underwater Life"
PAGE_3 = "⏳ 3. Earth Time Machine (2016–2036)"

active_page = st.radio(
    "Navigation",
    [PAGE_1, PAGE_2, PAGE_3],
    horizontal=True,
    label_visibility="collapsed",
)

loc_now = df_global[(df_global["location"] == selected_location) & (df_global["year"] == selected_year)].iloc[0]
loc_2016 = df_global[(df_global["location"] == selected_location) & (df_global["year"] == 2016)].iloc[0]
loc_now_dict = loc_now.to_dict()

# ===========================================================================
# PAGE 1: 3D GLOBE, PHONE WEATHER CARD, 12 CORE PARAMETERS, RAIN & SOIL
# ===========================================================================
if active_page == PAGE_1:
    day_obs = dict(cached_calendar_day(selected_date.isoformat(), loc_now_dict))
    place_profile = cached_place_profile(
        city=str(loc_now["city"]),
        country=str(loc_now["country"]),
        lat=float(loc_now["lat"]),
        lon=float(loc_now["lon"]),
        fallback_aqi=int(round(float(loc_now["aqi"]))),
        elev_m=float(loc_now["elevation_m"]),
        urban_pct=float(loc_now["urban_pct"]),
        waqi_token=waqi_user_token,
    )
    w_live = place_profile["weather"]
    aq_live = place_profile["air_quality"]

    # Sync exact live ground-station weather when viewing today (zero drift across Phone Card, 12 KPIs, and hourly curve)
    if selected_date == today_clamped and w_live.get("is_live"):
        day_obs["temp_c"] = round(float(w_live["temperature_c"]), 1)
        day_obs["temp_max_c"] = round(float(w_live["temp_max_today"]), 1)
        day_obs["temp_min_c"] = round(float(w_live["temp_min_today"]), 1)
        day_obs["lst_c"] = round(day_obs["temp_c"] + 1.8 + 0.025 * float(loc_now["urban_pct"]), 1)
        day_obs["humidity_pct"] = int(w_live["humidity_pct"])
        day_obs["wind_kmh"] = round(float(w_live["wind_speed_kmh"]), 1)
        day_obs["uv_index"] = round(float(w_live["uv_index"]), 1)
        day_obs["source_tag"] = w_live.get("station_source", "Live Ground Weather Station")
        if isinstance(w_live.get("hourly_df"), pd.DataFrame) and not w_live["hourly_df"].empty:
            day_obs["hourly_df"] = w_live["hourly_df"]

    # Sync live today AQI directly from WAQI CPCB ground station (if token set) or Urban-Calibrated CAMS live AQI
    display_aqi = aq_live["us_aqi"] if selected_date == today_clamped else day_obs["aqi"]
    display_naqi = aq_live.get("indian_naqi", display_aqi)
    aqi_status_lbl = (
        "Good 🟢" if display_aqi <= 50
        else ("Moderate 🟡" if display_aqi <= 100 else ("Sensitive 🟠" if display_aqi <= 150 else ("Unhealthy 🔴" if display_aqi <= 200 else "Very Unhealthy 🟣")))
    )

    global_rain_wind_df = cached_global_rain(len(df_global), df_global, year=selected_year)
    place_rain_pred = cached_place_rain(
        lat=float(loc_now["lat"]),
        lon=float(loc_now["lon"]),
        location_name=selected_location,
        _rain_key=len(global_rain_wind_df),
        global_rain_df=global_rain_wind_df,
    )

    col_globe, col_phone = st.columns([1.55, 1.05])

    with col_globe:
        if globe_mode.startswith("WebGL") or globe_mode.startswith("🌡️") or globe_mode.startswith("⛈️"):
            is_temp_mode = globe_mode.startswith("🌡️")
            is_rain_mode = globe_mode.startswith("⛈️")
            globe_html = build_webgl_satellite_globe_html(
                df_global=df_global,
                df_disasters=filtered_disasters,
                selected_location=selected_location,
                year=selected_year,
                color_metric="temp_c" if is_temp_mode else globe_metric,
                globe_style=globe_style,
                show_labels=show_labels,
                auto_rotate=auto_rotate,
                temperature_view_mode=is_temp_mode,
                rain_wind_view_mode=is_rain_mode,
                rain_pred_df=global_rain_wind_df,
            )
            components.html(globe_html, height=615)
        else:
            fig_sat_map = build_live_satellite_map(
                df_global=df_global,
                selected_location=selected_location,
                year=selected_year,
                color_metric=globe_metric,
                zoom_level=9,
            )
            st.plotly_chart(fig_sat_map, use_container_width=True)

    with col_phone:
        img_html = (
            f'<img src="{place_profile["wiki_image"]}" style="width:100%; height:148px; object-fit:cover; border-radius:12px; margin-bottom:10px; border:1px solid #334155;" />'
            if place_profile["wiki_image"]
            else ""
        )
        summary_short = (
            place_profile["wiki_summary"][:255] + "..."
            if len(place_profile["wiki_summary"]) > 255
            else place_profile["wiki_summary"]
        )

        st.markdown(
            f"""
            <div class="phone-card">
              {img_html}
              <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                <div>
                  <span class="phone-pill">📅 {day_obs['date_str']} • {day_obs['source_tag']}</span>
                  <h2 style="margin:6px 0 2px 0; color:#f8fafc;">{loc_now['city']}, {loc_now['country']}</h2>
                  <div style="color:#94a3b8; font-size:0.83rem;">
                    {loc_now['region']} • {loc_now['lat']:.3f}°, {loc_now['lon']:.3f}° • Elev {loc_now['elevation_m']:.0f}m • Pop ~{loc_now.get('population', 'Urban')}
                  </div>
                </div>
                <div style="text-align:right;">
                  <div class="phone-temp-big">{day_obs['temp_c']}°C</div>
                  <div style="color:#38bdf8; font-weight:600; font-size:0.88rem;">{w_live['condition_badge']}</div>
                  <div style="color:#cbd5e1; font-size:0.77rem;">
                    Day H:{day_obs['temp_max_c']}° L:{day_obs['temp_min_c']}° • Feels Like: {w_live['apparent_temp_c']}°C
                  </div>
                </div>
              </div>

              <p style="color:#cbd5e1; font-size:0.83rem; line-height:1.42; margin:9px 0;">
                {summary_short}
              </p>

              <div class="phone-grid">
                <div class="phone-tile">
                  <div class="phone-tile-label">🌅 Sunrise / Sunset</div>
                  <div class="phone-tile-val">{w_live['sunrise']} / {w_live['sunset']}</div>
                </div>
                <div class="phone-tile">
                  <div class="phone-tile-label">💨 Day Wind & Rain</div>
                  <div class="phone-tile-val">{day_obs['wind_kmh']} km/h • {day_obs['rain_mm']} mm</div>
                </div>
                <div class="phone-tile">
                  <div class="phone-tile-label">☀️ Day UV & Humidity</div>
                  <div class="phone-tile-val">UV {day_obs['uv_index']} • {day_obs['humidity_pct']}%</div>
                </div>
                <div class="phone-tile">
                  <div class="phone-tile-label">🫁 Live Air Quality (US / IN AQI)</div>
                  <div class="phone-tile-val">{display_aqi} US / {display_naqi} IN • {aqi_status_lbl}</div>
                </div>
                <div class="phone-tile">
                  <div class="phone-tile-label">🔬 PM2.5 / PM10</div>
                  <div class="phone-tile-val">{aq_live['pm2_5']} / {aq_live['pm10']} µg/m³</div>
                </div>
                <div class="phone-tile">
                  <div class="phone-tile-label">📡 Live Telemetry Source</div>
                  <div class="phone-tile-val" style="font-size:0.78rem;">{w_live.get('obs_time', 'Live')} • {w_live['timezone']}</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### 📅 7-Day Smartphone Weather Forecast")
        st.dataframe(w_live["forecast_df"], use_container_width=True, hide_index=True, height=200)

    # -----------------------------------------------------------------------
    # ALL 12 CORE ENVIRONMENTAL PARAMETERS ON PAGE 1 (FOR SELECTED CALENDAR DATE)
    # -----------------------------------------------------------------------
    st.markdown(
        f"<div class='param-section-header'>🌍 12 Core Earth Surface & Environmental Parameters — {loc_now['city']}, {loc_now['country']} (Calendar Date: {day_obs['date_str']})</div>",
        unsafe_allow_html=True,
    )

    r1_c1, r1_c2, r1_c3, r1_c4, r1_c5, r1_c6 = st.columns(6)
    r1_c1.metric(
        "1. 🌡️ Temperature",
        f"{day_obs['temp_c']} °C",
        f"Day H:{day_obs['temp_max_c']}° / L:{day_obs['temp_min_c']}°",
    )
    r1_c2.metric(
        "2. 🔥 Land Surface Temp",
        f"{day_obs['lst_c']} °C",
        f"{day_obs['lst_c'] - loc_2016['lst_c']:+.1f} °C vs 2016",
        delta_color="inverse",
    )
    r1_c3.metric(
        "3. 🌧️ Annual Rainfall",
        f"{loc_now['rainfall_mm']} mm/yr",
        f"Day Rain ({day_obs['date_str']}): {day_obs['rain_mm']} mm",
    )
    r1_c4.metric(
        "4. 🌱 Soil Moisture",
        f"{day_obs['soil_moisture_pct']}%",
        f"{day_obs['soil_moisture_pct'] - loc_2016['soil_moisture_pct']:+.1f}% vs 2016",
    )
    r1_c5.metric(
        "5. 💧 Groundwater Depth",
        f"{day_obs['gw_depth_m']} m",
        f"{day_obs['gw_depth_m'] - loc_2016['gw_depth_m']:+.1f} m vs 2016",
        delta_color="inverse",
    )
    r1_c6.metric(
        "6. 💨 Air Quality (AQI)",
        f"{display_aqi} AQI",
        f"{aqi_status_lbl} | Normal: 0–100",
        delta_color="off",
    )

    r2_c1, r2_c2, r2_c3, r2_c4, r2_c5, r2_c6 = st.columns(6)
    r2_c1.metric(
        "7. 🏙️ Urban Cover",
        f"{loc_now['urban_pct']}%",
        f"{loc_now['urban_pct'] - loc_2016['urban_pct']:+.1f}% vs 2016",
        delta_color="inverse",
    )
    r2_c2.metric(
        "8. 🌲 Forest Cover",
        f"{loc_now['forest_pct']}%",
        f"{loc_now['forest_pct'] - loc_2016['forest_pct']:+.1f}% vs 2016",
    )
    r2_c3.metric(
        "9. 🌾 Cropland Cover",
        f"{loc_now['cropland_pct']}%",
        f"{loc_now['cropland_pct'] - loc_2016['cropland_pct']:+.1f}% vs 2016",
    )
    r2_c4.metric(
        "10. 🌊 Water Bodies",
        f"{loc_now['water_pct']}%",
        f"{loc_now['water_pct'] - loc_2016['water_pct']:+.1f}% vs 2016",
    )
    r2_c5.metric(
        "11. 🌿 Vegetation NDVI",
        f"{day_obs['ndvi']:.3f}",
        f"{day_obs['ndvi'] - loc_2016['ndvi']:+.3f} vs 2016",
    )
    r2_c6.metric(
        "12. ⛰️ Soil Erosion Rate",
        f"{loc_now['erosion_ton_ha']} t/ha/yr",
        f"Slope: {loc_now['slope_deg']}°",
        delta_color="inverse",
    )

    # -----------------------------------------------------------------------
    # LIVE RAIN, THUNDERSTORM & WIND-TRAJECTORY PREDICTION SECTION ON PAGE 1
    # -----------------------------------------------------------------------
    st.markdown(
        f"<div class='param-section-header'>⛈️ Live Rain, Thunderstorm & Wind-Trajectory Predictor — Where Rain is Coming vs. Where Just Wind is Blowing</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="life-verdict-box" style="border-color:#38bdf8; background:linear-gradient(135deg, rgba(15,23,42,0.95) 0%, rgba(30,58,138,0.45) 100%);">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
            <div>
              <span class="phone-pill">🧭 Live Atmospheric Movement & Rain Prediction • {selected_location}</span>
              <h3 style="margin:6px 0 3px 0; color:#f8fafc;">{place_rain_pred['weather_regime']}</h3>
              <div style="color:#cbd5e1; font-size:0.9rem;">
                {place_rain_pred['prediction_summary']}
              </div>
            </div>
            <div style="text-align:right;">
              <div style="font-size:0.78rem; color:#94a3b8; text-transform:uppercase;">Next Downwind Rain Destination</div>
              <div style="font-size:1.18rem; font-weight:800; color:#00f5d4; margin-top:2px;">
                🎯 Heading Toward: {place_rain_pred['downwind_target_region']}
              </div>
              <div style="font-size:0.84rem; color:#e2e8f0; margin-top:2px;">
                {place_rain_pred['arrival_eta']}
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    rp1, rp2, rp3, rp4, rp5 = st.columns(5)
    rp1.metric("⛈️ Predicted Weather Regime", place_rain_pred["weather_regime"].split()[0] + " " + place_rain_pred["weather_regime"].split()[1], place_rain_pred["arrival_eta"].split("•")[0].strip())
    rp2.metric("🌧️ Rain Probability", f"{place_rain_pred['rain_prob_pct']}%", f"Intensity: {place_rain_pred['rain_rate_mm_hr']} mm/hr")
    rp3.metric("💨 Wind Speed Blowing", f"{place_rain_pred['wind_speed_kmh']} km/h", f"From {place_rain_pred['wind_from_dir']} ({place_rain_pred['wind_from_deg']}°)")
    rp4.metric("🧭 Wind Pushing Clouds To", f"{place_rain_pred['wind_to_dir']} Direction", "Downwind Trajectory")
    rp5.metric("🎯 Next Region in Rain Path", place_rain_pred["downwind_target_region"].split("(")[0].strip(), f"Vector: {place_rain_pred['wind_from_dir']} → {place_rain_pred['wind_to_dir']}")

    col_rw_chart, col_rw_tbl = st.columns([1.15, 1.0])
    with col_rw_chart:
        st.plotly_chart(
            build_rain_thunderstorm_wind_prediction_chart(
                place_rain_pred["hourly_prediction_df"], location_name=selected_location
            ),
            use_container_width=True,
        )
    with col_rw_tbl:
        st.markdown("#### 🌐 Global Regions: Where Thunderstorms & Heavy Rain Are Coming vs. Just Wind Blowing")
        st.dataframe(
            global_rain_wind_df[
                [
                    "location",
                    "weather_regime",
                    "rain_prob_pct",
                    "rain_rate_mm_hr",
                    "wind_speed_kmh",
                    "wind_to_dir",
                    "downwind_target_region",
                ]
            ].rename(
                columns={
                    "location": "City / Region",
                    "weather_regime": "Predicted Regime (Rain / Thunderstorm / Dry Wind)",
                    "rain_prob_pct": "Rain Chance (%)",
                    "rain_rate_mm_hr": "Rain (mm/hr)",
                    "wind_speed_kmh": "Wind (km/h)",
                    "wind_to_dir": "Blowing To",
                    "downwind_target_region": "Next Region in Rain/Wind Path",
                }
            ),
            use_container_width=True,
            hide_index=True,
            height=360,
        )

    # -----------------------------------------------------------------------
    # SOIL PREDICTION, SOIL PARAMETERS, CROP SUITABILITY & REGIONAL FARMING ZONE EXPLORER
    # -----------------------------------------------------------------------
    soil_info = cached_soil(loc_now_dict, year=selected_year)

    st.markdown(
        f"<div class='param-section-header'>🌱 Soil Prediction, Soil Parameters, Crop Suitability & Where You Can Do Farming — {selected_location}</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="life-verdict-box" style="border-color:#10b981; background:linear-gradient(135deg, rgba(6,78,59,0.58) 0%, rgba(15,23,42,0.95) 100%);">
          <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap;">
            <div style="max-width:68%;">
              <span class="phone-pill">🪨 Predicted Regional Soil Type & Texture • {soil_info['location']}</span>
              <h3 style="margin:6px 0 3px 0; color:#34d399;">🌱 {soil_info['primary_soil_type']}</h3>
              <div style="color:#cbd5e1; font-size:0.88rem;">
                <b>Soil Texture Composition:</b> {soil_info['soil_texture']} &nbsp;|&nbsp;
                <b>Soil Amendment Tip:</b> {soil_info['soil_amendment']}
              </div>
            </div>
            <div style="text-align:right;">
              <div style="font-size:0.78rem; color:#94a3b8; text-transform:uppercase;">Soil Fertility & Agriculture Grade</div>
              <div style="font-size:1.18rem; font-weight:800; color:#00f5d4; margin-top:2px;">
                {soil_info['fertility_grade']}
              </div>
              <div style="font-size:0.88rem; color:#f8fafc; margin-top:2px;">
                Soil Fertility Score: <b>{soil_info['fertility_score']}/100</b>
              </div>
            </div>
          </div>
          <div style="margin-top:10px; padding-top:8px; border-top:1px solid rgba(148,163,184,0.28); color:#f8fafc; font-size:0.89rem; line-height:1.5;">
            🍇 <b>Which Plants & Crops Are Suitable for This Soil?</b><br>
            <span style="color:#a7f3d0;">{soil_info['recommended_crops']}</span><br><br>
            🚜 <b>Where Can You Do Farming in {soil_info['location']}?</b><br>
            <span style="color:#e2e8f0;">{soil_info['farming_verdict']}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 6 Core Soil Physico-Chemical Parameter KPI Cards (pH, Organic Carbon, N-P-K, WHC, CEC/EC, Fertility)
    sp1, sp2, sp3, sp4, sp5, sp6 = st.columns(6)
    sp1.metric("🧪 Soil pH Level", f"{soil_info['soil_ph']}", "Acid <6.5 | Neutral 6.5–7.5 | Alk >7.5")
    sp2.metric("🍂 Organic Carbon (OC)", f"{soil_info['organic_carbon_pct']}%", f"CEC: {soil_info['cec_meq']} meq/100g")
    sp3.metric("🌿 Available Nitrogen (N)", f"{soil_info['nitrogen_kgha']} kg/ha", f"Root Soil Temp: {soil_info.get('soil_temp_6cm_c', 21.0)}°C")
    sp4.metric("🌾 Phosphorus (P₂O₅)", f"{soil_info['phosphorus_kgha']} kg/ha", f"Surface Soil: {soil_info.get('soil_temp_0cm_c', 22.0)}°C")
    sp5.metric("🍌 Potassium (K₂O)", f"{soil_info['potassium_kgha']} kg/ha", f"Salinity EC: {soil_info['ec_dsm']} dS/m")
    sp6.metric("💧 Water Holding (WHC)", f"{soil_info['whc_pct']}%", f"Live Root Moisture: {soil_info['soil_moisture_pct']}%")

    # Live Satellite Regional Farming Suitability Map
    st.plotly_chart(
        build_regional_farming_suitability_map(soil_info),
        use_container_width=True,
    )

    col_f_chart, col_f_tbl = st.columns([1.05, 1.2])
    with col_f_chart:
        st.plotly_chart(
            build_soil_farming_zones_bar_chart(soil_info),
            use_container_width=True,
        )
    with col_f_tbl:
        st.markdown(f"#### 🚜 Sub-Regions Where You Can Do Farming in `{soil_info['location']}` & Soil Parameters")
        st.dataframe(
            soil_info["zones_df"][
                [
                    "Zone Name",
                    "Farming Suitable?",
                    "Suitability Score",
                    "Soil Type",
                    "Soil pH",
                    "Organic Carbon (%)",
                    "N-P-K (kg/ha)",
                    "Best Crops to Grow",
                    "Irrigation Source",
                ]
            ],
            use_container_width=True,
            hide_index=True,
            height=345,
        )

    with st.expander("📚 Complete Soil Type → Suitable Plants/Crops & Global Agriculture Reference Guide", expanded=False):
        st.dataframe(soil_info["knowledge_base_df"], use_container_width=True, hide_index=True)

    st.markdown("---")
    c_hourly, c_haz = st.columns(2)
    with c_hourly:
        st.plotly_chart(
            build_hourly_weather_phone_chart(
                day_obs["hourly_df"],
                location_name=f"{selected_location} ({day_obs['date_str']})",
            ),
            use_container_width=True,
        )
    with c_haz:
        st.plotly_chart(
            build_nearest_hazards_distance_chart(
                filtered_disasters,
                center_lat=float(loc_now["lat"]),
                center_lon=float(loc_now["lon"]),
                location_name=selected_location,
            ),
            use_container_width=True,
        )

    st.markdown("#### 🚨 Live Global Disasters Feed on 3D Globe (Volcanic Eruptions, Cyclones, Floods, Wildfires, Earthquakes)")
    disp_haz = filtered_disasters.copy()
    disp_haz["Distance from Selected Place (km)"] = disp_haz.apply(
        lambda r: int(haversine_km(float(loc_now["lat"]), float(loc_now["lon"]), float(r["lat"]), float(r["lon"]))),
        axis=1,
    )
    disp_haz = disp_haz.sort_values("Distance from Selected Place (km)")
    st.dataframe(
        disp_haz[["icon", "event_type", "title", "magnitude_label", "severity_score", "Distance from Selected Place (km)", "source"]],
        use_container_width=True,
        hide_index=True,
        height=220,
    )

# ===========================================================================
# PAGE 2: LIVE OCEAN MONITORING, RIVER/OCEAN SEARCH & UNDERWATER LIFE VIABILITY
# ===========================================================================
elif active_page == PAGE_2:
    # -----------------------------------------------------------------------
    # SECTION A: INTERACTIVE RIVER, OCEAN & SEA EXPLORER
    # -----------------------------------------------------------------------
    st.markdown(
        "<div class='param-section-header'>🌊 River, Ocean & Marine Body Search — Groundwater, Ocean Chemistry & Underwater Life Viability</div>",
        unsafe_allow_html=True,
    )
    col_ro_sel, col_ro_txt = st.columns([1.2, 1.0])
    preset_water_bodies = [item["name"] for item in GLOBAL_RIVERS_AND_OCEANS]

    # Automatically match the default River/Ocean in Tab 2 to the user's selected city/place
    sel_low = selected_location.lower()
    default_water_idx = 0
    if any(k in sel_low for k in ["manali", "shimla", "kullu", "srinagar", "leh", "chandigarh"]):
        target_w = "Beas & Sutlej Himalayan River Basin (Manali / Kullu / Punjab)"
    elif any(k in sel_low for k in ["pune", "bengaluru", "hyderabad"]):
        target_w = "Mula-Mutha & Bhima River (Krishna Basin)"
    elif any(k in sel_low for k in ["delhi", "agra", "jaipur", "jaisalmer"]):
        target_w = "Yamuna River Basin (Yamunotri → Delhi → Prayagraj)"
    elif any(k in sel_low for k in ["nashik", "nagpur"]):
        target_w = "Godavari River Basin (Dakshin Ganga)"
    elif any(k in sel_low for k in ["varanasi", "kolkata", "patna", "lucknow", "darjeeling"]):
        target_w = "Ganges (Ganga) River Basin"
    elif any(k in sel_low for k in ["mumbai", "kochi", "goa", "dubai"]):
        target_w = "Indian Ocean & Arabian Sea"
    elif any(k in sel_low for k in ["chennai", "dhaka"]):
        target_w = "Bay of Bengal Marine Basin"
    elif any(k in sel_low for k in ["cairo", "nairobi"]):
        target_w = "Nile River & Delta"
    elif any(k in sel_low for k in ["manaus", "sao paulo"]):
        target_w = "Amazon River Basin"
    elif any(k in sel_low for k in ["london", "paris", "berlin"]):
        target_w = "Thames & Rhine European River Basins"
    elif any(k in sel_low for k in ["new york", "toronto"]):
        target_w = "Atlantic Ocean (North & Gulf Stream)"
    elif any(k in sel_low for k in ["tokyo", "sydney", "singapore", "jakarta", "beijing"]):
        target_w = "Pacific Ocean (Western & Equatorial Basin)"
    else:
        target_w = preset_water_bodies[0]

    if target_w in preset_water_bodies:
        default_water_idx = preset_water_bodies.index(target_w)

    with col_ro_sel:
        selected_water_preset = st.selectbox(
            "🌊 Choose a Major World River, Ocean, or Sea (Auto-Synced to Selected Region):",
            options=preset_water_bodies,
            index=default_water_idx,
        )
    with col_ro_txt:
        custom_water_query = st.text_input(
            "🔍 Or Type ANY River, Ocean, Sea, or Lake Name:",
            placeholder="e.g., Beas River, Godavari, Yamuna, Red Sea, Lake Victoria...",
        )

    active_water_query = custom_water_query.strip() if custom_water_query.strip() else selected_water_preset
    ro_data = cached_river_ocean(active_water_query)

    # Underwater Life & Water Quality Banner (dynamic status color: Green/Amber/Red)
    wqi_now = float(ro_data["wqi_score"])
    if wqi_now < 48.0:
        wqi_border = "#ef4444"
        wqi_bg = "linear-gradient(135deg, rgba(127,29,29,0.62) 0%, rgba(15,23,42,0.96) 100%)"
        wqi_val_col = "#f87171"
        life_col = "#fca5a5"
    elif wqi_now < 70.0:
        wqi_border = "#f59e0b"
        wqi_bg = "linear-gradient(135deg, rgba(120,53,15,0.58) 0%, rgba(15,23,42,0.96) 100%)"
        wqi_val_col = "#fbbf24"
        life_col = "#fde68a"
    else:
        wqi_border = "#10b981"
        wqi_bg = "linear-gradient(135deg, rgba(6,78,59,0.58) 0%, rgba(15,23,42,0.95) 100%)"
        wqi_val_col = "#38bdf8"
        life_col = "#34d399"

    st.markdown(
        f"""
        <div class="life-verdict-box" style="border-color:{wqi_border}; background:{wqi_bg};">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
            <div>
              <span class="phone-pill">💧 {ro_data['water_type']} • {ro_data['region']}</span>
              <h2 style="margin:6px 0 3px 0; color:#00f5d4;">🌊 {ro_data['name']}</h2>
              <div style="color:#cbd5e1; font-size:0.9rem;">
                <b>Connected Ocean Basin:</b> {ro_data['connected_ocean']} &nbsp;|&nbsp;
                <b>Aquifer System:</b> {ro_data['aquifer_type']}
              </div>
            </div>
            <div style="text-align:right;">
              <div style="font-size:0.8rem; color:#94a3b8; text-transform:uppercase;">Water Quality & Underwater Life</div>
              <div style="font-size:1.22rem; font-weight:800; color:{wqi_val_col}; margin-top:2px;">
                🏅 Water Quality: {ro_data['water_quality_grade']} (WQI {ro_data['wqi_score']}/100)
              </div>
              <div style="font-size:1.05rem; font-weight:700; color:{life_col}; margin-top:2px;">
                🐠 {ro_data['aquatic_life_possible']} (Habitability: {ro_data['aquatic_life_score']}/100)
              </div>
            </div>
          </div>
          <div style="margin-top:10px; padding-top:8px; border-top:1px solid rgba(148,163,184,0.25); color:#e2e8f0; font-size:0.88rem;">
            🚰 <b>Water Quality Suitability:</b> {ro_data['water_suitability']} &nbsp;|&nbsp;
            <b>Live River Discharge (GloFAS):</b> {ro_data['river_discharge_m3s']} m³/s &nbsp;|&nbsp;
            <b>BOD:</b> {ro_data['bod_mgl']} mg/L &nbsp;|&nbsp; <b>TDS:</b> {ro_data['tds_mgl']} mg/L<br>
            🐠 <b>Supported Underwater Life & Key Species:</b> {ro_data['key_species']}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Row 1: Water Quality Index (WQI), Groundwater, River Discharge / Sea Level, Salinity, pH, Dissolved Oxygen
    w1, w2, w3, w4, w5, w6 = st.columns(6)
    w1.metric("🏅 Water Quality (WQI)", f"{ro_data['wqi_score']}/100", f"{ro_data['water_quality_grade'].split('(')[0].strip()} | Normal: 70–100", delta_color="off")
    w2.metric("💧 Groundwater Depth", f"{ro_data['gw_depth_m']} m", f"Recharge: {ro_data['gw_recharge_mm']} mm/yr", delta_color="off")
    if "River" in ro_data["water_type"]:
        w3.metric("🌊 Live River Discharge", f"{ro_data['river_discharge_m3s']} m³/s", f"Aquifer: {ro_data['aquifer_storage_bcm']} BCM", delta_color="off")
    else:
        w3.metric("📈 Sea Level Anomaly", f"{ro_data['sea_level_anomaly_mm']:+} mm", f"Storage: {ro_data['aquifer_storage_bcm']} BCM", delta_color="off")
    w4.metric("🧂 Salt Level (Salinity)", f"{ro_data['salinity_psu']} PSU", f"TDS: {ro_data['tds_mgl']} mg/L (Safe <500)", delta_color="off")
    w5.metric("🧪 Water pH Level", f"{ro_data['ph_level']}", f"Normal: 6.5–8.5 | BOD: {ro_data['bod_mgl']}", delta_color="off")
    w6.metric("🫧 Dissolved Oxygen", f"{ro_data['dissolved_o2_mgl']} mg/L", "Healthy: >5.0 mg/L", delta_color="off")

    # Row 2: Temperature, Chlorophyll, Sunlight Depth, Waves, Currents & Underwater Life Verdict
    w7, w8, w9, w10, w11, w12 = st.columns(6)
    w7.metric("🌡️ Water / Sea Temp", f"{ro_data['water_temp_c']} °C", "Live Thermal Equilibrium")
    w8.metric("🦠 Chlorophyll-a", f"{ro_data['chlorophyll_mg_m3']} mg/m³", "Phytoplankton Biomass")
    w9.metric("☀️ Sunlight Photic Depth", f"{ro_data['euphotic_depth_m']} m", f"Turbidity: {ro_data['turbidity_ntu']} NTU")
    w10.metric("🌊 Live Wave Height", f"{ro_data['live_wave_height_m']} m", f"Swell: {ro_data['live_swell_height_m']} m")
    w11.metric("🧭 Live Current Speed", f"{ro_data['live_current_kmh']} km/h", "Surface Flow Velocity")
    life_badge = (
        "HEALTHY 🟢" if ro_data["aquatic_life_score"] >= 70
        else ("STRESSED 🟡" if ro_data["aquatic_life_score"] >= 50 else "POLLUTED 🔴")
    )
    w12.metric("🐠 Underwater Life", life_badge, f"Score: {ro_data['aquatic_life_score']}/100", delta_color="off")

    # Real-Time Interactive Satellite Map of the Full Regional River Path / Ocean Basin & Water Quality
    st.plotly_chart(
        build_realtime_river_or_ocean_map(ro_data),
        use_container_width=True,
    )

    # Longitudinal Water Quality Profile Chart + Reach-by-Reach Water Quality Table across the Region
    col_wqi_chart, col_wqi_tbl = st.columns([1.2, 1.0])
    with col_wqi_chart:
        st.plotly_chart(
            build_river_water_quality_profile_chart(ro_data),
            use_container_width=True,
        )
    with col_wqi_tbl:
        st.markdown(f"#### 🧪 Regional Path Water Quality Breakdown — `{ro_data['name']}`")
        st.dataframe(
            ro_data["map_stations_df"][
                [
                    "Station",
                    "WQI Score",
                    "Water Quality Grade",
                    "Dissolved O₂ (mg/L)",
                    "BOD (mg/L)",
                    "TDS (mg/L)",
                    "Habitability Score",
                    "Underwater Life",
                ]
            ],
            use_container_width=True,
            hide_index=True,
            height=330,
        )

    col_gauge, col_depth = st.columns([1.0, 1.25])
    with col_gauge:
        st.plotly_chart(
            build_aquatic_life_viability_gauge(
                score=ro_data["aquatic_life_score"],
                water_name=ro_data["name"],
                verdict=ro_data["aquatic_life_possible"],
            ),
            use_container_width=True,
        )
    with col_depth:
        st.plotly_chart(
            build_underwater_depth_profile_chart(ro_data["depth_profile_df"], water_name=ro_data["name"]),
            use_container_width=True,
        )

    # -----------------------------------------------------------------------
    # SECTION B: LIVE OCEAN & MARINE MONITORING FOR SELECTED PLACE
    # -----------------------------------------------------------------------
    live_ocean = cached_live_ocean(
        lat=float(loc_now["lat"]),
        lon=float(loc_now["lon"]),
        location_name=selected_location,
    )
    oc_curr = live_ocean["current"]

    st.markdown(
        f"""
        <div class='param-section-header'>
          🚢 Live Regional Ocean & Marine Telemetry — Nearest Basin to {selected_location}: {live_ocean['basin_name']}
          ({live_ocean['marine_lat']}°, {live_ocean['marine_lon']}° • {live_ocean['source']})
        </div>
        """,
        unsafe_allow_html=True,
    )

    o1, o2, o3, o4, o5, o6 = st.columns(6)
    o1.metric("🌡️ Live Sea Surface Temp", f"{oc_curr['sst_c']} °C", f"Life Score: {oc_curr['aquatic_life_score']}/100")
    o2.metric("📈 Sea Level Anomaly", f"+{oc_curr['sea_level_anomaly_mm']} mm", "Since 2016 Baseline")
    o3.metric("🧂 Salt Level (Salinity)", f"{oc_curr['salinity_psu']} PSU", "Practical Salinity Units")
    o4.metric("🧪 Ocean pH Level", f"{oc_curr['ph_level']}", f"Dissolved O₂: {oc_curr['dissolved_o2_mgl']} mg/L")
    o5.metric("🌊 Wave & Swell Height", f"{oc_curr['wave_height_m']} m", f"Swell: {oc_curr['swell_height_m']} m ({oc_curr['wave_period_s']}s)")
    o6.metric("🐠 Underwater Life Status", "YES (Thriving 🟢)" if oc_curr["aquatic_life_score"] >= 70 else "YES (Moderate 🟡)", f"Photic Zone: {oc_curr['euphotic_depth_m']}m")

    col_oc1, col_oc2 = st.columns(2)
    with col_oc1:
        st.plotly_chart(
            build_live_ocean_waves_and_currents_chart(live_ocean["hourly_df"], basin_name=live_ocean["basin_name"]),
            use_container_width=True,
        )
    with col_oc2:
        st.plotly_chart(
            build_live_ocean_sst_and_period_chart(live_ocean["hourly_df"], basin_name=live_ocean["basin_name"]),
            use_container_width=True,
        )

    col_map_oc, col_tbl_oc = st.columns([1.3, 1.05])
    with col_map_oc:
        st.plotly_chart(
            build_live_global_ocean_buoy_map(live_ocean["buoy_df"], selected_basin=live_ocean["basin_name"]),
            use_container_width=True,
        )
    with col_tbl_oc:
        st.markdown("#### 🚢 Global Live Marine Buoy Network (SST, Salinity, pH, Sea Level & Underwater Life)")
        st.dataframe(
            live_ocean["buoy_df"][
                [
                    "Marine Basin / Buoy",
                    "Live SST (°C)",
                    "Salinity (PSU)",
                    "pH Level",
                    "Sea Level (+mm)",
                    "Dissolved O₂ (mg/L)",
                    "Wave Height (m)",
                    "Underwater Life Possible?",
                ]
            ],
            use_container_width=True,
            hide_index=True,
            height=225,
        )
        st.markdown("#### 📅 Live 7-Day Marine Wave & Swell Forecast")
        st.dataframe(live_ocean["daily_df"], use_container_width=True, hide_index=True, height=180)

    st.markdown("---")
    st.subheader(f"🛰️ Multi-Spectral Satellite Imagery & Land Cover Grid — {selected_location} ({selected_year})")
    loc_grid = generate_location_spatial_grid(
        center_lat=float(loc_now["lat"]),
        center_lon=float(loc_now["lon"]),
        base_elev=float(loc_now["elevation_m"]),
        base_ndvi=float(loc_now["ndvi"]),
        base_temp=float(loc_now["temp_c"]),
        base_gw=float(loc_now["gw_depth_m"]),
        year=selected_year,
        grid_size=26,
    )
    fig_raster = plot_location_satellite_raster_grid(loc_grid, location_name=selected_location, year=selected_year)
    st.pyplot(fig_raster, use_container_width=True)
    plt.close(fig_raster)

# ===========================================================================
# PAGE 3: EARTH TIME MACHINE (2016–2036) FOR SELECTED LOCATION
# ===========================================================================
elif active_page == PAGE_3:
    st.subheader(f"⏳ Earth Time Machine (2016–2036) — {selected_location}")
    forecasts = cached_time_machine(len(df_global), df_global, location_name=selected_location)
    fig_tm = plot_earth_time_machine_suite(df_global, forecasts, location_name=selected_location)
    st.pyplot(fig_tm, use_container_width=True)
    plt.close(fig_tm)

    st.markdown(f"#### 📈 Multi-Decadal Summary for `{selected_location}` (2016 → 2026 → 2036)")
    summary_rows = []
    label_map = {
        "temp_c": "Mean Air Temperature (°C)",
        "gw_depth_m": "Groundwater Table Depth (m)",
        "ndvi": "Vegetation Index (NDVI)",
        "urban_pct": "Urban Built-Up Share (%)",
        "env_risk_index": "Environmental Risk Score (0–100)",
    }
    for key, fdict in forecasts.items():
        summary_rows.append(
            {
                "Parameter": label_map.get(key, key),
                "2016 (Historical)": fdict["val_2016"],
                "2026 (Present)": fdict["val_2026"],
                "2036 (AI Predicted)": fdict["val_2036"],
                "Net Change (2016→2036)": f"{fdict['change_2016_2036']:+}",
                "Model R² Fit": fdict["r2"],
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
