"""
EarthScope AI — Clean 3D Satellite/Temperature Globe & Live Ocean Visualization Suite
=====================================================================================
Features:
1. WebGL 3D Satellite Globe & 3D Temperature Thermal Globe View Mode:
   - No 3D cylinders: clean flat surface markers with City & Country names (plus live °C temperature tags in Temperature View Mode).
   - Active global disasters directly on the globe: Volcanic Eruptions (🌋), Floods (🌊),
     Tropical Cyclones (🌀), Wildfires (🔥), and Earthquakes (🟠) with geodesic tracking arcs.
2.Removed 3D Orthographic Vector Globe & removed old static Ocean Monitoring graphs.
3. Added Live Ocean & Marine Monitoring Interactive Suite (powered by Open-Meteo Marine API):
   - Live 24-Hour Wave Height, Swell Height & Ocean Current Speed Chart
   - Live 24-Hour Sea Surface Temperature (SST °C) & Wave Period Curve
   - Live 7-Day Marine Wave & Swell Forecast Chart
   - Live Global Ocean Buoy & Sea Surface Temperature Map
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_engine import haversine_km

plt.rcParams["figure.facecolor"] = "#0b1120"
plt.rcParams["axes.facecolor"] = "#111827"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.labelcolor"] = "#e2e8f0"
plt.rcParams["xtick.color"] = "#cbd5e1"
plt.rcParams["ytick.color"] = "#cbd5e1"
plt.rcParams["text.color"] = "#f8fafc"
plt.rcParams["grid.color"] = "#1e293b"
plt.rcParams["font.size"] = 10

METRIC_LABELS = {
    "temp_c": ("Air Temperature (°C)", "Plasma"),
    "lst_c": ("Land Surface Temperature (°C)", "Inferno"),
    "env_risk_index": ("Environmental Risk Index (0–100)", "Turbo"),
    "ndvi": ("Vegetation Health Index (NDVI)", "YlGn"),
    "gw_depth_m": ("Groundwater Table Depth (m)", "YlOrRd"),
    "urban_pct": ("Urban Built-Up Cover (%)", "Reds"),
    "forest_pct": ("Forest Canopy Cover (%)", "Greens"),
    "rainfall_mm": ("Annual Rainfall (mm)", "Blues"),
    "aqi": ("Air Quality Index (AQI)", "Magma"),
}

HAZARD_COLOR_MAP = {
    "Volcanic Eruption": "#a855f7",
    "Flood Alert": "#0ea5e9",
    "Cyclone / Typhoon": "#38bdf8",
    "Wildfire": "#ef4444",
    "Earthquake": "#f97316",
}


def _value_to_hex_color(val: float, vmin: float, vmax: float, metric: str, temperature_mode: bool = False) -> str:
    """Maps a numeric metric value to a vibrant hex color for 3D Globe city labels & thermal zones."""
    norm = float(np.clip((val - vmin) / max(1e-6, (vmax - vmin)), 0.0, 1.0))
    if temperature_mode or metric in ("temp_c", "lst_c"):
        cmap = matplotlib.colormaps["coolwarm"]
    elif metric in ("ndvi", "forest_pct"):
        cmap = matplotlib.colormaps["YlGn"]
    elif metric in ("rainfall_mm", "water_pct"):
        cmap = matplotlib.colormaps["cool"]
    else:
        cmap = matplotlib.colormaps["turbo"]
    return matplotlib.colors.to_hex(cmap(norm))


# ---------------------------------------------------------------------------
# 1. LIVE WEBGL 3D SATELLITE GLOBE, 3D TEMPERATURE & 3D RAIN/THUNDERSTORM/WIND GLOBE
# ---------------------------------------------------------------------------
def build_webgl_satellite_globe_html(
    df_global: pd.DataFrame,
    df_disasters: pd.DataFrame,
    selected_location: str,
    year: int = 2026,
    color_metric: str = "env_risk_index",
    globe_style: str = "Satellite Day (Blue Marble)",
    show_labels: bool = True,
    auto_rotate: bool = True,
    temperature_view_mode: bool = False,
    rain_wind_view_mode: bool = False,
    rain_pred_df: pd.DataFrame = None,
) -> str:
    """
    Renders an interactive WebGL 3D Earth Globe using Globe.gl (Three.js):
    - Supports 3 3D Globe modes:
      1. WebGL 3D Satellite Globe (NASA Texture)
      2. 🌡️ 3D Temperature Thermal Globe View
      3. ⛈️ 3D Rain, Thunderstorm & Wind Prediction Globe View
    - Plots animated Wind & Rain Cloud Movement Trajectory Vectors across the 3D globe showing
      where rain/thunderstorms are currently active, where they are moving next, and where just dry wind is blowing.
    """
    df_yr = df_global[df_global["year"] == year].copy()
    if rain_pred_df is not None and not rain_pred_df.empty:
        df_yr = df_yr.merge(
            rain_pred_df[
                [
                    "location",
                    "end_lat",
                    "end_lon",
                    "weather_regime",
                    "icon",
                    "rain_prob_pct",
                    "rain_rate_mm_hr",
                    "wind_speed_kmh",
                    "wind_from_dir",
                    "wind_to_dir",
                    "downwind_target_region",
                    "arrival_eta",
                    "prediction_summary",
                    "color",
                ]
            ],
            on="location",
            how="left",
        )

    active_metric = "temp_c" if temperature_view_mode else ("rainfall_mm" if rain_wind_view_mode else color_metric)
    vmin = float(df_yr[active_metric].min())
    vmax = float(df_yr[active_metric].max())
    metric_title, _ = METRIC_LABELS.get(active_metric, (active_metric, "Turbo"))
    if rain_wind_view_mode:
        metric_title = "Live Rain, Thunderstorm & Wind Trajectory Prediction"

    sel_row = df_yr[df_yr["location"] == selected_location]
    if not sel_row.empty:
        focus_lat = float(sel_row.iloc[0]["lat"])
        focus_lon = float(sel_row.iloc[0]["lon"])
    else:
        focus_lat, focus_lon = 20.0, 75.0

    labels_payload = []
    rings_payload = [
        {
            "lat": focus_lat,
            "lng": focus_lon,
            "maxR": 5.5,
            "propagationSpeed": 2.2,
            "repeatPeriod": 750,
            "color": "#00f5d4",
        }
    ]
    arcs_payload = []

    for _, r in df_yr.iterrows():
        is_sel = r["location"] == selected_location
        val = float(r[active_metric])
        w_regime = str(r.get("weather_regime", "🌦️ Moderate Rain Showers"))
        w_icon = str(r.get("icon", "🌦️"))
        r_prob = int(r.get("rain_prob_pct", 65))
        r_rate = float(r.get("rain_rate_mm_hr", 5.0))
        w_spd = float(r.get("wind_speed_kmh", 28.0))
        w_from = str(r.get("wind_from_dir", "SW"))
        w_to = str(r.get("wind_to_dir", "NE"))
        target_reg = str(r.get("downwind_target_region", "Downwind Sector"))
        pred_sum = str(r.get("prediction_summary", ""))

        if rain_wind_view_mode:
            hex_col = str(r.get("color", "#38bdf8"))
            if "Just Wind" in w_regime:
                lbl_text = f"{w_icon} {r['city']} • Wind {w_spd:.0f}km/h→{w_to}"
            else:
                lbl_text = f"{w_icon} {r['city']} • Rain {r_prob}%→{w_to}"
            if is_sel:
                lbl_text = f"★ {lbl_text.upper()}"

            # Pulsing rain/thunderstorm cell rings on the 3D globe where rain probability >= 65%
            if r_prob >= 65:
                rings_payload.append(
                    {
                        "lat": float(r["lat"]),
                        "lng": float(r["lon"]),
                        "maxR": 3.5 + (r_rate / 8.0),
                        "propagationSpeed": 2.1 if "Thunderstorm" in w_regime else 1.4,
                        "repeatPeriod": 780 if "Thunderstorm" in w_regime else 1150,
                        "color": hex_col,
                    }
                )
        elif temperature_view_mode:
            hex_col = _value_to_hex_color(val, vmin, vmax, active_metric, temperature_mode=True)
            lbl_text = (
                f"★ {r['city'].upper()}, {r['country']} ({r['temp_c']}°C)"
                if is_sel
                else f"{r['city']}, {r['country']} • {r['temp_c']}°C"
            )
            rings_payload.append(
                {
                    "lat": float(r["lat"]),
                    "lng": float(r["lon"]),
                    "maxR": 3.2 + 2.5 * ((float(r["temp_c"]) - vmin) / max(1e-6, vmax - vmin)),
                    "propagationSpeed": 1.1,
                    "repeatPeriod": 1400,
                    "color": hex_col,
                }
            )
        else:
            hex_col = _value_to_hex_color(val, vmin, vmax, active_metric, temperature_mode=False)
            lbl_text = f"★ {r['city'].upper()}, {r['country']} ({w_icon})" if is_sel else f"{w_icon} {r['city']}, {r['country']}"

        # Add Animated Wind & Rain Trajectory Vector Arc showing which direction the wind is blowing the rain
        if "end_lat" in r and pd.notna(r["end_lat"]):
            arc_col = (
                ["#a855f7", "#38bdf8"]
                if "Thunderstorm" in w_regime
                else (["#0ea5e9", "#00f5d4"] if r_prob >= 60 else ["#facc15", "rgba(250,204,21,0.35)"])
            )
            if rain_wind_view_mode or is_sel or r_prob >= 75:
                arcs_payload.append(
                    {
                        "startLat": float(r["lat"]),
                        "startLng": float(r["lon"]),
                        "endLat": float(r["end_lat"]),
                        "endLng": float(r["end_lon"]),
                        "color": arc_col,
                        "stroke": 0.85 if (rain_wind_view_mode or is_sel) else 0.45,
                        "label": f"{pred_sum}",
                    }
                )

        labels_payload.append(
            {
                "name": r["location"],
                "city": r["city"],
                "country": r["country"],
                "biome": r["biome"],
                "lat": float(r["lat"]),
                "lng": float(r["lon"]),
                "val": round(val, 2),
                "temp_c": float(r["temp_c"]),
                "lst_c": float(r["lst_c"]),
                "ndvi": float(r["ndvi"]),
                "gw_depth_m": float(r["gw_depth_m"]),
                "urban_pct": float(r["urban_pct"]),
                "aqi": float(r["aqi"]),
                "risk": float(r["env_risk_index"]),
                "w_regime": w_regime,
                "r_prob": r_prob,
                "r_rate": r_rate,
                "w_spd": w_spd,
                "w_from": w_from,
                "w_to": w_to,
                "target_reg": target_reg,
                "pred_sum": pred_sum,
                "color": "#00f5d4" if is_sel else hex_col,
                "text": lbl_text,
                "size": 1.32 if is_sel else 0.88,
                "dot_radius": 0.56 if is_sel else 0.34,
                "is_selected": is_sel,
            }
        )

    hazard_html_markers = []

    if df_disasters is not None and not df_disasters.empty:
        df_dis = df_disasters.copy()
        df_dis["dist_km"] = df_dis.apply(
            lambda d: haversine_km(focus_lat, focus_lon, float(d["lat"]), float(d["lon"])), axis=1
        )
        df_dis = df_dis.sort_values("dist_km")

        if not rain_wind_view_mode:
            for _, d in df_dis.head(4).iterrows():
                h_col = HAZARD_COLOR_MAP.get(d["event_type"], "#ef4444")
                arcs_payload.append(
                    {
                        "startLat": focus_lat,
                        "startLng": focus_lon,
                        "endLat": float(d["lat"]),
                        "endLng": float(d["lon"]),
                        "color": ["#00f5d4", h_col],
                        "stroke": 0.5,
                        "label": f"{d['icon']} {d['event_type']}: {d['title']} ({int(d['dist_km']):,} km away)",
                    }
                )

        for _, d in df_dis.head(28).iterrows():
            h_col = HAZARD_COLOR_MAP.get(d["event_type"], "#ef4444")
            rings_payload.append(
                {
                    "lat": float(d["lat"]),
                    "lng": float(d["lon"]),
                    "maxR": float(d["severity_score"]) * 0.50,
                    "propagationSpeed": 1.8,
                    "repeatPeriod": 950,
                    "color": h_col,
                }
            )
            hazard_html_markers.append(
                {
                    "lat": float(d["lat"]),
                    "lng": float(d["lon"]),
                    "icon": d.get("icon", "⚠️"),
                    "event_type": d["event_type"],
                    "title": d["title"],
                    "mag": d["magnitude_label"],
                    "dist_km": int(d["dist_km"]),
                    "color": h_col,
                }
            )

    if temperature_view_mode or "Night" in globe_style:
        earth_img = "https://unpkg.com/three-globe/example/img/earth-night.jpg"
        atmo_color = "#f97316" if temperature_view_mode else "#38bdf8"
    elif "Topology" in globe_style:
        earth_img = "https://unpkg.com/three-globe/example/img/earth-topology.png"
        atmo_color = "#38bdf8"
    else:
        earth_img = "https://unpkg.com/three-globe/example/img/earth-blue-marble.jpg"
        atmo_color = "#38bdf8"

    bump_img = "https://unpkg.com/three-globe/example/img/earth-topology.png"
    bg_img = "https://unpkg.com/three-globe/example/img/night-sky.png"

    labels_json = json.dumps(labels_payload)
    rings_json = json.dumps(rings_payload)
    hazards_json = json.dumps(hazard_html_markers)
    arcs_json = json.dumps(arcs_payload)
    show_labels_js = "true" if show_labels else "false"
    auto_rotate_js = "true" if auto_rotate else "false"

    if rain_wind_view_mode:
        mode_banner = f"⛈️ 3D Global Rain, Thunderstorm & Wind-Trajectory Predictor — {selected_location}"
    elif temperature_view_mode:
        mode_banner = f"🌡️ 3D Global Temperature & Thermal Heat View — {selected_location} ({year})"
    else:
        mode_banner = f"🛰️ Live 3D Satellite Earth — {selected_location} ({year})"

    grad_css = (
        "linear-gradient(90deg, #facc15, #38bdf8, #0ea5e9, #a855f7)"
        if rain_wind_view_mode
        else (
            "linear-gradient(90deg, #3b82f6, #e2e8f0, #ef4444)"
            if (temperature_view_mode or active_metric in ("temp_c", "lst_c"))
            else "linear-gradient(90deg, #30123b, #28bbec, #a2fc3c, #fb8022, #7a0403)"
        )
    )

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        body {{
          margin: 0; padding: 0; background: #060b16; color: #f8fafc;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          overflow: hidden;
        }}
        #globeViz {{ width: 100vw; height: 615px; }}
        .hud-overlay {{
          position: absolute; top: 14px; left: 16px; z-index: 10;
          background: rgba(15, 23, 42, 0.86); backdrop-filter: blur(8px);
          border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 12px;
          padding: 10px 15px; pointer-events: none;
        }}
        .hud-title {{ font-size: 14px; font-weight: 700; color: #38bdf8; margin-bottom: 3px; }}
        .hud-sub {{ font-size: 11.5px; color: #cbd5e1; }}
        .hazard-legend {{
          position: absolute; top: 14px; right: 16px; z-index: 10;
          background: rgba(15, 23, 42, 0.88); border: 1px solid #334155;
          border-radius: 10px; padding: 8px 12px; font-size: 11.2px; line-height: 1.62;
        }}
        .legend-bar {{
          position: absolute; bottom: 16px; left: 16px; z-index: 10;
          background: rgba(15, 23, 42, 0.88); border: 1px solid #334155;
          border-radius: 10px; padding: 8px 14px; font-size: 11.3px;
        }}
        .gradient-strip {{
          width: 215px; height: 9px; border-radius: 5px; margin: 5px 0;
          background: {grad_css};
        }}
        .haz-badge {{
          font-size: 14px; cursor: pointer; user-select: none;
          filter: drop-shadow(0 0 4px rgba(0,0,0,0.9));
          transition: transform 0.15s ease;
        }}
        .haz-badge:hover {{ transform: scale(1.4); }}
      </style>
      <script src="https://unpkg.com/globe.gl"></script>
    </head>
    <body>
      <div class="hud-overlay">
        <div class="hud-title">{mode_banner}</div>
        <div class="hud-sub">Animated Arcs = Wind Direction Carrying Rain Clouds → Downwind Region</div>
      </div>
      <div class="hazard-legend">
        <div style="font-weight:700; color:#38bdf8; margin-bottom:2px;">⛈️ Rain, Wind & Hazard Legend</div>
        <div>⛈️ <span style="color:#c084fc;">Thunderstorm & Heavy Rain</span></div>
        <div>🌧️ <span style="color:#38bdf8;">Heavy / Moderate Rain Front</span></div>
        <div>💨 <span style="color:#facc15;">Just Wind Blowing (Dry Wind)</span></div>
        <div>🌋 Volcano • 🌀 Cyclone • 🌊 Flood • 🔥 Fire</div>
      </div>
      <div class="legend-bar">
        <div><b>{metric_title}</b></div>
        <div class="gradient-strip"></div>
        <div style="display:flex; justify-content:space-between; color:#94a3b8;">
          <span>💨 Dry Wind</span>
          <span>🌧️ Heavy Rain</span>
          <span>⛈️ Thunderstorm</span>
        </div>
      </div>
      <div id="globeViz"></div>

      <script>
        const labelsData = {labels_json};
        const ringsData = {rings_json};
        const hazardsData = {hazards_json};
        const arcsData = {arcs_json};
        const showLabels = {show_labels_js};

        const elem = document.getElementById('globeViz');
        const world = Globe()(elem)
          .globeImageUrl('{earth_img}')
          .bumpImageUrl('{bump_img}')
          .backgroundImageUrl('{bg_img}')
          .showAtmosphere(true)
          .atmosphereColor('{atmo_color}')
          .atmosphereAltitude(0.18)
          .ringsData(ringsData)
          .ringLat('lat')
          .ringLng('lng')
          .ringColor('color')
          .ringMaxRadius('maxR')
          .ringPropagationSpeed('propagationSpeed')
          .ringRepeatPeriod('repeatPeriod')
          .arcsData(arcsData)
          .arcStartLat('startLat')
          .arcStartLng('startLng')
          .arcEndLat('endLat')
          .arcEndLng('endLng')
          .arcColor('color')
          .arcDashLength(0.42)
          .arcDashGap(0.22)
          .arcDashAnimateTime(1400)
          .arcStroke('stroke')
          .arcAltitudeAutoScale(0.22)
          .arcLabel('label')
          .htmlElementsData(hazardsData)
          .htmlLat('lat')
          .htmlLng('lng')
          .htmlAltitude(0.01)
          .htmlElement(d => {{
            const el = document.createElement('div');
            el.className = 'haz-badge';
            el.innerHTML = d.icon;
            el.title = `[${{d.event_type}}] ${{d.title}} | ${{d.mag}} (${{d.dist_km.toLocaleString()}} km from selected place)`;
            return el;
          }});

        world
          .labelsData(labelsData)
          .labelLat('lat')
          .labelLng('lng')
          .labelText(d => showLabels ? d.text : (d.is_selected ? d.text : ''))
          .labelSize('size')
          .labelDotRadius('dot_radius')
          .labelColor('color')
          .labelResolution(2)
          .labelAltitude(0.004)
          .labelLabel(d => `
            <div style="background:rgba(15,23,42,0.96); border:1px solid ${{d.color}}; padding:10px 13px; border-radius:10px; font-size:12px; color:#f8fafc; min-width:235px;">
              <div style="font-size:13.5px; font-weight:700; color:${{d.color}}; margin-bottom:4px;">📍 ${{d.city}}, ${{d.country}}</div>
              <div style="background:rgba(56,189,248,0.15); padding:5px 8px; border-radius:6px; margin-bottom:6px; font-weight:700; color:#38bdf8;">
                ${{d.w_regime}} (Rain Chance: ${{d.r_prob}}%)
              </div>
              <div>🌧️ <b>Rain Intensity:</b> ${{d.r_rate}} mm/hr</div>
              <div>💨 <b>Wind Blowing:</b> ${{d.w_spd}} km/h (From ${{d.w_from}} → Toward ${{d.w_to}})</div>
              <div>🎯 <b>Heading Toward:</b> <span style="color:#00f5d4; font-weight:600;">${{d.target_reg}}</span></div>
              <div style="margin-top:5px; padding-top:5px; border-top:1px solid #334155; color:#cbd5e1; font-size:11px;">
                🌡️ Temp: <b>${{d.temp_c}}°C</b> | 🌿 NDVI: <b>${{d.ndvi}}</b> | 💧 GW: <b>${{d.gw_depth_m}}m</b>
              </div>
            </div>
          `);

        fetch('https://raw.githubusercontent.com/holtzy/D3-graph-gallery/master/DATA/world.geojson')
          .then(res => res.json())
          .then(countries => {{
            world
              .polygonsData(countries.features)
              .polygonCapColor(() => 'rgba(0, 0, 0, 0)')
              .polygonSideColor(() => 'rgba(0, 0, 0, 0)')
              .polygonStrokeColor(() => 'rgba(148, 163, 184, 0.35)')
              .polygonAltitude(0.002);
          }}).catch(() => {{}});

        world.pointOfView({{ lat: {focus_lat}, lng: {focus_lon}, altitude: 1.75 }}, 1300);

        world.controls().autoRotate = {auto_rotate_js};
        world.controls().autoRotateSpeed = 0.5;
        world.controls().enableDamping = true;
      </script>
    </body>
    </html>
    """
    return html


# ---------------------------------------------------------------------------
# 2. LIVE SATELLITE IMAGERY HYBRID MAP (ESRI WORLD IMAGERY + PLACE LABELS)
# ---------------------------------------------------------------------------
def build_live_satellite_map(
    df_global: pd.DataFrame,
    selected_location: str,
    year: int = 2026,
    color_metric: str = "env_risk_index",
    zoom_level: int = 9,
) -> go.Figure:
    """Renders a high-resolution Esri World Imagery Satellite Map centered on the selected location."""
    df_yr = df_global[df_global["year"] == year].copy()
    _, colorscale_name = METRIC_LABELS.get(color_metric, (color_metric, "Turbo"))
    sel_row = df_yr[df_yr["location"] == selected_location].iloc[0]

    fig = px.scatter_map(
        df_yr,
        lat="lat",
        lon="lon",
        color=color_metric,
        size="urban_pct",
        size_max=20,
        hover_name="location",
        hover_data={"country": True, "biome": True, "temp_c": True, "ndvi": True, "gw_depth_m": True},
        color_continuous_scale=colorscale_name,
        zoom=zoom_level,
        center={"lat": float(sel_row["lat"]), "lon": float(sel_row["lon"])},
        height=540,
        title=f"🛰️ Live Satellite Imagery Map — {selected_location} ({sel_row['lat']:.3f}°, {sel_row['lon']:.3f}°)",
    )

    fig.update_layout(
        map_style="white-bg",
        map_layers=[
            {
                "below": "traces",
                "sourcetype": "raster",
                "source": [
                    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                ],
            },
            {
                "below": "traces",
                "sourcetype": "raster",
                "source": [
                    "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
                ],
            },
        ],
        paper_bgcolor="#0b1120",
        font=dict(color="#e2e8f0"),
        margin=dict(l=0, r=0, t=45, b=0),
    )
    return fig


# ---------------------------------------------------------------------------
# 3. GLOBE-RELEVANT PAGE 1 CHARTS: 24H WEATHER CURVE & ACTIVE HAZARD DISTANCE RADAR
# ---------------------------------------------------------------------------
def build_hourly_weather_phone_chart(hourly_df: pd.DataFrame, location_name: str) -> go.Figure:
    """Smartphone weather-app style 24-Hour Temperature & UV Index curve for the selected location."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hourly_df["Hour"],
            y=hourly_df["Temp (°C)"],
            mode="lines+markers",
            name="Hourly Temp (°C)",
            line=dict(color="#38bdf8", width=3, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.14)",
        )
    )
    fig.add_trace(
        go.Bar(
            x=hourly_df["Hour"],
            y=hourly_df["UV Index"],
            name="UV Index",
            marker_color="rgba(250, 204, 21, 0.55)",
            yaxis="y2",
        )
    )
    fig.update_layout(
        title=dict(text=f"📱 Live 24-Hour Weather & UV Curve — {location_name}", font=dict(color="#f8fafc", size=14.5)),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=380,
        margin=dict(l=15, r=15, t=45, b=15),
        xaxis=dict(title="Local Hour (24h)", showgrid=False),
        yaxis=dict(title="Temperature (°C)", gridcolor="#1e293b"),
        yaxis2=dict(title="UV Index", overlaying="y", side="right", showgrid=False, range=[0, 14]),
        legend=dict(orientation="h", y=1.12, x=0.01),
    )
    return fig


def build_nearest_hazards_distance_chart(
    df_disasters: pd.DataFrame, center_lat: float, center_lon: float, location_name: str
) -> go.Figure:
    """Bar chart showing the closest active Volcanic Eruptions, Cyclones, Floods, Wildfires & Earthquakes."""
    df_d = df_disasters.copy()
    df_d["dist_km"] = df_d.apply(
        lambda r: haversine_km(center_lat, center_lon, float(r["lat"]), float(r["lon"])), axis=1
    )
    nearest = df_d.sort_values("dist_km").head(8).iloc[::-1]

    colors = [HAZARD_COLOR_MAP.get(t, "#ef4444") for t in nearest["event_type"]]
    fig = go.Figure(
        go.Bar(
            x=nearest["dist_km"],
            y=nearest["icon"] + " " + nearest["title"].str.slice(0, 34),
            orientation="h",
            text=nearest.apply(lambda r: f"{int(r['dist_km']):,} km • {r['event_type']}", axis=1),
            textposition="auto",
            marker=dict(color=colors, line=dict(color="#0f172a", width=1)),
        )
    )
    fig.update_layout(
        title=dict(
            text=f"🚨 Nearest Active Globe Hazards from {location_name} (Great-Circle Distance)",
            font=dict(color="#f8fafc", size=14.5),
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=380,
        margin=dict(l=15, r=15, t=45, b=15),
        xaxis=dict(title="Distance on Globe from Selected Place (km)", gridcolor="#1e293b"),
        yaxis=dict(title=""),
    )
    return fig


def build_rain_thunderstorm_wind_prediction_chart(hourly_pred_df: pd.DataFrame, location_name: str) -> go.Figure:
    """
    24-Hour Rain, Thunderstorm & Wind-Blowing Prediction Chart:
    - Shows Rain Probability (%), Rain Intensity (mm/hr), Wind Speed (km/h) & Wind Gusts (km/h)
    - Color-codes hourly bars by predicted regime:
      * Purple (#a855f7): ⛈️ Thunderstorm & Heavy Rain
      * Deep Blue (#0ea5e9): 🌧️ Heavy / Moderate Rain
      * Cyan (#38bdf8): 🌦️ Light Rain Showers
      * Golden Yellow (#facc15): 💨 Just Wind Blowing (No Rain)
      * Emerald Green (#10b981): ☀️ Calm / Dry Sky
    """
    bar_colors = []
    for reg in hourly_pred_df["Predicted Regime"]:
        if "Thunderstorm" in reg:
            bar_colors.append("#a855f7")
        elif "Heavy" in reg:
            bar_colors.append("#0ea5e9")
        elif "Light" in reg:
            bar_colors.append("#38bdf8")
        elif "Just Wind" in reg:
            bar_colors.append("#facc15")
        else:
            bar_colors.append("#10b981")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=hourly_pred_df["Hour"],
            y=hourly_pred_df["Rain Probability (%)"],
            name="Rain Probability (%)",
            marker=dict(color=bar_colors, line=dict(color="#0f172a", width=1)),
            text=hourly_pred_df["Predicted Regime"].apply(lambda s: s.split()[0]),
            textposition="outside",
            hovertext=hourly_pred_df.apply(
                lambda r: (
                    f"<b>{r['Hour']} — {r['Predicted Regime']}</b><br>"
                    f"🌧️ Rain Chance: <b>{r['Rain Probability (%)']}%</b> | Rate: <b>{r['Rain Rate (mm/hr)']} mm/hr</b><br>"
                    f"💨 Wind Speed: <b>{r['Wind Speed (km/h)']} km/h</b> (Gusts: {r['Wind Gusts (km/h)']} km/h)<br>"
                    f"🧭 Wind Pushing Clouds Toward: <b>{r['Wind Blowing Toward']}</b>"
                ),
                axis=1,
            ),
            hoverinfo="text",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hourly_pred_df["Hour"],
            y=hourly_pred_df["Wind Speed (km/h)"],
            mode="lines+markers",
            name="Wind Speed (km/h)",
            line=dict(color="#facc15", width=2.6, shape="spline"),
            yaxis="y2",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hourly_pred_df["Hour"],
            y=hourly_pred_df["Rain Rate (mm/hr)"],
            mode="lines+markers",
            name="Rain Intensity (mm/hr)",
            line=dict(color="#00f5d4", width=2.4, dash="dot"),
            yaxis="y2",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"⛈️ 24-Hour Rain, Thunderstorm vs 'Just Wind Blowing' Forecast — {location_name}",
            font=dict(color="#f8fafc", size=14.5),
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=395,
        margin=dict(l=15, r=15, t=50, b=15),
        xaxis=dict(title="Local Hour (24h)", showgrid=False),
        yaxis=dict(title="Rain Probability (%)", range=[0, 115], gridcolor="#1e293b"),
        yaxis2=dict(title="Wind (km/h) / Rain Rate (mm/hr)", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.14, x=0.01),
    )
    return fig


# ---------------------------------------------------------------------------
# 4. LIVE OCEAN & MARINE MONITORING VISUALIZATIONS (REPLACES OLD STATIC OCEAN GRAPHS)
# ---------------------------------------------------------------------------
def build_live_ocean_waves_and_currents_chart(hourly_df: pd.DataFrame, basin_name: str) -> go.Figure:
    """Live 24-Hour Wave Height (m), Swell Height (m), and Ocean Current Speed (km/h) from Open-Meteo Marine API."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hourly_df["Hour"],
            y=hourly_df["Wave Height (m)"],
            mode="lines+markers",
            name="Total Wave Height (m)",
            line=dict(color="#38bdf8", width=3, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.18)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hourly_df["Hour"],
            y=hourly_df["Swell Height (m)"],
            mode="lines",
            name="Swell Wave Height (m)",
            line=dict(color="#0ea5e9", width=2.2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hourly_df["Hour"],
            y=hourly_df["Current Speed (km/h)"],
            mode="lines+markers",
            name="Ocean Current Velocity (km/h)",
            line=dict(color="#10b981", width=2.2),
            yaxis="y2",
        )
    )
    fig.update_layout(
        title=dict(text=f"🌊 Live 24-Hour Wave Height, Swell & Ocean Current — {basin_name}", font=dict(color="#f8fafc", size=14.5)),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=390,
        margin=dict(l=15, r=15, t=45, b=15),
        xaxis=dict(title="Local Hour (24h)", showgrid=False),
        yaxis=dict(title="Wave / Swell Height (m)", gridcolor="#1e293b"),
        yaxis2=dict(title="Current Velocity (km/h)", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.12, x=0.01),
    )
    return fig


def build_live_ocean_sst_and_period_chart(hourly_df: pd.DataFrame, basin_name: str) -> go.Figure:
    """Live 24-Hour Sea Surface Temperature (SST °C) and Wave Period (seconds) telemetry."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hourly_df["Hour"],
            y=hourly_df["Sea Surface Temp (°C)"],
            mode="lines+markers",
            name="Live Sea Surface Temp (°C)",
            line=dict(color="#f97316", width=3, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(249, 115, 22, 0.14)",
        )
    )
    fig.add_trace(
        go.Bar(
            x=hourly_df["Hour"],
            y=hourly_df["Wave Period (s)"],
            name="Wave Period (seconds)",
            marker_color="rgba(56, 189, 248, 0.45)",
            yaxis="y2",
        )
    )
    fig.update_layout(
        title=dict(text=f"🌡️ Live 24-Hour Sea Surface Temperature (SST) & Wave Period — {basin_name}", font=dict(color="#f8fafc", size=14.5)),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=390,
        margin=dict(l=15, r=15, t=45, b=15),
        xaxis=dict(title="Local Hour (24h)", showgrid=False),
        yaxis=dict(title="Sea Surface Temp (°C)", gridcolor="#1e293b"),
        yaxis2=dict(title="Wave Period (s)", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.12, x=0.01),
    )
    return fig


def build_live_global_ocean_buoy_map(buoy_df: pd.DataFrame, selected_basin: str) -> go.Figure:
    """Interactive Live Global Marine Buoy Map colored by Live Sea Surface Temperature (°C) & sized by Wave Height."""
    fig = px.scatter_geo(
        buoy_df,
        lat="Lat",
        lon="Lon",
        color="Live SST (°C)",
        size="Wave Height (m)",
        size_max=22,
        hover_name="Marine Basin / Buoy",
        hover_data={
            "Live SST (°C)": True,
            "Salinity (PSU)": True,
            "pH Level": True,
            "Sea Level (+mm)": True,
            "Dissolved O₂ (mg/L)": True,
            "Wave Height (m)": True,
            "Underwater Life Possible?": True,
            "Distance (km)": True,
        },
        color_continuous_scale="Turbo",
        projection="natural earth",
        title=f"🚢 Live Global Ocean Buoy & Marine Chemistry Network (Active Basin: {selected_basin})",
    )
    fig.update_geos(
        showcoastlines=True,
        coastlinecolor="#38bdf8",
        showland=True,
        landcolor="#0f172a",
        showocean=True,
        oceancolor="#06162e",
        showcountries=True,
        countrycolor="#334155",
        bgcolor="#0b1120",
    )
    fig.update_layout(
        paper_bgcolor="#0b1120",
        font=dict(color="#e2e8f0"),
        height=440,
        margin=dict(l=5, r=5, t=45, b=5),
    )
    return fig


def build_aquatic_life_viability_gauge(score: float, water_name: str, verdict: str) -> go.Figure:
    """
    Renders a speedometer / gauge chart showing the Underwater Aquatic Life Habitability Score (0–100)
    based on Dissolved Oxygen, Salinity, pH Level, Temperature, and Euphotic Sunlight Depth.
    """
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"color": "#f8fafc", "size": 34}},
            title={
                "text": f"🐠 Underwater Life Habitability Score<br><span style='font-size:13px;color:#38bdf8'>{water_name} • {verdict}</span>",
                "font": {"color": "#f8fafc", "size": 15},
            },
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#cbd5e1"},
                "bar": {"color": "#00f5d4", "thickness": 0.32},
                "bgcolor": "#111827",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, 40], "color": "rgba(239, 68, 68, 0.35)"},
                    {"range": [40, 70], "color": "rgba(250, 204, 21, 0.35)"},
                    {"range": [70, 100], "color": "rgba(16, 185, 129, 0.38)"},
                ],
                "threshold": {
                    "line": {"color": "#ffffff", "width": 3},
                    "thickness": 0.78,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="#0b1120",
        font=dict(color="#e2e8f0"),
        height=350,
        margin=dict(l=20, r=20, t=60, b=15),
    )
    return fig


def build_underwater_depth_profile_chart(depth_df: pd.DataFrame, water_name: str) -> go.Figure:
    """
    Renders the Underwater Vertical Depth Profile (0m to 200m depth) showing Dissolved Oxygen (mg/L),
    Water Temperature (°C), and Sunlight Penetration (%) to illustrate where underwater life thrives.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=depth_df["Dissolved O₂ (mg/L)"],
            y=depth_df["Depth (m)"],
            mode="lines+markers",
            name="Dissolved O₂ (mg/L)",
            line=dict(color="#00f5d4", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=depth_df["Water Temp (°C)"],
            y=depth_df["Depth (m)"],
            mode="lines+markers",
            name="Water Temp (°C)",
            line=dict(color="#f97316", width=2.5, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=depth_df["Light Penetration (%)"] / 10.0,
            y=depth_df["Depth (m)"],
            mode="lines+markers",
            name="Sunlight Photic Zone (% / 10)",
            line=dict(color="#facc15", width=2.2, dash="dot"),
        )
    )
    fig.update_layout(
        title=dict(
            text=f"🤿 Underwater Depth Column Profile (0m–200m): Oxygen, Temp & Photic Light — {water_name}",
            font=dict(color="#f8fafc", size=14),
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=350,
        margin=dict(l=15, r=15, t=48, b=15),
        xaxis=dict(title="Concentration / Temp / Scaled Light", gridcolor="#1e293b"),
        yaxis=dict(title="Water Depth Below Surface (m)", autorange="reversed", gridcolor="#1e293b"),
        legend=dict(orientation="h", y=1.14, x=0.01),
    )
    return fig


def build_realtime_river_or_ocean_map(ro_data: dict) -> go.Figure:
    """
    Renders a REAL-TIME Interactive Satellite & Hydrological Map for ANY user-entered
    River, Ocean, Sea, or Lake:
    - Plots the COMPLETE Regional River Path / Ocean Basin Course across every city/state/country it spreads through.
    - Color-codes each river/ocean segment by its Water Quality Index (WQI: Green = Excellent/Good, Yellow = Moderate, Red = Polluted).
    - Displays Water Quality Grade (Class A/B/C/D), WQI Score, BOD, TDS, Dissolved Oxygen, pH, Salinity,
      Groundwater Depth, and Underwater Life Viability on hover.
    """
    st_df = ro_data["map_stations_df"].copy()
    is_river = "River" in ro_data["water_type"]

    # Auto-compute zoom and center from the full regional spread of the river/ocean
    lat_span = float(st_df["lat"].max() - st_df["lat"].min())
    lon_span = float(st_df["lon"].max() - st_df["lon"].min())
    max_span = max(lat_span, lon_span)
    if max_span > 22:
        zoom_lvl = 3.2
    elif max_span > 12:
        zoom_lvl = 4.1
    elif max_span > 6:
        zoom_lvl = 5.0
    else:
        zoom_lvl = 6.2

    center_lat = float(st_df["lat"].mean())
    center_lon = float(st_df["lon"].mean())

    fig = go.Figure()

    # 1. Outer Glowing River / Ocean Corridor Halo across the entire region
    fig.add_trace(
        go.Scattermap(
            lat=st_df["lat"],
            lon=st_df["lon"],
            mode="lines",
            line=dict(width=10, color="rgba(56, 189, 248, 0.28)"),
            name="Basin Corridor Spread",
            hoverinfo="skip",
        )
    )

    # 2. Segment-by-Segment Regional River Path colored by Water Quality Index (WQI)
    for i in range(len(st_df) - 1):
        seg_wqi = 0.5 * (float(st_df.iloc[i]["WQI Score"]) + float(st_df.iloc[i + 1]["WQI Score"]))
        if seg_wqi >= 80:
            seg_color = "#10b981"  # Excellent / Clean Water (Emerald Green)
        elif seg_wqi >= 65:
            seg_color = "#38bdf8"  # Good Water Quality (Cyan Blue)
        elif seg_wqi >= 52:
            seg_color = "#facc15"  # Moderate Water Quality (Amber Yellow)
        else:
            seg_color = "#ef4444"  # Polluted / Poor Water Quality (Red)

        fig.add_trace(
            go.Scattermap(
                lat=[st_df.iloc[i]["lat"], st_df.iloc[i + 1]["lat"]],
                lon=[st_df.iloc[i]["lon"], st_df.iloc[i + 1]["lon"]],
                mode="lines",
                line=dict(width=5, color=seg_color),
                name=f"Reach {i+1}→{i+2} (WQI {seg_wqi:.0f})",
                showlegend=(i == 0),
                hoverinfo="skip",
            )
        )

    # 3. Regional Waypoint & Water Quality Stations from Source to Delta/Estuary
    fig.add_trace(
        go.Scattermap(
            lat=st_df["lat"],
            lon=st_df["lon"],
            mode="markers+text",
            text=st_df.apply(lambda r: f"{r['Zone']} (WQI {r['WQI Score']:.0f})", axis=1),
            textposition="top right",
            textfont=dict(size=11, color="#f8fafc"),
            marker=dict(
                size=st_df["Marker Size"],
                color=st_df["WQI Score"],
                colorscale="RdYlGn",
                cmin=30,
                cmax=100,
                showscale=True,
                colorbar=dict(
                    title=dict(text="Water Quality (WQI)", font=dict(color="#f8fafc", size=11)),
                    tickfont=dict(color="#cbd5e1"),
                    len=0.78,
                    thickness=15,
                ),
                opacity=0.96,
            ),
            hovertext=st_df.apply(
                lambda r: (
                    f"<b>🌊 {r['Station']}</b><br>"
                    f"Coordinates: {r['lat']:.3f}°, {r['lon']:.3f}°<br>"
                    f"🏅 <b>Water Quality Grade:</b> {r['Water Quality Grade']} (WQI: <b>{r['WQI Score']}/100</b>)<br>"
                    f"🚰 <b>Water Suitability:</b> {r['Water Suitability']}<br>"
                    f"🧪 <b>pH Level:</b> {r['pH Level']} | <b>BOD:</b> {r['BOD (mg/L)']} mg/L | <b>TDS:</b> {r['TDS (mg/L)']} mg/L<br>"
                    f"🫧 <b>Dissolved Oxygen:</b> {r['Dissolved O₂ (mg/L)']} mg/L | <b>Turbidity:</b> {r['Turbidity (NTU)']} NTU<br>"
                    f"💧 <b>Groundwater Depth:</b> {r['Groundwater Depth (m)']} m | <b>Temp:</b> {r['Water Temp (°C)']} °C<br>"
                    f"🧂 <b>Salinity:</b> {r['Salinity (PSU)']} PSU | <b>Sea Level:</b> {r['Sea Level (+mm)']:+} mm<br>"
                    f"🐠 <b>Underwater Life:</b> {r['Underwater Life']}"
                ),
                axis=1,
            ),
            hoverinfo="text",
            name="Water Quality & River Course Stations",
        )
    )

    fig.update_layout(
        title=dict(
            text=(
                f"🗺️ Full Regional Path & Water Quality Map: {ro_data['name']} — "
                f"Overall WQI: {ro_data['wqi_score']}/100 ({ro_data['water_quality_grade']})"
            ),
            font=dict(color="#f8fafc", size=14.5),
        ),
        map=dict(
            style="white-bg",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom_lvl,
            layers=[
                {
                    "below": "traces",
                    "sourcetype": "raster",
                    "source": [
                        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                    ],
                },
                {
                    "below": "traces",
                    "sourcetype": "raster",
                    "source": [
                        "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
                    ],
                },
            ],
        ),
        paper_bgcolor="#0b1120",
        font=dict(color="#e2e8f0"),
        height=520,
        margin=dict(l=0, r=0, t=45, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.02,
            xanchor="left",
            x=0.02,
            bgcolor="rgba(15,23,42,0.85)",
        ),
    )
    return fig


def build_river_water_quality_profile_chart(ro_data: dict) -> go.Figure:
    """
    Plots the Longitudinal Water Quality Profile along the entire regional path of the River / Ocean
    (from Source / Upper Reach -> Middle Basin -> Estuary / Mouth), comparing:
    - Water Quality Index (WQI 0-100)
    - Dissolved Oxygen (DO mg/L)
    - Biochemical Oxygen Demand / Pollution Load (BOD mg/L)
    """
    st_df = ro_data["map_stations_df"].copy()
    short_stations = [s.split("(")[0].strip() for s in st_df["Station"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=short_stations,
            y=st_df["WQI Score"],
            name="Water Quality Index (WQI 0–100)",
            marker=dict(
                color=st_df["WQI Score"],
                colorscale="RdYlGn",
                cmin=30,
                cmax=100,
                line=dict(color="#0f172a", width=1),
            ),
            text=st_df.apply(lambda r: f"WQI {r['WQI Score']:.0f}", axis=1),
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=short_stations,
            y=st_df["Dissolved O₂ (mg/L)"],
            mode="lines+markers",
            name="Dissolved Oxygen (mg/L)",
            line=dict(color="#00f5d4", width=3),
            yaxis="y2",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=short_stations,
            y=st_df["BOD (mg/L)"],
            mode="lines+markers",
            name="Pollution Load BOD (mg/L)",
            line=dict(color="#ef4444", width=2.5, dash="dash"),
            yaxis="y2",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"🧪 Water Quality Profile Across Regional Path (Source → Mouth) — {ro_data['name']}",
            font=dict(color="#f8fafc", size=14),
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=370,
        margin=dict(l=15, r=15, t=48, b=35),
        xaxis=dict(title="Regional Path Waypoints (Upstream → Downstream)", tickangle=-15),
        yaxis=dict(title="Water Quality Index (WQI 0–100)", range=[0, 108], gridcolor="#1e293b"),
        yaxis2=dict(title="DO & BOD (mg/L)", overlaying="y", side="right", showgrid=False, range=[0, 14]),
        legend=dict(orientation="h", y=1.14, x=0.01),
    )
    return fig


# ---------------------------------------------------------------------------
# 5. EARTH TIME MACHINE (2016–2036) & MULTI-SPECTRAL SATELLITE GRID
# ---------------------------------------------------------------------------
def plot_earth_time_machine_suite(df_global: pd.DataFrame, forecasts: dict, location_name: str) -> plt.Figure:
    """6-Panel Earth Time Machine (2016–2036) for ANY user-selected place."""
    loc_df = df_global[df_global["location"] == location_name].sort_values("year")
    years = loc_df["year"].values

    fig, axes = plt.subplots(3, 2, figsize=(15.5, 13.5))
    fig.suptitle(
        f"Earth Time Machine (2016–2036): Historical, Present (2026) & AI Predictions — {location_name}",
        fontsize=14,
        fontweight="bold",
        color="#38bdf8",
        y=0.98,
    )

    def add_zones(ax):
        ax.axvline(2026, color="#facc15", linestyle="--", lw=1.5, label="Present (2026)")
        ax.axvspan(2026, 2036, color="#38bdf8", alpha=0.09, label="AI Forecast (2027–2036)")

    ax = axes[0, 0]
    fc_t = forecasts["temp_c"]
    ax.plot(years, loc_df["temp_c"], "o-", color="#f97316", lw=2, label="Air Temp (°C)")
    ax.plot(years, loc_df["lst_c"], "s--", color="#ef4444", lw=1.6, label="Land Surface Temp LST (°C)")
    ax.plot(years, fc_t["predicted_trend"], "-", color="#38bdf8", lw=2, label=f"AI Trend (R²={fc_t['r2']:.2f})")
    ax.fill_between(years, fc_t["lower_95"], fc_t["upper_95"], color="#38bdf8", alpha=0.22)
    add_zones(ax)
    ax.set_title(f"(A) Temperature & Surface Heat Trajectory — {location_name}", fontsize=11.5)
    ax.set_ylabel("Temperature (°C)")
    ax.legend(fontsize=8, loc="upper left", facecolor="#1e293b")
    ax.grid(True, alpha=0.35)

    ax = axes[0, 1]
    fc_gw = forecasts["gw_depth_m"]
    ax.plot(years, loc_df["gw_depth_m"], "o-", color="#eab308", lw=2.2, label="Water Table Depth (m)")
    ax.plot(years, fc_gw["predicted_trend"], "--", color="#f43f5e", lw=2, label=f"AI Forecast (R²={fc_gw['r2']:.2f})")
    ax.fill_between(years, fc_gw["lower_95"], fc_gw["upper_95"], color="#f43f5e", alpha=0.22)
    add_zones(ax)
    ax.invert_yaxis()
    ax.set_title("(B) Groundwater Table Depth (m below ground — Inverted Axis)", fontsize=11.5)
    ax.set_ylabel("Depth Below Surface (m)")
    ax.legend(fontsize=8, loc="lower left", facecolor="#1e293b")
    ax.grid(True, alpha=0.35)

    ax = axes[1, 0]
    fc_ndvi = forecasts["ndvi"]
    ax.plot(years, loc_df["ndvi"], "o-", color="#10b981", lw=2.2, label="NDVI (Vegetation Health)")
    ax.plot(years, loc_df["evi"], "^--", color="#34d399", lw=1.6, label="EVI (Canopy Index)")
    ax.plot(years, fc_ndvi["predicted_trend"], "-", color="#a3e635", lw=1.8, label=f"AI Trend (R²={fc_ndvi['r2']:.2f})")
    ax.fill_between(years, fc_ndvi["lower_95"], fc_ndvi["upper_95"], color="#10b981", alpha=0.20)
    add_zones(ax)
    ax.set_title("(C) Vegetation Cover & Canopy Health (NDVI / EVI)", fontsize=11.5)
    ax.set_ylabel("Vegetation Index")
    ax.legend(fontsize=8, loc="best", facecolor="#1e293b")
    ax.grid(True, alpha=0.35)

    ax = axes[1, 1]
    ax.stackplot(
        years,
        loc_df["urban_pct"],
        loc_df["forest_pct"],
        loc_df["cropland_pct"],
        loc_df["water_pct"],
        loc_df["barren_pct"],
        labels=["Urban / Built-up", "Forest / Dense Veg", "Cropland", "Water Bodies", "Barren Land"],
        colors=["#ef4444", "#10b981", "#eab308", "#3b82f6", "#a8a29e"],
        alpha=0.86,
    )
    ax.axvline(2026, color="white", linestyle="--", lw=1.8)
    ax.set_title("(D) Land Use & Land Cover (LULC %) Evolution (2016–2036)", fontsize=11.5)
    ax.set_ylabel("Share (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, loc="upper left", facecolor="#1e293b")
    ax.grid(True, alpha=0.3)

    ax = axes[2, 0]
    ax.bar(years, loc_df["gw_recharge_mm"], width=0.55, color="#38bdf8", alpha=0.85, label="Groundwater Recharge (mm)")
    ax2 = ax.twinx()
    ax2.plot(years, loc_df["soil_moisture_pct"], "o-", color="#a3e635", lw=2.2, label="Soil Moisture (%)")
    ax2.set_ylabel("Soil Moisture (%)", color="#a3e635")
    add_zones(ax)
    ax.set_title("(E) Groundwater Recharge Flux (mm) & Soil Moisture (%)", fontsize=11.5)
    ax.set_ylabel("Annual Recharge (mm)")
    ax.legend(fontsize=8, loc="upper left", facecolor="#1e293b")
    ax.grid(True, alpha=0.35)

    ax = axes[2, 1]
    ax.plot(years, loc_df["env_risk_index"], "o-", color="#ec4899", lw=2.3, label="Composite Risk Index (0–100)")
    ax.plot(years, loc_df["aqi"] / 2.5, "d--", color="#f59e0b", lw=1.7, label="Scaled Air Quality (AQI / 2.5)")
    ax3 = ax.twinx()
    ax3.plot(years, loc_df["co2_ppm"], "s-", color="#38bdf8", lw=1.7, label="Atmospheric CO₂ (ppm)")
    ax3.set_ylabel("CO₂ (ppm)", color="#38bdf8")
    add_zones(ax)
    ax.set_title("(F) Environmental Risk Index, Air Quality & Atmospheric CO₂", fontsize=11.5)
    ax.set_ylabel("Risk Score")
    ax.legend(fontsize=8, loc="upper left", facecolor="#1e293b")
    ax.grid(True, alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def plot_location_satellite_raster_grid(grid_df: pd.DataFrame, location_name: str, year: int = 2026) -> plt.Figure:
    """Renders a 4-panel multi-spectral satellite raster analysis for the selected location."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.0))
    fig.suptitle(
        f"{location_name} — Multi-Spectral Satellite Imagery & Land Cover Analysis ({year})",
        fontsize=14,
        fontweight="bold",
        color="#38bdf8",
        y=0.98,
    )

    p_ndvi = grid_df.pivot(index="lat", columns="lon", values="ndvi")
    p_ndwi = grid_df.pivot(index="lat", columns="lon", values="ndwi")
    p_lst = grid_df.pivot(index="lat", columns="lon", values="lst_c")
    p_lulc = grid_df.pivot(index="lat", columns="lon", values="lulc_code")

    extent = [grid_df["lon"].min(), grid_df["lon"].max(), grid_df["lat"].min(), grid_df["lat"].max()]

    im1 = axes[0, 0].imshow(p_ndvi.values, origin="lower", extent=extent, cmap="YlGn", aspect="auto", vmin=0.05, vmax=0.85)
    axes[0, 0].set_title(f"Sentinel-2 Vegetation Health (NDVI) — {year}", fontsize=11.5)
    axes[0, 0].set_xlabel("Longitude (°)")
    axes[0, 0].set_ylabel("Latitude (°)")
    plt.colorbar(im1, ax=axes[0, 0], label="NDVI")

    im2 = axes[0, 1].imshow(p_ndwi.values, origin="lower", extent=extent, cmap="BrBG", aspect="auto", vmin=-0.4, vmax=0.5)
    axes[0, 1].set_title(f"Surface Water & Moisture Index (NDWI) — {year}", fontsize=11.5)
    axes[0, 1].set_xlabel("Longitude (°)")
    axes[0, 1].set_ylabel("Latitude (°)")
    plt.colorbar(im2, ax=axes[0, 1], label="NDWI")

    im3 = axes[1, 0].imshow(p_lst.values, origin="lower", extent=extent, cmap="inferno", aspect="auto")
    axes[1, 0].contour(
        np.linspace(extent[0], extent[1], p_lst.shape[1]),
        np.linspace(extent[2], extent[3], p_lst.shape[0]),
        p_lst.values,
        levels=5,
        colors="white",
        alpha=0.45,
        linewidths=0.8,
    )
    axes[1, 0].set_title(f"Landsat-9 Thermal Infrared LST (°C) — {year}", fontsize=11.5)
    axes[1, 0].set_xlabel("Longitude (°)")
    axes[1, 0].set_ylabel("Latitude (°)")
    plt.colorbar(im3, ax=axes[1, 0], label="LST (°C)")

    from matplotlib.colors import ListedColormap
    lulc_cmap = ListedColormap(["#ef4444", "#10b981", "#eab308", "#3b82f6", "#a8a29e"])
    im4 = axes[1, 1].imshow(p_lulc.values, origin="lower", extent=extent, cmap=lulc_cmap, aspect="auto", vmin=-0.5, vmax=4.5)
    axes[1, 1].set_title(f"Satellite Land Use / Land Cover (LULC) Map — {year}", fontsize=11.5)
    axes[1, 1].set_xlabel("Longitude (°)")
    axes[1, 1].set_ylabel("Latitude (°)")
    cbar4 = plt.colorbar(im4, ax=axes[1, 1], ticks=[0, 1, 2, 3, 4])
    cbar4.ax.set_yticklabels(["Urban", "Forest", "Cropland", "Water", "Barren"])

    c_lat = (extent[2] + extent[3]) / 2.0
    c_lon = (extent[0] + extent[1]) / 2.0
    for ax in axes.flat:
        ax.scatter([c_lon], [c_lat], color="#00f5d4", edgecolor="black", s=55, zorder=5)
        ax.text(c_lon + 0.008, c_lat + 0.006, location_name.split(",")[0], color="white", fontsize=8.5, weight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# ---------------------------------------------------------------------------
# 6. SOIL PREDICTION, CROP SUITABILITY & REGIONAL FARMING ZONE VISUALIZATIONS
# ---------------------------------------------------------------------------
def build_regional_farming_suitability_map(soil_data: dict) -> go.Figure:
    """
    Renders a Live Esri World Imagery Satellite Map of the selected city/district (e.g., Pune District)
    showing every sub-region where agriculture & farming can be practiced (Emerald Green markers)
    vs urban built-up core where open farming is restricted (Red marker), along with Soil Type,
    pH, NPK, Organic Carbon, Irrigation Source, and Recommended Crops on hover.
    """
    z_df = soil_data["zones_df"].copy()
    center_lat = float(z_df["lat"].mean())
    center_lon = float(z_df["lon"].mean())

    lat_span = float(z_df["lat"].max() - z_df["lat"].min())
    lon_span = float(z_df["lon"].max() - z_df["lon"].min())
    zoom_lvl = 8.3 if max(lat_span, lon_span) > 0.7 else 9.4

    fig = go.Figure()

    fig.add_trace(
        go.Scattermap(
            lat=z_df["lat"],
            lon=z_df["lon"],
            mode="markers+text",
            text=z_df.apply(
                lambda r: f"🌾 {r['Zone Name'].split('(')[0].strip()} ({r['Suitability Score']:.0f}%)"
                if r["Suitability Score"] >= 55
                else f"🏙️ {r['Zone Name'].split('(')[0].strip()} (Urban)",
                axis=1,
            ),
            textposition="top right",
            textfont=dict(size=11, color="#f8fafc"),
            marker=dict(
                size=np.where(z_df["Suitability Score"] >= 55, 22, 16),
                color=z_df["Suitability Score"],
                colorscale="RdYlGn",
                cmin=15,
                cmax=100,
                showscale=True,
                colorbar=dict(
                    title=dict(text="Farming Suitability (%)", font=dict(color="#f8fafc", size=11)),
                    tickfont=dict(color="#cbd5e1"),
                    len=0.78,
                    thickness=15,
                ),
                opacity=0.95,
            ),
            hovertext=z_df.apply(
                lambda r: (
                    f"<b>🌾 {r['Zone Name']}</b><br>"
                    f"Coordinates: {r['lat']:.3f}°, {r['lon']:.3f}°<br>"
                    f"✅ <b>Can We Do Farming Here?</b> {r['Farming Suitable?']} (Score: <b>{r['Suitability Score']}/100</b>)<br>"
                    f"🪨 <b>Soil Type:</b> {r['Soil Type']}<br>"
                    f"🧪 <b>Soil pH:</b> {r['Soil pH']} | <b>Organic Carbon:</b> {r['Organic Carbon (%)']}%<br>"
                    f"🌱 <b>Available N-P-K:</b> {r['N-P-K (kg/ha)']} kg/ha | <b>Water Holding:</b> {r['Water Holding (%)']}%<br>"
                    f"💧 <b>Irrigation Source:</b> {r['Irrigation Source']}<br>"
                    f"🍇 <b>Best Suitable Crops & Plants:</b> <span style='color:#00f5d4;'>{r['Best Crops to Grow']}</span>"
                ),
                axis=1,
            ),
            hoverinfo="text",
            name="Regional Farming & Soil Zones",
        )
    )

    fig.update_layout(
        title=dict(
            text=(
                f"🚜 Where Can You Do Farming in {soil_data['location']}? — "
                f"Live Satellite Farming Zone & Soil Map (Fertility: {soil_data['fertility_score']}/100)"
            ),
            font=dict(color="#f8fafc", size=14.5),
        ),
        map=dict(
            style="white-bg",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom_lvl,
            layers=[
                {
                    "below": "traces",
                    "sourcetype": "raster",
                    "source": [
                        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                    ],
                },
                {
                    "below": "traces",
                    "sourcetype": "raster",
                    "source": [
                        "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
                    ],
                },
            ],
        ),
        paper_bgcolor="#0b1120",
        font=dict(color="#e2e8f0"),
        height=510,
        margin=dict(l=0, r=0, t=45, b=0),
    )
    return fig


def build_soil_farming_zones_bar_chart(soil_data: dict) -> go.Figure:
    """
    Compares Farming Suitability Score (0–100) and Soil Water Holding Capacity (%)
    across all agricultural sub-regions of the selected place (e.g., Junnar, Baramati, Maval,
    Purandar, Khed, Shirur, Mulshi vs Pune Central).
    """
    z_df = soil_data["zones_df"].copy()
    short_names = [s.split("(")[0].strip() for s in z_df["Zone Name"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=short_names,
            y=z_df["Suitability Score"],
            name="Farming Suitability Score (0–100)",
            marker=dict(
                color=z_df["Suitability Score"],
                colorscale="RdYlGn",
                cmin=15,
                cmax=100,
                line=dict(color="#0f172a", width=1),
            ),
            text=z_df.apply(lambda r: f"{r['Suitability Score']:.0f}%", axis=1),
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=short_names,
            y=z_df["Water Holding (%)"],
            mode="lines+markers",
            name="Soil Water Holding Capacity (%)",
            line=dict(color="#38bdf8", width=3),
        )
    )
    fig.update_layout(
        title=dict(
            text=f"🌾 Regional Farming Suitability & Soil Water Retention Across {soil_data['location']} Sub-Zones",
            font=dict(color="#f8fafc", size=14),
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=370,
        margin=dict(l=15, r=15, t=48, b=35),
        xaxis=dict(title="Sub-Regions / Talukas", tickangle=-16),
        yaxis=dict(title="Score / Capacity (%)", range=[0, 108], gridcolor="#1e293b"),
        legend=dict(orientation="h", y=1.14, x=0.01),
    )
    return fig


# ---------------------------------------------------------------------------
# 7. ML & DEEP LEARNING MODEL COMPARISON, DIAGNOSTICS & FEATURE IMPORTANCE CHARTS
# ---------------------------------------------------------------------------
def build_model_comparison_metrics_chart(comp_res: dict) -> go.Figure:
    """
    Side-by-side 2-panel Plotly chart comparing all 7 ML & Deep Learning models on:
    (Left) Independent Holdout Test R² Score (higher is better)
    (Right) Independent Holdout Test RMSE (lower is better), highlighting the Best Model in Emerald Green.
    """
    lb = comp_res["leaderboard_df"].copy()
    best_name = comp_res["best_model_name"]
    colors = ["#10b981" if m == best_name else ("#a855f7" if "MLP" in m else "#38bdf8") for m in lb["Model"]]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Test R² Accuracy Score (Higher = Better) — {comp_res['target_label']}",
            f"Test RMSE Error ({comp_res['unit']}, Lower = Better)",
        ),
        horizontal_spacing=0.14,
    )

    fig.add_trace(
        go.Bar(
            x=lb["Model"],
            y=lb["Test R²"],
            marker=dict(color=colors, line=dict(color="#0f172a", width=1)),
            text=lb["Test R²"].apply(lambda v: f"{v:.4f}"),
            textposition="outside",
            name="Test R²",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=lb["Model"],
            y=lb["Test RMSE"],
            marker=dict(color=colors, line=dict(color="#0f172a", width=1)),
            text=lb["Test RMSE"].apply(lambda v: f"{v:.3f}"),
            textposition="outside",
            name="Test RMSE",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=dict(
            text=f"🏆 ML & Deep Learning Model Comparison — Winner: {best_name} (Test R² = {comp_res['best_r2']:.4f}, RMSE = {comp_res['best_rmse']} {comp_res['unit']})",
            font=dict(color="#f8fafc", size=14),
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=400,
        margin=dict(l=20, r=20, t=72, b=75),
    )
    fig.update_xaxes(tickangle=-22, gridcolor="#1e293b")
    fig.update_yaxes(gridcolor="#1e293b")
    return fig


def build_multimodel_forecast_overlay_chart(comp_res: dict) -> go.Figure:
    """
    Interactive 2016–2036 multi-model prediction overlay comparing Deep Learning MLP,
    Gradient Boosting, Random Forest, Extra Trees, SVR-RBF, Polynomial Ridge, and the
    Weighted ML+DL Hybrid Ensemble with 95% confidence band.
    """
    traj = comp_res["trajectory_df"]
    yrs = traj["year"]
    best_name = comp_res["best_model_name"]

    palette = {
        "Weighted ML+DL Ensemble": ("#10b981", 3.4, "solid"),
        "Deep Learning MLP (ANN)": ("#a855f7", 2.4, "solid"),
        "Gradient Boosting (GBM)": ("#38bdf8", 2.2, "solid"),
        "Random Forest": ("#f59e0b", 1.9, "dash"),
        "Extra Trees": ("#fb7185", 1.7, "dot"),
        "Support Vector (SVR-RBF)": ("#22d3ee", 1.7, "dashdot"),
        "Polynomial Ridge (Deg-2)": ("#94a3b8", 1.6, "dot"),
    }

    fig = go.Figure()

    # 95% Prediction Confidence Band
    fig.add_trace(
        go.Scatter(
            x=list(yrs) + list(yrs)[::-1],
            y=list(traj["Upper 95% CI"]) + list(traj["Lower 95% CI"])[::-1],
            fill="toself",
            fillcolor="rgba(16, 185, 129, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="95% Confidence Band (Best Model)",
        )
    )

    # All candidate ML/DL curves
    for m_name, (col, lw, dash) in palette.items():
        if m_name in traj.columns:
            is_best = m_name == best_name
            fig.add_trace(
                go.Scatter(
                    x=yrs,
                    y=traj[m_name],
                    mode="lines",
                    name=f"🏆 {m_name} (Best)" if is_best else m_name,
                    line=dict(color=col, width=3.5 if is_best else lw, dash="solid" if is_best else dash),
                )
            )

    # Historical Observed / Baseline markers (2016–2026)
    hist_mask = yrs <= 2026
    fig.add_trace(
        go.Scatter(
            x=yrs[hist_mask],
            y=traj.loc[hist_mask, "Actual / Baseline"],
            mode="markers",
            name="Historical Data (2016–2026)",
            marker=dict(color="#f8fafc", size=7, line=dict(color="#0284c7", width=1.5)),
        )
    )

    fig.add_vline(x=2026, line_dash="dash", line_color="#facc15", annotation_text="2026 Present Horizon", annotation_position="top right")

    fig.update_layout(
        title=dict(
            text=f"📈 Multi-Model ML & Deep Learning Forecast Overlay (2016–2036) — {comp_res['location']} | {comp_res['target_label']}",
            font=dict(color="#f8fafc", size=14),
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=430,
        margin=dict(l=20, r=20, t=55, b=35),
        xaxis=dict(title="Year (Historical 2016–2025 | Present 2026 | AI Forecast 2027–2036)", gridcolor="#1e293b"),
        yaxis=dict(title=f"{comp_res['target_label']} ({comp_res['unit']})", gridcolor="#1e293b"),
        legend=dict(bgcolor="rgba(15,23,42,0.85)", bordercolor="#334155", borderwidth=1, font=dict(size=10.5)),
    )
    return fig


def build_actual_vs_predicted_and_residuals_chart(comp_res: dict) -> go.Figure:
    """
    2-Panel Scientific Model Diagnostic Plot for the Winning Model on the 2024–2026 Holdout Test Set:
    (Left) Actual vs. Predicted Parity Scatter with Ideal y=x Diagonal
    (Right) Prediction Residual Error Distribution Histogram
    """
    pdf = comp_res["parity_df"]
    vmin = float(min(pdf["Actual"].min(), pdf["Predicted"].min()))
    vmax = float(max(pdf["Actual"].max(), pdf["Predicted"].max()))

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Actual vs. Predicted Parity ({comp_res['best_model_name']})",
            f"Holdout Residual Error Distribution (Mean = {pdf['Residual'].mean():.3f})",
        ),
        horizontal_spacing=0.12,
    )

    fig.add_trace(
        go.Scatter(
            x=pdf["Actual"],
            y=pdf["Predicted"],
            mode="markers",
            text=pdf.apply(lambda r: f"{r['Location']} ({int(r['Year'])})<br>Actual: {r['Actual']}<br>Pred: {r['Predicted']}", axis=1),
            hoverinfo="text",
            marker=dict(color="#38bdf8", size=8, opacity=0.82, line=dict(color="#0f172a", width=0.8)),
            name="Test Samples (2024–2026)",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[vmin, vmax],
            y=[vmin, vmax],
            mode="lines",
            line=dict(color="#10b981", width=2.2, dash="dash"),
            name="Ideal Fit (y = x)",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=pdf["Residual"],
            nbinsx=18,
            marker=dict(color="#a855f7", line=dict(color="#0f172a", width=1)),
            name="Residual (Actual - Pred)",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=dict(
            text=f"🔬 Validation Diagnostics — {comp_res['best_model_name']} on {comp_res['test_samples']} Holdout Test Samples (R² = {comp_res['best_r2']:.4f})",
            font=dict(color="#f8fafc", size=14),
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=380,
        margin=dict(l=20, r=20, t=70, b=40),
        showlegend=False,
    )
    fig.update_xaxes(title_text=f"Actual ({comp_res['unit']})", row=1, col=1, gridcolor="#1e293b")
    fig.update_yaxes(title_text=f"Predicted ({comp_res['unit']})", row=1, col=1, gridcolor="#1e293b")
    fig.update_xaxes(title_text=f"Residual Error ({comp_res['unit']})", row=1, col=2, gridcolor="#1e293b")
    fig.update_yaxes(title_text="Sample Count", row=1, col=2, gridcolor="#1e293b")
    return fig


def build_feature_importance_chart(comp_res: dict) -> go.Figure:
    """Horizontal bar chart ranking the most influential physical/environmental predictors."""
    f_df = comp_res["feature_importance_df"].iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=f_df["Importance (%)"],
            y=f_df["Feature"],
            orientation="h",
            marker=dict(
                color=f_df["Importance (%)"],
                colorscale="Viridis",
                line=dict(color="#0f172a", width=0.8),
            ),
            text=f_df["Importance (%)"].apply(lambda v: f"{v:.1f}%"),
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"🧠 Feature Importance — Top Environmental Drivers Predicting {comp_res['target_label']}",
            font=dict(color="#f8fafc", size=13.5),
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=390,
        margin=dict(l=20, r=35, t=48, b=30),
        xaxis=dict(title="Relative Feature Importance (%)", gridcolor="#1e293b"),
        yaxis=dict(title="", gridcolor="#1e293b"),
    )
    return fig


def build_cross_domain_correlation_heatmap(comp_res: dict) -> go.Figure:
    """Interactive Pearson Correlation Heatmap across LULC, Climate, Soil, Groundwater, Marine & Risk."""
    corr_df = comp_res["correlation_df"]
    fig = go.Figure(
        go.Heatmap(
            z=corr_df.values,
            x=list(corr_df.columns),
            y=list(corr_df.index),
            colorscale="RdBu",
            zmin=-1.0,
            zmax=1.0,
            text=np.round(corr_df.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=9.5),
            colorbar=dict(title="Pearson r"),
        )
    )
    fig.update_layout(
        title=dict(
            text="🔗 Cross-Domain Pearson Correlation Matrix (LULC ↔ Climate ↔ Soil ↔ Groundwater ↔ Marine ↔ Risk)",
            font=dict(color="#f8fafc", size=13.5),
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=440,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(tickangle=-32),
    )
    return fig


def plot_ml_dl_comparison_publication_figure(comp_res: dict):
    """High-resolution 4-panel Matplotlib figure (220 DPI) for reports & research papers."""
    lb = comp_res["leaderboard_df"]
    traj = comp_res["trajectory_df"]
    pdf = comp_res["parity_df"]
    f_df = comp_res["feature_importance_df"].head(8).iloc[::-1]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.5), dpi=220)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle(
        f"EarthScope AI — ML & Deep Learning Model Comparison Suite | {comp_res['location']} ({comp_res['target_label']})\n"
        f"Best Model: {comp_res['best_model_name']} | Holdout Test R² = {comp_res['best_r2']:.4f} | RMSE = {comp_res['best_rmse']} {comp_res['unit']}",
        fontsize=13.5,
        fontweight="bold",
        color="#f8fafc",
        y=0.98,
    )

    # Panel A: Test R² Comparison
    ax = axes[0, 0]
    ax.set_facecolor("#111827")
    cols = ["#10b981" if m == comp_res["best_model_name"] else ("#a855f7" if "MLP" in m else "#38bdf8") for m in lb["Model"]]
    ax.barh(lb["Model"][::-1], lb["Test R²"][::-1], color=cols[::-1])
    ax.set_title("(A) Holdout Test R² Score Across 7 ML/DL Models", fontsize=11, color="#38bdf8")
    ax.set_xlabel("Test R² Score (Higher is Better)")
    ax.grid(alpha=0.2)

    # Panel B: 2016–2036 Multi-Model Forecast Overlay
    ax = axes[0, 1]
    ax.set_facecolor("#111827")
    yrs = traj["year"]
    ax.fill_between(yrs, traj["Lower 95% CI"], traj["Upper 95% CI"], color="#10b981", alpha=0.18, label="95% CI")
    ax.plot(yrs, traj["Weighted ML+DL Ensemble"], color="#10b981", lw=2.5, label="Weighted ML+DL Ensemble")
    ax.plot(yrs, traj["Deep Learning MLP (ANN)"], color="#a855f7", lw=2.0, label="Deep Learning MLP")
    ax.plot(yrs, traj["Gradient Boosting (GBM)"], color="#38bdf8", lw=1.8, linestyle="--", label="Gradient Boosting")
    ax.plot(yrs, traj["Random Forest"], color="#f59e0b", lw=1.6, linestyle=":", label="Random Forest")
    hm = yrs <= 2026
    ax.scatter(yrs[hm], traj.loc[hm, "Actual / Baseline"], color="white", s=26, zorder=5, label="Historical (2016–2026)")
    ax.axvline(2026, color="#facc15", ls="--", lw=1.2)
    ax.set_title(f"(B) 2016–2036 Multi-Model Forecast ({comp_res['location']})", fontsize=11, color="#38bdf8")
    ax.set_ylabel(comp_res["target_label"])
    ax.legend(fontsize=8, facecolor="#0f172a")
    ax.grid(alpha=0.2)

    # Panel C: Actual vs Predicted Parity
    ax = axes[1, 0]
    ax.set_facecolor("#111827")
    ax.scatter(pdf["Actual"], pdf["Predicted"], color="#38bdf8", alpha=0.8, edgecolors="#0f172a", s=38)
    lo = min(pdf["Actual"].min(), pdf["Predicted"].min())
    hi = max(pdf["Actual"].max(), pdf["Predicted"].max())
    ax.plot([lo, hi], [lo, hi], color="#10b981", ls="--", lw=2.0, label="Ideal y = x")
    ax.set_title(f"(C) Actual vs. Predicted Parity — {comp_res['best_model_name']}", fontsize=11, color="#38bdf8")
    ax.set_xlabel(f"Actual ({comp_res['unit']})")
    ax.set_ylabel(f"Predicted ({comp_res['unit']})")
    ax.legend(fontsize=8.5, facecolor="#0f172a")
    ax.grid(alpha=0.2)

    # Panel D: Top Feature Importance
    ax = axes[1, 1]
    ax.set_facecolor("#111827")
    ax.barh(f_df["Feature"], f_df["Importance (%)"], color="#f59e0b")
    ax.set_title(f"(D) Top Driving Features for {comp_res['target_label']}", fontsize=11, color="#38bdf8")
    ax.set_xlabel("Relative Importance (%)")
    ax.grid(alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    return fig
