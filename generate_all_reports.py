"""
EarthScope AI — Clean Standalone Report, Calendar Day, River/Ocean & Aquatic Life Generator
===========================================================================================
Exports the visualization suite including:
- Calendar Particular-Day Environmental Observations
- River & Ocean Groundwater + Marine Chemistry + Underwater Aquatic Life Viability Gauge & Depth Profile
- Live WebGL 3D Satellite Globe & 3D Temperature Thermal Globe View
- Live Ocean Monitoring (Waves, Swell, Currents, Sea Level, Salinity PSU, pH, Dissolved Oxygen)
"""

import os
from datetime import date
from data_engine import (
    generate_global_earth_time_machine_dataset,
    fetch_google_style_place_profile,
    fetch_calendar_day_observations,
    fetch_live_ocean_monitoring,
    analyze_river_or_ocean_query,
    predict_global_rain_thunderstorm_and_wind,
    fetch_selected_place_live_rain_wind_prediction,
    predict_soil_and_regional_farming_zones,
    generate_location_spatial_grid,
    fetch_live_global_disasters,
)
from ml_models import (
    run_time_machine_forecast,
    run_ml_dl_model_comparison,
    run_all_variables_best_model_summary,
)
from visualizations import (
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
    build_model_comparison_metrics_chart,
    build_multimodel_forecast_overlay_chart,
    build_actual_vs_predicted_and_residuals_chart,
    build_feature_importance_chart,
    build_cross_domain_correlation_heatmap,
    plot_ml_dl_comparison_publication_figure,
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main(default_place: str = "Tokyo, Japan", default_water_body: str = "Ganges (Ganga) River Basin"):
    print("=" * 80)
    print("🌍 EARTHSCOPE AI — CALENDAR DAY, RIVER/OCEAN & UNDERWATER LIFE VIABILITY SUITE")
    print("=" * 80)

    for fname in os.listdir(OUTPUT_DIR):
        fpath = os.path.join(OUTPUT_DIR, fname)
        if os.path.isfile(fpath):
            os.remove(fpath)

    df_global = generate_global_earth_time_machine_dataset()
    disasters_df = fetch_live_global_disasters()
    disasters_df.to_csv(os.path.join(OUTPUT_DIR, "live_global_disasters.csv"), index=False)

    loc_row = df_global[(df_global["location"] == default_place) & (df_global["year"] == 2026)].iloc[0]
    day_obs = fetch_calendar_day_observations(date(2026, 11, 29), loc_row)
    live_ocean = fetch_live_ocean_monitoring(float(loc_row["lat"]), float(loc_row["lon"]), default_place)
    river_ocean_res = analyze_river_or_ocean_query(default_water_body)
    forecasts = run_time_machine_forecast(df_global, location_name=default_place)

    print(
        f"[1/4] Calendar Day ({day_obs['date_str']} @ {default_place}): "
        f"Temp {day_obs['temp_c']}°C | LST {day_obs['lst_c']}°C | Soil Moisture {day_obs['soil_moisture_pct']}% | GW {day_obs['gw_depth_m']}m"
    )
    print(
        f"[2/4] Live Ocean Chemistry ({live_ocean['basin_name']}): "
        f"SST {live_ocean['current']['sst_c']}°C | Salinity {live_ocean['current']['salinity_psu']} PSU | "
        f"pH {live_ocean['current']['ph_level']} | Sea Level +{live_ocean['current']['sea_level_anomaly_mm']}mm"
    )
    print(
        f"[3/4] River/Ocean Explorer ({river_ocean_res['name']}): "
        f"GW Depth {river_ocean_res['gw_depth_m']}m | DO {river_ocean_res['dissolved_o2_mgl']} mg/L | "
        f"Underwater Life: {river_ocean_res['aquatic_life_possible']} ({river_ocean_res['aquatic_life_score']}/100)"
    )

    loc_grid = generate_location_spatial_grid(
        center_lat=float(loc_row["lat"]),
        center_lon=float(loc_row["lon"]),
        base_elev=float(loc_row["elevation_m"]),
        base_ndvi=float(loc_row["ndvi"]),
        base_temp=float(loc_row["temp_c"]),
        base_gw=float(loc_row["gw_depth_m"]),
        year=2026,
    )

    print("[4/4] Exporting Charts, 3D Globes, Underwater Life Gauge & Depth Profiles...")
    fig_tm = plot_earth_time_machine_suite(df_global, forecasts, location_name=default_place)
    fig_tm.savefig(os.path.join(OUTPUT_DIR, "01_earth_time_machine_2016_2036.png"), dpi=220, bbox_inches="tight")

    fig_ras = plot_location_satellite_raster_grid(loc_grid, location_name=default_place, year=2026)
    fig_ras.savefig(os.path.join(OUTPUT_DIR, "02_satellite_multispectral_lulc_grid.png"), dpi=220, bbox_inches="tight")

    webgl_sat_html = build_webgl_satellite_globe_html(
        df_global=df_global,
        df_disasters=disasters_df,
        selected_location=default_place,
        year=2026,
        color_metric="env_risk_index",
        globe_style="Satellite Day (Blue Marble)",
        show_labels=True,
        auto_rotate=True,
        temperature_view_mode=False,
    )
    with open(os.path.join(OUTPUT_DIR, "03_live_webgl_3d_satellite_globe.html"), "w", encoding="utf-8") as f:
        f.write(webgl_sat_html)

    webgl_temp_html = build_webgl_satellite_globe_html(
        df_global=df_global,
        df_disasters=disasters_df,
        selected_location=default_place,
        year=2026,
        color_metric="temp_c",
        globe_style="Satellite Night City Lights",
        show_labels=True,
        auto_rotate=True,
        temperature_view_mode=True,
    )
    with open(os.path.join(OUTPUT_DIR, "04_live_3d_temperature_thermal_globe.html"), "w", encoding="utf-8") as f:
        f.write(webgl_temp_html)

    fig_oc_waves = build_live_ocean_waves_and_currents_chart(live_ocean["hourly_df"], basin_name=live_ocean["basin_name"])
    fig_oc_waves.write_html(os.path.join(OUTPUT_DIR, "05_live_ocean_waves_and_currents_24h.html"))

    fig_oc_sst = build_live_ocean_sst_and_period_chart(live_ocean["hourly_df"], basin_name=live_ocean["basin_name"])
    fig_oc_sst.write_html(os.path.join(OUTPUT_DIR, "06_live_ocean_sst_and_period_24h.html"))

    fig_oc_buoys = build_live_global_ocean_buoy_map(live_ocean["buoy_df"], selected_basin=live_ocean["basin_name"])
    fig_oc_buoys.write_html(os.path.join(OUTPUT_DIR, "07_live_global_ocean_buoy_network.html"))

    fig_life_gauge = build_aquatic_life_viability_gauge(
        score=river_ocean_res["aquatic_life_score"],
        water_name=river_ocean_res["name"],
        verdict=river_ocean_res["aquatic_life_possible"],
    )
    fig_life_gauge.write_html(os.path.join(OUTPUT_DIR, "08_underwater_life_habitability_gauge.html"))

    fig_depth = build_underwater_depth_profile_chart(
        river_ocean_res["depth_profile_df"], water_name=river_ocean_res["name"]
    )
    fig_depth.write_html(os.path.join(OUTPUT_DIR, "09_underwater_depth_column_profile.html"))

    fig_ro_map = build_realtime_river_or_ocean_map(river_ocean_res)
    fig_ro_map.write_html(os.path.join(OUTPUT_DIR, "10_realtime_river_or_ocean_satellite_map.html"))

    fig_wqi_prof = build_river_water_quality_profile_chart(river_ocean_res)
    fig_wqi_prof.write_html(os.path.join(OUTPUT_DIR, "11_river_regional_water_quality_profile.html"))

    global_rain_df = predict_global_rain_thunderstorm_and_wind(df_global, year=2026)
    place_rain_pred = fetch_selected_place_live_rain_wind_prediction(
        float(loc_row["lat"]), float(loc_row["lon"]), default_place, global_rain_df
    )
    webgl_rain_html = build_webgl_satellite_globe_html(
        df_global=df_global,
        df_disasters=disasters_df,
        selected_location=default_place,
        year=2026,
        color_metric="rainfall_mm",
        globe_style="Satellite Day (Blue Marble)",
        show_labels=True,
        auto_rotate=True,
        temperature_view_mode=False,
        rain_wind_view_mode=True,
        rain_pred_df=global_rain_df,
    )
    with open(os.path.join(OUTPUT_DIR, "12_live_3d_rain_thunderstorm_wind_globe.html"), "w", encoding="utf-8") as f:
        f.write(webgl_rain_html)

    fig_rain_chart = build_rain_thunderstorm_wind_prediction_chart(
        place_rain_pred["hourly_prediction_df"], location_name=default_place
    )
    fig_rain_chart.write_html(os.path.join(OUTPUT_DIR, "13_24h_rain_thunderstorm_vs_wind_forecast.html"))

    pune_row = df_global[(df_global["city"] == "Pune") & (df_global["year"] == 2026)].iloc[0]
    pune_soil = predict_soil_and_regional_farming_zones(pune_row, year=2026)
    fig_pune_farm_map = build_regional_farming_suitability_map(pune_soil)
    fig_pune_farm_map.write_html(os.path.join(OUTPUT_DIR, "14_pune_regional_farming_and_soil_map.html"))

    fig_pune_farm_bar = build_soil_farming_zones_bar_chart(pune_soil)
    fig_pune_farm_bar.write_html(os.path.join(OUTPUT_DIR, "15_pune_soil_farming_suitability_chart.html"))

    # Export ML & Deep Learning Model Comparison Suite & Best-Model Leaderboard
    pune_name = str(pune_row["location"])
    ml_comp = run_ml_dl_model_comparison(df_global, location_name=pune_name, target_var="gw_depth_m")
    all_best_df = run_all_variables_best_model_summary(df_global, location_name=pune_name)
    ml_comp["leaderboard_df"].to_csv(os.path.join(OUTPUT_DIR, "ml_dl_model_leaderboard_groundwater.csv"), index=False)
    all_best_df.to_csv(os.path.join(OUTPUT_DIR, "ml_dl_best_model_across_all_variables.csv"), index=False)

    fig_ml_pub = plot_ml_dl_comparison_publication_figure(ml_comp)
    fig_ml_pub.savefig(os.path.join(OUTPUT_DIR, "16_ml_dl_model_comparison_suite.png"), dpi=220, bbox_inches="tight")

    build_model_comparison_metrics_chart(ml_comp).write_html(
        os.path.join(OUTPUT_DIR, "17_ml_dl_model_comparison_bars.html")
    )
    build_multimodel_forecast_overlay_chart(ml_comp).write_html(
        os.path.join(OUTPUT_DIR, "18_multimodel_forecast_overlay.html")
    )
    build_actual_vs_predicted_and_residuals_chart(ml_comp).write_html(
        os.path.join(OUTPUT_DIR, "19_parity_and_residuals.html")
    )
    build_feature_importance_chart(ml_comp).write_html(
        os.path.join(OUTPUT_DIR, "20_feature_importance.html")
    )
    build_cross_domain_correlation_heatmap(ml_comp).write_html(
        os.path.join(OUTPUT_DIR, "21_cross_domain_correlation_heatmap.html")
    )

    print(f"[ML/DL] Best Model for Groundwater ({pune_name}): {ml_comp['best_model_name']} | Test R² = {ml_comp['best_r2']} | RMSE = {ml_comp['best_rmse']} m")
    print(f"Completed! All outputs saved to: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
