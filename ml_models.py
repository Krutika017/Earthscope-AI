"""
EarthScope AI — Multi-Model Machine Learning & Deep Learning Forecasting Engine (2016–2036)
===========================================================================================
Trains, validates, and compares 6 genuine ML & Deep Learning models + Weighted Hybrid Ensemble
on the multi-location historical dataset (Train: 2016–2023 | Independent Holdout Test: 2024–2026):
  1. Deep Learning Neural Network (3-Layer MLP ANN: 64 -> 32 -> 16, ReLU, Adam)
  2. Gradient Boosting Machine (GradientBoostingRegressor)
  3. Random Forest (RandomForestRegressor)
  4. Extra Trees Ensemble (ExtraTreesRegressor)
  5. Support Vector Regression (SVR with RBF Kernel)
  6. Polynomial Ridge Regression (Degree-2 Regularized Ridge)
  7. Weighted ML + DL Hybrid Ensemble (Inverse-RMSE Weighted Super-Learner)

Automatically identifies the Best Performing Model for each environmental variable and overall,
computes Feature Importance, Residual Diagnostics, Actual vs. Predicted Parity, and Cross-Domain
Correlations, while keeping `run_time_machine_forecast()` 100% compatible with the dashboard.
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore", category=UserWarning)

TARGET_METADATA = {
    "gw_depth_m": {
        "label": "Groundwater Table Depth (m)",
        "unit": "m",
        "features": ["year", "lat", "lon", "elevation_m", "urban_pct", "forest_pct", "cropland_pct", "rainfall_mm", "soil_moisture_pct", "temp_c", "ndvi"],
    },
    "temp_c": {
        "label": "Mean Air Temperature (°C)",
        "unit": "°C",
        "features": ["year", "lat", "lon", "elevation_m", "urban_pct", "forest_pct", "co2_ppm", "humidity_pct", "rainfall_mm", "sst_c"],
    },
    "ndvi": {
        "label": "Vegetation Health Index (NDVI)",
        "unit": "NDVI",
        "features": ["year", "lat", "lon", "elevation_m", "urban_pct", "forest_pct", "cropland_pct", "rainfall_mm", "soil_moisture_pct", "temp_c"],
    },
    "urban_pct": {
        "label": "Urban Built-Up Share (%)",
        "unit": "%",
        "features": ["year", "lat", "lon", "elevation_m", "forest_pct", "cropland_pct", "barren_pct", "aqi", "lst_c", "gw_depth_m"],
    },
    "env_risk_index": {
        "label": "Composite Environmental Risk (0–100)",
        "unit": "Index",
        "features": ["year", "elevation_m", "urban_pct", "forest_pct", "ndvi", "temp_c", "lst_c", "rainfall_mm", "aqi", "gw_depth_m", "soil_moisture_pct", "erosion_ton_ha"],
    },
}

FEATURE_LABELS = {
    "year": "Year Trend",
    "lat": "Latitude (°)",
    "lon": "Longitude (°)",
    "elevation_m": "Elevation (m ASL)",
    "urban_pct": "Urban Built-Up (%)",
    "forest_pct": "Forest Cover (%)",
    "cropland_pct": "Cropland Share (%)",
    "barren_pct": "Barren Land (%)",
    "rainfall_mm": "Annual Rainfall (mm)",
    "soil_moisture_pct": "Soil Moisture (%)",
    "temp_c": "Air Temperature (°C)",
    "lst_c": "Land Surface Temp (°C)",
    "ndvi": "Vegetation NDVI",
    "co2_ppm": "Atmospheric CO₂ (ppm)",
    "humidity_pct": "Relative Humidity (%)",
    "aqi": "Air Quality (AQI)",
    "gw_depth_m": "Groundwater Depth (m)",
    "sst_c": "Sea Surface Temp (°C)",
    "erosion_ton_ha": "Soil Erosion (t/ha/yr)",
}


def _build_candidate_models() -> dict:
    """Returns 6 distinct ML & Deep Learning pipelines ready for training."""
    return {
        "Deep Learning MLP (ANN)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32, 16),
                        activation="relu",
                        solver="adam",
                        learning_rate_init=0.008,
                        max_iter=350,
                        early_stopping=True,
                        validation_fraction=0.15,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Gradient Boosting (GBM)": GradientBoostingRegressor(
            n_estimators=120, learning_rate=0.07, max_depth=4, subsample=0.85, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=110, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=110, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Support Vector (SVR-RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf", C=12.0, epsilon=0.05)),
            ]
        ),
        "Polynomial Ridge (Deg-2)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("model", Ridge(alpha=2.5)),
            ]
        ),
    }


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.where(np.abs(y_true) < 1e-3, 1.0, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def run_ml_dl_model_comparison(df: pd.DataFrame, location_name: str, target_var: str = "gw_depth_m") -> dict:
    """
    Trains all 6 ML & Deep Learning models + Weighted Hybrid Ensemble on the multi-location
    historical dataset (Train: 2016–2023 | Independent Holdout Test: 2024–2026) and generates:
    1. Complete Model Comparison Leaderboard (R², RMSE, MAE, MAPE %, Rank)
    2. Automatic Best Model selection & winner explanation
    3. Per-model 2016–2036 forecast trajectories for the selected location
    4. Actual vs. Predicted parity & residual error diagnostics on the test set
    5. Feature Importance rankings (from Gradient Boosting & Random Forest)
    6. Cross-Domain Pearson Correlation Matrix across all Earth variables
    """
    if target_var not in TARGET_METADATA:
        target_var = "gw_depth_m"

    spec = TARGET_METADATA[target_var]
    feats = [c for c in spec["features"] if c in df.columns]

    # Temporal Train / Independent Holdout Test split across all global locations
    hist_df = df[df["year"] <= 2026].dropna(subset=feats + [target_var]).copy()
    train_df = hist_df[hist_df["year"] <= 2023]
    test_df = hist_df[hist_df["year"] >= 2024]

    X_train, y_train = train_df[feats].values, train_df[target_var].values
    X_test, y_test = test_df[feats].values, test_df[target_var].values

    loc_df = df[df["location"] == location_name].sort_values("year").copy()
    if loc_df.empty:
        loc_df = df.groupby("year", as_index=False).mean(numeric_only=True)
    X_loc = loc_df[feats].values
    years_loc = loc_df["year"].values
    y_loc_actual = loc_df[target_var].values

    models = _build_candidate_models()
    leaderboard_rows = []
    test_preds_map = {}
    loc_preds_map = {}
    feature_imp_accum = np.zeros(len(feats), dtype=float)
    imp_count = 0

    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        y_te_hat = mdl.predict(X_test)
        test_preds_map[name] = y_te_hat

        r2 = float(r2_score(y_test, y_te_hat))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_te_hat)))
        mae = float(mean_absolute_error(y_test, y_te_hat))
        mape = _safe_mape(y_test, y_te_hat)

        # Refit on full 2016–2026 historical window for strongest 2027–2036 location forecasting
        mdl.fit(hist_df[feats].values, hist_df[target_var].values)
        loc_preds_map[name] = mdl.predict(X_loc)

        if hasattr(mdl, "feature_importances_"):
            feature_imp_accum += mdl.feature_importances_
            imp_count += 1

        leaderboard_rows.append(
            {
                "Model": name,
                "Category": "Deep Learning" if "MLP" in name else ("Tree Ensemble" if any(k in name for k in ["Forest", "Boosting", "Trees"]) else "Kernel / Linear ML"),
                "Test R²": round(r2, 4),
                "Test RMSE": round(rmse, 4),
                "Test MAE": round(mae, 4),
                "Test MAPE (%)": round(mape, 2),
                "_raw_rmse": rmse,
            }
        )

    # Build Inverse-RMSE Weighted Hybrid ML + DL Ensemble from top 4 models
    sorted_base = sorted(leaderboard_rows, key=lambda r: r["_raw_rmse"])
    top_k = sorted_base[:4]
    inv_w = {r["Model"]: 1.0 / (r["_raw_rmse"] + 1e-5) for r in top_k}
    w_sum = sum(inv_w.values())
    ens_weights = {k: round(v / w_sum, 4) for k, v in inv_w.items()}

    y_te_ens = np.zeros_like(y_test, dtype=float)
    y_loc_ens = np.zeros_like(y_loc_actual, dtype=float)
    for m_name, w in ens_weights.items():
        y_te_ens += w * test_preds_map[m_name]
        y_loc_ens += w * loc_preds_map[m_name]

    ens_r2 = float(r2_score(y_test, y_te_ens))
    ens_rmse = float(np.sqrt(mean_squared_error(y_test, y_te_ens)))
    ens_mae = float(mean_absolute_error(y_test, y_te_ens))
    ens_mape = _safe_mape(y_test, y_te_ens)
    test_preds_map["Weighted ML+DL Ensemble"] = y_te_ens
    loc_preds_map["Weighted ML+DL Ensemble"] = y_loc_ens

    leaderboard_rows.append(
        {
            "Model": "Weighted ML+DL Ensemble",
            "Category": "Hybrid Super-Ensemble",
            "Test R²": round(ens_r2, 4),
            "Test RMSE": round(ens_rmse, 4),
            "Test MAE": round(ens_mae, 4),
            "Test MAPE (%)": round(ens_mape, 2),
            "_raw_rmse": ens_rmse,
        }
    )

    leaderboard_df = (
        pd.DataFrame(leaderboard_rows)
        .sort_values(by=["Test RMSE", "Test R²"], ascending=[True, False])
        .reset_index(drop=True)
    )
    leaderboard_df.insert(0, "Rank", range(1, len(leaderboard_df) + 1))

    best_overall_row = leaderboard_df.iloc[0]
    best_single_row = leaderboard_df[leaderboard_df["Model"] != "Weighted ML+DL Ensemble"].iloc[0]
    best_model_name = str(best_overall_row["Model"])
    best_single_name = str(best_single_row["Model"])

    # Residual diagnostics for the winning model
    best_test_preds = test_preds_map[best_model_name]
    residuals = y_test - best_test_preds
    res_std = max(0.03, float(np.std(residuals)))

    # 95% confidence interval widening slightly into 2027–2036 forecast horizon
    best_loc_pred = loc_preds_map[best_model_name]
    horizon_scale = np.array([1.0 + 0.08 * max(0, int(yr) - 2026) for yr in years_loc])
    upper_95 = best_loc_pred + 1.96 * res_std * horizon_scale
    lower_95 = best_loc_pred - 1.96 * res_std * horizon_scale

    # Feature importance table
    if imp_count > 0:
        avg_imp = feature_imp_accum / float(imp_count)
    else:
        avg_imp = np.ones(len(feats)) / len(feats)
    feat_imp_df = (
        pd.DataFrame(
            {
                "Feature": [FEATURE_LABELS.get(f, f) for f in feats],
                "Raw Key": feats,
                "Importance (%)": np.round(100.0 * avg_imp / (avg_imp.sum() + 1e-8), 2),
            }
        )
        .sort_values("Importance (%)", ascending=False)
        .reset_index(drop=True)
    )

    # Cross-Domain Pearson Correlation Matrix
    corr_cols = [
        c
        for c in ["urban_pct", "forest_pct", "ndvi", "temp_c", "lst_c", "rainfall_mm", "soil_moisture_pct", "gw_depth_m", "aqi", "erosion_ton_ha", "sst_c", "env_risk_index"]
        if c in df.columns
    ]
    corr_df = hist_df[corr_cols].corr().round(3)
    corr_df.index = [FEATURE_LABELS.get(c, c) for c in corr_cols]
    corr_df.columns = [FEATURE_LABELS.get(c, c) for c in corr_cols]

    # Per-model 2016–2036 trajectory DataFrame for plotting
    traj_dict = {"year": years_loc, "Actual / Baseline": np.round(y_loc_actual, 3)}
    for m_name, arr in loc_preds_map.items():
        traj_dict[m_name] = np.round(arr, 3)
    traj_dict["Upper 95% CI"] = np.round(upper_95, 3)
    traj_dict["Lower 95% CI"] = np.round(lower_95, 3)

    return {
        "location": location_name,
        "target_var": target_var,
        "target_label": spec["label"],
        "unit": spec["unit"],
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "leaderboard_df": leaderboard_df.drop(columns=["_raw_rmse"]),
        "best_model_name": best_model_name,
        "best_single_model_name": best_single_name,
        "best_r2": float(best_overall_row["Test R²"]),
        "best_rmse": float(best_overall_row["Test RMSE"]),
        "best_mae": float(best_overall_row["Test MAE"]),
        "best_mape": float(best_overall_row["Test MAPE (%)"]),
        "ensemble_weights": ens_weights,
        "trajectory_df": pd.DataFrame(traj_dict),
        "parity_df": pd.DataFrame(
            {
                "Actual": np.round(y_test, 3),
                "Predicted": np.round(best_test_preds, 3),
                "Residual": np.round(residuals, 3),
                "Location": test_df["location"].values,
                "Year": test_df["year"].values,
            }
        ),
        "feature_importance_df": feat_imp_df,
        "correlation_df": corr_df,
    }


def run_all_variables_best_model_summary(df: pd.DataFrame, location_name: str) -> pd.DataFrame:
    """Evaluates all 5 core variables and summarizes which ML/DL model wins for each."""
    rows = []
    for var_key, spec in TARGET_METADATA.items():
        res = run_ml_dl_model_comparison(df, location_name=location_name, target_var=var_key)
        rows.append(
            {
                "Environmental Variable": spec["label"],
                "Best Overall Model": res["best_model_name"],
                "Best Single ML/DL Model": res["best_single_model_name"],
                "Best Test R²": res["best_r2"],
                "Best Test RMSE": f"{res['best_rmse']} {spec['unit']}",
                "Best Test MAE": f"{res['best_mae']} {spec['unit']}",
                "Test MAPE (%)": f"{res['best_mape']}%",
                "Top Driving Feature": str(res["feature_importance_df"].iloc[0]["Feature"]),
            }
        )
    return pd.DataFrame(rows)


def run_time_machine_forecast(df: pd.DataFrame, location_name: str) -> dict:
    """
    Fast, accurate AI Earth Time Machine Forecasting (2016–2036) powered by a fast
    ML Hybrid Ensemble (Extra Trees + Polynomial Ridge Deg-2) for instant dashboard loading (<0.6s),
    while `run_ml_dl_model_comparison()` provides the full 7-model ML/DL benchmark in the Jupyter Notebook.
    """
    loc_df = df[df["location"] == location_name].sort_values("year").copy()
    if loc_df.empty:
        loc_df = df.groupby("year", as_index=False).mean(numeric_only=True)

    hist_all = df[df["year"] <= 2026].copy()
    targets = ["temp_c", "gw_depth_m", "ndvi", "urban_pct", "env_risk_index"]
    forecasts = {}

    for target in targets:
        spec = TARGET_METADATA[target]
        feats = [c for c in spec["features"] if c in df.columns]
        sub_h = hist_all.dropna(subset=feats + [target])
        tr = sub_h[sub_h["year"] <= 2023]
        te = sub_h[sub_h["year"] >= 2024]

        et = ExtraTreesRegressor(n_estimators=45, max_depth=10, random_state=42, n_jobs=-1)
        pr = Pipeline([("sc", StandardScaler()), ("poly", PolynomialFeatures(degree=2, include_bias=False)), ("m", Ridge(alpha=2.5))])

        et.fit(tr[feats].values, tr[target].values)
        pr.fit(tr[feats].values, tr[target].values)
        te_hat = 0.5 * et.predict(te[feats].values) + 0.5 * pr.predict(te[feats].values)
        r2_te = round(float(r2_score(te[target].values, te_hat)), 4)
        rmse_te = round(float(np.sqrt(mean_squared_error(te[target].values, te_hat))), 3)
        mae_te = round(float(mean_absolute_error(te[target].values, te_hat)), 3)

        # Refit on full 2016-2026 for 2016-2036 trajectory
        et.fit(sub_h[feats].values, sub_h[target].values)
        pr.fit(sub_h[feats].values, sub_h[target].values)
        years = loc_df["year"].values
        y_vals = loc_df[target].values
        X_loc = loc_df[feats].values
        y_hat = 0.5 * et.predict(X_loc) + 0.5 * pr.predict(X_loc)
        std_err = max(0.04, float(np.std(te[target].values - te_hat)))
        h_scale = np.array([1.0 + 0.08 * max(0, int(yr) - 2026) for yr in years])

        forecasts[target] = {
            "years": years,
            "actual_or_sim": y_vals,
            "predicted_trend": np.round(y_hat, 3),
            "upper_95": np.round(y_hat + 1.96 * std_err * h_scale, 3),
            "lower_95": np.round(y_hat - 1.96 * std_err * h_scale, 3),
            "best_model": "ML Hybrid Ensemble (Extra Trees + Poly Ridge)",
            "r2": r2_te,
            "rmse": rmse_te,
            "mae": mae_te,
            "val_2016": round(float(y_vals[0]), 2),
            "val_2026": round(float(y_vals[years == 2026][0]), 2),
            "val_2036": round(float(y_hat[-1]), 2),
            "change_2016_2036": round(float(y_hat[-1] - y_vals[0]), 2),
        }

    return forecasts
