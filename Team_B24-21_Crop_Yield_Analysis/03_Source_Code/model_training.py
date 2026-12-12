"""
model_training.py
-----------------
Trains and evaluates supervised regression models (Linear Regression, Random Forest Regressor,
and XGBoost Regressor) on leakage-free engineered features to predict crop Yield (Tonnes/Hectare).
Saves results to `05_Model_Results/evaluation_metrics.csv` and `05_Model_Results/model_results.txt`.
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from data_preprocessing import engineer_features

SEED = 42

CATEGORICAL_FEATURES = ["State", "Season", "Crop", "Crop_Category"]
NUMERICAL_FEATURES = [
    "Crop_Year",
    "Years_Since_2005",
    "Area",
    "Log_Area",
    "Annual_Rainfall",
    "Fertilizer",
    "Log_Fertilizer",
    "Pesticide",
    "Log_Pesticide",
    "Fertilizer_per_Hectare",
    "Pesticide_per_Hectare",
    "Input_Intensity",
]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def train_and_evaluate_models(
    cleaned_path: Path | None = None,
    results_dir: Path | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    project_root = Path(__file__).resolve().parent.parent
    if cleaned_path is None:
        cleaned_path = project_root / "01_Dataset" / "cleaned_dataset.csv"
    if results_dir is None:
        results_dir = project_root / "05_Model_Results"
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cleaned_path)
    feat_df = engineer_features(df)

    X = feat_df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = feat_df["Yield"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=180,
            max_depth=16,
            min_samples_split=4,
            random_state=SEED,
            n_jobs=-1,
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=220,
            max_depth=6,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=SEED,
            n_jobs=-1,
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    metrics_rows = []
    trained_pipelines: Dict[str, Pipeline] = {}

    for name, estimator in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        r2 = float(r2_score(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)

        metrics_rows.append(
            {
                "Model": name,
                "R2_Score": round(r2, 4),
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "CV_R2_Mean": round(float(cv_scores.mean()), 4),
                "CV_R2_Std": round(float(cv_scores.std()), 4),
            }
        )
        trained_pipelines[name] = pipe

    metrics_df = pd.DataFrame(metrics_rows).sort_values(by="R2_Score", ascending=False).reset_index(drop=True)
    metrics_csv = results_dir / "evaluation_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    best_row = metrics_df.iloc[0]
    best_model_name = str(best_row["Model"])
    best_pipe = trained_pipelines[best_model_name]

    # Extract top feature importances from tree-based best model
    feature_names = best_pipe.named_steps["preprocessor"].get_feature_names_out()
    regressor = best_pipe.named_steps["regressor"]
    top_features_str = ""
    if hasattr(regressor, "feature_importances_"):
        imp_df = pd.DataFrame(
            {"Feature": feature_names, "Importance": regressor.feature_importances_}
        ).sort_values("Importance", ascending=False).head(10)
        top_features_str = imp_df.to_string(index=False)

    summary_lines = [
        "=== STATE-WISE AGRICULTURAL YIELD PREDICTION - MODEL RESULTS ===",
        f"Training samples: {len(X_train)} | Test samples: {len(X_test)}",
        f"Target variable: Yield (Tonnes/Hectare)",
        f"Leakage-free features used: {len(NUMERICAL_FEATURES)} numerical + {len(CATEGORICAL_FEATURES)} categorical",
        "",
        "--- Evaluation Metrics Comparison ---",
        metrics_df.to_string(index=False),
        "",
        f"Best Performing Model: {best_model_name} (Test R2 = {best_row['R2_Score']}, RMSE = {best_row['RMSE']}, MAE = {best_row['MAE']})",
        "",
        f"--- Top 10 Feature Importances ({best_model_name}) ---",
        top_features_str,
    ]
    results_txt = results_dir / "model_results.txt"
    results_txt.write_text("\n".join(summary_lines), encoding="utf-8")

    return metrics_df, {"trained_pipelines": trained_pipelines, "X_test": X_test, "y_test": y_test}


if __name__ == "__main__":
    df_metrics, _ = train_and_evaluate_models()
    print(df_metrics.to_string(index=False))
