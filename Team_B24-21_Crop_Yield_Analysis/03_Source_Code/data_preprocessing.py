"""
data_preprocessing.py
---------------------
Reusable data cleaning, wrangling, and leakage-free feature engineering module
for the State-Wise Agricultural Yield Prediction project.
"""

from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd

CANONICAL_CROPS = {
    "rice": "Rice",
    "wheat": "Wheat",
    "maize": "Maize",
    "sugarcane": "Sugarcane",
    "cotton(lint)": "Cotton(lint)",
    "jowar": "Jowar",
    "bajra": "Bajra",
    "ragi": "Ragi",
    "groundnut": "Groundnut",
    "tur/arhar": "Tur/Arhar",
    "soyabean": "Soyabean",
    "sunflower": "Sunflower",
    "potato": "Potato",
    "onion": "Onion",
    "coconut": "Coconut",
}

CANONICAL_SEASONS = {
    "kharif": "Kharif",
    "rabi": "Rabi",
    "whole year": "Whole Year",
    "summer": "Summer",
    "autumn": "Autumn",
    "winter": "Winter",
}


def load_raw_dataset(raw_path: Path | None = None) -> pd.DataFrame:
    """Load the immutable raw dataset."""
    if raw_path is None:
        raw_path = Path(__file__).resolve().parent.parent / "01_Dataset" / "raw_dataset.csv"
    return pd.read_csv(raw_path)


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean raw APY dataset:
    1. Standardize whitespace and casing in categorical text columns.
    2. Remove exact duplicate rows.
    3. Impute missing values using domain-grouped medians (Crop + State for Rainfall/Fertilizer/Production).
    4. Cap extreme outliers in Area and Production per Crop using IQR fences (1.5 * IQR on log-scale or 3 * IQR).
    5. Recompute Yield = Production / Area for consistency.
    """
    report: Dict[str, Any] = {
        "raw_rows": int(len(df)),
        "raw_missing": df.isna().sum().to_dict(),
        "raw_duplicates": int(df.duplicated().sum()),
    }

    cleaned = df.copy()

    # 1. Standardize text columns
    for col in ["State", "District", "Season", "Crop", "Crop_Category"]:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    cleaned["Season"] = cleaned["Season"].str.lower().map(CANONICAL_SEASONS).fillna(cleaned["Season"].str.title())
    cleaned["Crop"] = cleaned["Crop"].str.lower().map(CANONICAL_CROPS).fillna(cleaned["Crop"].str.title())

    # 2. Drop duplicate rows after text standardization
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = int(before_dedup - len(cleaned))

    # 3. Ensure proper data types
    cleaned["Crop_Year"] = cleaned["Crop_Year"].astype(int)
    num_cols = ["Area", "Annual_Rainfall", "Fertilizer", "Pesticide", "Production", "Yield"]
    for col in num_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # 4. Impute missing values
    # Annual_Rainfall: State + Season median -> State median -> global median
    cleaned["Annual_Rainfall"] = cleaned["Annual_Rainfall"].fillna(
        cleaned.groupby(["State", "Season"])["Annual_Rainfall"].transform("median")
    ).fillna(cleaned["Annual_Rainfall"].median())

    # Fertilizer: Crop median intensity * Area when available, else Crop median
    crop_fert_ratio = (cleaned["Fertilizer"] / cleaned["Area"]).groupby(cleaned["Crop"]).transform("median")
    missing_fert = cleaned["Fertilizer"].isna()
    cleaned.loc[missing_fert, "Fertilizer"] = (cleaned.loc[missing_fert, "Area"] * crop_fert_ratio.loc[missing_fert]).round(2)
    cleaned["Fertilizer"] = cleaned["Fertilizer"].fillna(cleaned["Fertilizer"].median())

    # Production: Crop + State median yield * Area, else Crop median yield * Area
    valid_yield_series = cleaned["Production"] / cleaned["Area"]
    cs_yield = valid_yield_series.groupby([cleaned["Crop"], cleaned["State"]]).transform("median")
    c_yield = valid_yield_series.groupby(cleaned["Crop"]).transform("median")
    missing_prod = cleaned["Production"].isna()
    est_yield = cs_yield.fillna(c_yield).fillna(valid_yield_series.median())
    cleaned.loc[missing_prod, "Production"] = (cleaned.loc[missing_prod, "Area"] * est_yield.loc[missing_prod]).round(2)

    # 5. Handle extreme outliers per Crop using 3.0 * IQR upper fence on Area & Yield
    outliers_capped = 0
    for col in ["Area", "Production"]:
        q1 = cleaned.groupby("Crop")[col].transform(lambda s: s.quantile(0.25))
        q3 = cleaned.groupby("Crop")[col].transform(lambda s: s.quantile(0.75))
        iqr = q3 - q1
        upper_fence = q3 + 3.0 * iqr
        mask = cleaned[col] > upper_fence
        outliers_capped += int(mask.sum())
        cleaned.loc[mask, col] = upper_fence.loc[mask].round(2)

    # Recompute Yield = Production / Area and cap impossible yield spikes per crop
    cleaned["Yield"] = (cleaned["Production"] / cleaned["Area"]).round(4)
    q1_y = cleaned.groupby("Crop")["Yield"].transform(lambda s: s.quantile(0.25))
    q3_y = cleaned.groupby("Crop")["Yield"].transform(lambda s: s.quantile(0.75))
    upper_y = q3_y + 3.0 * (q3_y - q1_y)
    y_mask = cleaned["Yield"] > upper_y
    if y_mask.any():
        cleaned.loc[y_mask, "Yield"] = upper_y.loc[y_mask].round(4)
        cleaned.loc[y_mask, "Production"] = (cleaned.loc[y_mask, "Yield"] * cleaned.loc[y_mask, "Area"]).round(2)

    report["outliers_capped"] = outliers_capped
    report["cleaned_rows"] = int(len(cleaned))
    report["cleaned_missing"] = cleaned.isna().sum().to_dict()
    return cleaned, report


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create leakage-free domain features for crop yield prediction.
    Note: `Production` is strictly excluded from predictors because Yield = Production / Area.
    """
    feat = df.copy()
    feat["Fertilizer_per_Hectare"] = feat["Fertilizer"] / feat["Area"]
    feat["Pesticide_per_Hectare"] = feat["Pesticide"] / feat["Area"]
    feat["Input_Intensity"] = feat["Fertilizer_per_Hectare"] + 10.0 * feat["Pesticide_per_Hectare"]
    feat["Log_Area"] = np.log1p(feat["Area"])
    feat["Log_Fertilizer"] = np.log1p(feat["Fertilizer"])
    feat["Log_Pesticide"] = np.log1p(feat["Pesticide"])
    feat["Years_Since_2005"] = feat["Crop_Year"] - 2005
    return feat


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "01_Dataset" / "raw_dataset.csv"
    cleaned_path = project_root / "01_Dataset" / "cleaned_dataset.csv"

    raw_df = load_raw_dataset(raw_path)
    cleaned_df, report = clean_dataset(raw_df)
    cleaned_df.to_csv(cleaned_path, index=False)

    print("Data Cleaning Summary:")
    for k, v in report.items():
        print(f"  {k}: {v}")
    print(f"Saved cleaned dataset to: {cleaned_path}")


if __name__ == "__main__":
    main()
