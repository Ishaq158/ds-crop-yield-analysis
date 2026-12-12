"""
generate_dataset.py
--------------------
Generates a realistic, domain-grounded Indian agricultural Area, Production & Yield (APY)
dataset at `01_Dataset/raw_dataset.csv` with at least 5,000 rows and 12 columns,
including intentional raw data imperfections (missing values, duplicates, casing/whitespace
inconsistencies, and extreme outliers) for Tasks 2-4 demonstration.
"""

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42


STATE_CONFIG = {
    "Karnataka": {
        "districts": ["Mysuru", "Mandya", "Belagavi", "Hassan", "Dharwad", "Ballari"],
        "rainfall_mean": 1150.0,
        "rainfall_std": 280.0,
        "productivity_factor": 1.05,
    },
    "Maharashtra": {
        "districts": ["Pune", "Nashik", "Nagpur", "Kolhapur", "Ahmednagar", "Solapur"],
        "rainfall_mean": 1050.0,
        "rainfall_std": 260.0,
        "productivity_factor": 0.98,
    },
    "Punjab": {
        "districts": ["Ludhiana", "Amritsar", "Patiala", "Jalandhar", "Bathinda", "Sangrur"],
        "rainfall_mean": 650.0,
        "rainfall_std": 140.0,
        "productivity_factor": 1.32,
    },
    "Uttar Pradesh": {
        "districts": ["Lucknow", "Meerut", "Varanasi", "Agra", "Kanpur Nagar", "Gorakhpur"],
        "rainfall_mean": 920.0,
        "rainfall_std": 210.0,
        "productivity_factor": 1.08,
    },
    "Madhya Pradesh": {
        "districts": ["Indore", "Bhopal", "Jabalpur", "Ujjain", "Gwalior", "Sagar"],
        "rainfall_mean": 1020.0,
        "rainfall_std": 220.0,
        "productivity_factor": 0.96,
    },
    "Tamil Nadu": {
        "districts": ["Thanjavur", "Coimbatore", "Madurai", "Salem", "Erode", "Tiruchirappalli"],
        "rainfall_mean": 960.0,
        "rainfall_std": 230.0,
        "productivity_factor": 1.15,
    },
    "West Bengal": {
        "districts": ["Bardhaman", "Hooghly", "Nadia", "Murshidabad", "Medinipur", "Birbhum"],
        "rainfall_mean": 1650.0,
        "rainfall_std": 310.0,
        "productivity_factor": 1.12,
    },
    "Andhra Pradesh": {
        "districts": ["Guntur", "Krishna", "East Godavari", "West Godavari", "Kurnool", "Anantapur"],
        "rainfall_mean": 940.0,
        "rainfall_std": 240.0,
        "productivity_factor": 1.10,
    },
    "Gujarat": {
        "districts": ["Rajkot", "Surat", "Vadodara", "Anand", "Junagadh", "Mehsana"],
        "rainfall_mean": 810.0,
        "rainfall_std": 250.0,
        "productivity_factor": 1.07,
    },
    "Rajasthan": {
        "districts": ["Jaipur", "Jodhpur", "Kota", "Udaipur", "Alwar", "Bikaner"],
        "rainfall_mean": 520.0,
        "rainfall_std": 170.0,
        "productivity_factor": 0.84,
    },
    "Bihar": {
        "districts": ["Patna", "Gaya", "Muzaffarpur", "Bhagalpur", "Darbhanga", "Purnia"],
        "rainfall_mean": 1180.0,
        "rainfall_std": 240.0,
        "productivity_factor": 0.95,
    },
    "Haryana": {
        "districts": ["Karnal", "Hisar", "Ambala", "Rohtak", "Sirsa", "Kurukshetra"],
        "rainfall_mean": 610.0,
        "rainfall_std": 150.0,
        "productivity_factor": 1.26,
    },
}


CROP_CONFIG = {
    "Rice": {
        "category": "Cereals",
        "seasons": ["Kharif", "Rabi", "Summer", "Autumn", "Winter"],
        "base_yield": 2.95,
        "area_mu": 9.8,
        "area_sigma": 0.95,
        "fert_intensity": 0.16,
        "pest_intensity": 0.0045,
        "opt_rain": 1250.0,
    },
    "Wheat": {
        "category": "Cereals",
        "seasons": ["Rabi"],
        "base_yield": 3.45,
        "area_mu": 9.9,
        "area_sigma": 0.90,
        "fert_intensity": 0.18,
        "pest_intensity": 0.0038,
        "opt_rain": 700.0,
    },
    "Maize": {
        "category": "Cereals",
        "seasons": ["Kharif", "Rabi", "Summer"],
        "base_yield": 2.80,
        "area_mu": 8.9,
        "area_sigma": 0.85,
        "fert_intensity": 0.14,
        "pest_intensity": 0.0035,
        "opt_rain": 900.0,
    },
    "Sugarcane": {
        "category": "Commercial Crops",
        "seasons": ["Whole Year"],
        "base_yield": 72.0,
        "area_mu": 8.8,
        "area_sigma": 0.95,
        "fert_intensity": 0.28,
        "pest_intensity": 0.0065,
        "opt_rain": 1200.0,
    },
    "Cotton(lint)": {
        "category": "Commercial Crops",
        "seasons": ["Kharif"],
        "base_yield": 1.65,
        "area_mu": 9.2,
        "area_sigma": 0.95,
        "fert_intensity": 0.15,
        "pest_intensity": 0.0075,
        "opt_rain": 850.0,
    },
    "Jowar": {
        "category": "Cereals",
        "seasons": ["Kharif", "Rabi"],
        "base_yield": 1.15,
        "area_mu": 8.6,
        "area_sigma": 0.90,
        "fert_intensity": 0.08,
        "pest_intensity": 0.0022,
        "opt_rain": 750.0,
    },
    "Bajra": {
        "category": "Cereals",
        "seasons": ["Kharif", "Summer"],
        "base_yield": 1.35,
        "area_mu": 8.7,
        "area_sigma": 0.90,
        "fert_intensity": 0.07,
        "pest_intensity": 0.0020,
        "opt_rain": 600.0,
    },
    "Ragi": {
        "category": "Cereals",
        "seasons": ["Kharif", "Rabi", "Summer"],
        "base_yield": 1.60,
        "area_mu": 8.1,
        "area_sigma": 0.85,
        "fert_intensity": 0.09,
        "pest_intensity": 0.0021,
        "opt_rain": 950.0,
    },
    "Groundnut": {
        "category": "Oilseeds",
        "seasons": ["Kharif", "Rabi", "Summer"],
        "base_yield": 1.75,
        "area_mu": 8.7,
        "area_sigma": 0.90,
        "fert_intensity": 0.10,
        "pest_intensity": 0.0036,
        "opt_rain": 800.0,
    },
    "Tur/Arhar": {
        "category": "Pulses",
        "seasons": ["Kharif"],
        "base_yield": 0.95,
        "area_mu": 8.4,
        "area_sigma": 0.85,
        "fert_intensity": 0.06,
        "pest_intensity": 0.0032,
        "opt_rain": 850.0,
    },
    "Soyabean": {
        "category": "Oilseeds",
        "seasons": ["Kharif"],
        "base_yield": 1.30,
        "area_mu": 9.1,
        "area_sigma": 0.95,
        "fert_intensity": 0.09,
        "pest_intensity": 0.0034,
        "opt_rain": 950.0,
    },
    "Sunflower": {
        "category": "Oilseeds",
        "seasons": ["Kharif", "Rabi", "Summer"],
        "base_yield": 1.10,
        "area_mu": 7.8,
        "area_sigma": 0.85,
        "fert_intensity": 0.10,
        "pest_intensity": 0.0030,
        "opt_rain": 780.0,
    },
    "Potato": {
        "category": "Horticulture",
        "seasons": ["Rabi", "Winter"],
        "base_yield": 22.5,
        "area_mu": 8.2,
        "area_sigma": 0.85,
        "fert_intensity": 0.22,
        "pest_intensity": 0.0055,
        "opt_rain": 850.0,
    },
    "Onion": {
        "category": "Horticulture",
        "seasons": ["Kharif", "Rabi", "Summer"],
        "base_yield": 17.5,
        "area_mu": 8.0,
        "area_sigma": 0.85,
        "fert_intensity": 0.19,
        "pest_intensity": 0.0050,
        "opt_rain": 820.0,
    },
    "Coconut": {
        "category": "Horticulture",
        "seasons": ["Whole Year"],
        "base_yield": 9.8,
        "area_mu": 8.3,
        "area_sigma": 0.80,
        "fert_intensity": 0.12,
        "pest_intensity": 0.0028,
        "opt_rain": 1400.0,
    },
}

SEASON_RAINFALL_MULT = {
    "Kharif": 1.05,
    "Rabi": 0.55,
    "Whole Year": 1.15,
    "Summer": 0.45,
    "Autumn": 0.85,
    "Winter": 0.50,
}

SEASON_YIELD_MULT = {
    "Kharif": 1.00,
    "Rabi": 1.08,
    "Whole Year": 1.04,
    "Summer": 0.94,
    "Autumn": 0.97,
    "Winter": 1.03,
}


def build_raw_dataset(n_base_rows: int = 5400, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    states = list(STATE_CONFIG.keys())
    crops = list(CROP_CONFIG.keys())

    records = []
    for _ in range(n_base_rows):
        state = rng.choice(states)
        s_cfg = STATE_CONFIG[state]
        district = rng.choice(s_cfg["districts"])
        crop_year = int(rng.integers(2005, 2025))
        crop = rng.choice(crops)
        c_cfg = CROP_CONFIG[crop]
        season = rng.choice(c_cfg["seasons"])
        category = c_cfg["category"]

        # Log-normal cultivated area in Hectares
        area = float(np.clip(rng.lognormal(mean=c_cfg["area_mu"], sigma=c_cfg["area_sigma"]), 25.0, 280000.0))

        # State- and season-appropriate rainfall in mm
        rain_mean = s_cfg["rainfall_mean"] * SEASON_RAINFALL_MULT[season]
        rain_std = s_cfg["rainfall_std"] * 0.65
        annual_rainfall = float(np.clip(rng.normal(rain_mean, rain_std), 120.0, 3200.0))

        # Fertilizer & Pesticide scaled with Area and crop intensity
        fert_noise = rng.normal(1.0, 0.14)
        fertilizer = float(max(0.5, area * c_cfg["fert_intensity"] * fert_noise))
        pest_noise = rng.normal(1.0, 0.16)
        pesticide = float(max(0.05, area * c_cfg["pest_intensity"] * pest_noise))

        # Domain-grounded Yield (Tonnes/Hectare)
        # Rainfall response: gentle bell-curve around crop optimal rainfall
        rain_ratio = (annual_rainfall - c_cfg["opt_rain"]) / max(c_cfg["opt_rain"], 300.0)
        rain_factor = float(np.clip(1.08 - 0.28 * (rain_ratio ** 2), 0.68, 1.15))

        # Fertilizer response: diminishing returns relative to expected crop intensity
        fert_per_ha = fertilizer / area
        fert_ratio = fert_per_ha / c_cfg["fert_intensity"]
        fert_factor = float(np.clip(0.82 + 0.22 * np.log1p(fert_ratio), 0.72, 1.25))

        # Slight positive technological trend over 2005-2024
        tech_factor = 1.0 + 0.0045 * (crop_year - 2005)

        noise = float(rng.normal(1.0, 0.08))
        expected_yield = (
            c_cfg["base_yield"]
            * s_cfg["productivity_factor"]
            * SEASON_YIELD_MULT[season]
            * rain_factor
            * fert_factor
            * tech_factor
            * noise
        )
        expected_yield = float(max(0.15, expected_yield))
        production = float(round(expected_yield * area, 2))
        crop_yield = float(round(production / area, 4))

        records.append(
            {
                "State": state,
                "District": district,
                "Crop_Year": crop_year,
                "Season": season,
                "Crop": crop,
                "Crop_Category": category,
                "Area": round(area, 2),
                "Annual_Rainfall": round(annual_rainfall, 2),
                "Fertilizer": round(fertilizer, 2),
                "Pesticide": round(pesticide, 2),
                "Production": production,
                "Yield": crop_yield,
            }
        )

    df = pd.DataFrame(records)

    # 1. Inject ~1% extreme outliers in Area and Production
    n_outliers = int(0.01 * len(df))
    outlier_idx = rng.choice(df.index, size=n_outliers, replace=False)
    for idx in outlier_idx[: n_outliers // 2]:
        df.loc[idx, "Area"] = round(df.loc[idx, "Area"] * rng.uniform(8.0, 14.0), 2)
    for idx in outlier_idx[n_outliers // 2 :]:
        df.loc[idx, "Production"] = round(df.loc[idx, "Production"] * rng.uniform(7.5, 13.0), 2)
        df.loc[idx, "Yield"] = round(df.loc[idx, "Production"] / df.loc[idx, "Area"], 4)

    # 2. Inject ~1.5% duplicate rows + whitespace/casing inconsistencies
    n_dups = int(0.015 * len(df))
    dup_idx = rng.choice(df.index, size=n_dups, replace=False)
    dup_rows = df.loc[dup_idx].copy()
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Inject inconsistent whitespace/casing in a few Season and Crop entries (~1.2% of rows)
    n_dirty_text = int(0.012 * len(df))
    dirty_season_idx = rng.choice(df.index, size=n_dirty_text // 2, replace=False)
    for idx in dirty_season_idx:
        val = str(df.loc[idx, "Season"])
        df.loc[idx, "Season"] = rng.choice([f" {val.lower()} ", val.upper(), f"  {val}"])

    dirty_crop_idx = rng.choice(df.index, size=n_dirty_text // 2, replace=False)
    for idx in dirty_crop_idx:
        val = str(df.loc[idx, "Crop"])
        df.loc[idx, "Crop"] = rng.choice([f" {val} ", val.lower(), f"{val}  "])

    # 3. Inject ~3% missing (NaN) values across Production, Annual_Rainfall, and Fertilizer
    for col in ["Production", "Annual_Rainfall", "Fertilizer"]:
        n_miss = int(0.03 * len(df))
        miss_idx = rng.choice(df.index, size=n_miss, replace=False)
        df.loc[miss_idx, col] = np.nan

    # Shuffle rows so duplicates and imperfections are distributed throughout
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    out_path = project_root / "01_Dataset" / "raw_dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = build_raw_dataset()
    df.to_csv(out_path, index=False)

    print(f"Generated raw dataset at: {out_path}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Missing values per column:")
    print(df.isna().sum()[df.isna().sum() > 0])


if __name__ == "__main__":
    main()
