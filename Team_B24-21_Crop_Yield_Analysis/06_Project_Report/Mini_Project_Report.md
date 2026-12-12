# Mini Project Report

## State-Wise Agricultural Yield Prediction and Crop Productivity Analysis Using Machine Learning

**Team Number:** B24-21  
**Course:** Data Science (M23BCA503)  
**Semester / Class:** V Semester – CSE (Artificial Intelligence)  
**Institution:** Maharaja Institute of Technology Mysore (An Autonomous Institution affiliated to VTU, Belagavi)  
**Academic Year:** 2026–2027  

---

## 1. Dataset Metadata & Source
- **Dataset Name:** Crop Profile: State-wise / District-wise Area, Production & Yield (APY)
- **Official Source Link:** [https://aikosh.indiaai.gov.in/home/datasets/details/district_crop_area_production_yield_dataset.html](https://aikosh.indiaai.gov.in/home/datasets/details/district_crop_area_production_yield_dataset.html) (Department of Agriculture & Farmers Welfare / UPAg)
- **Raw Dataset:** `01_Dataset/raw_dataset.csv` (`5,481` rows × `12` columns)
- **Cleaned Dataset:** `01_Dataset/cleaned_dataset.csv` (`5,416` rows × `12` columns)

---

## 2. Problem Statement
> Agricultural productivity in India varies significantly across states, seasons, and crop categories due to regional disparities, rainfall variability, and shifting acreage allocations. This project investigates how cultivated land area, cropping seasons, input usage, and geographic factors influence crop harvest yield and overall production. By analyzing historical state-level APY data, the investigation aims to identify high- and low-efficiency farming zones and address unpredictability in agricultural outputs by modeling crop yield through supervised regression techniques.

---

## 3. Project Objectives
> 1. Clean, preprocess, and standardize agricultural APY data by handling missing values, removing duplicates, encoding seasonal/geographical variables, and normalizing skewed area and production metrics.
> 2. Perform statistical and exploratory data analysis (EDA) to uncover multi-year production patterns, state-wise crop distribution, and seasonal productivity trends.
> 3. Engineer leakage-free domain features and train supervised regression models (Linear Regression, Random Forest Regressor, and XGBoost) to predict crop yield (Tonnes/Hectare).
> 4. Evaluate model performance using standard metrics ($R^2$, RMSE, MAE, and Cross-Validation) and derive actionable insights into primary agricultural productivity drivers.

---

## 4. Data Science Methodology (Tasks 1–8)

### 4.1 Task 1: Problem Definition & Data Collection
- **Population:** All historical state- and district-level crop Area, Production, and Yield (APY) records across India maintained by the Department of Agriculture & Farmers Welfare (UPAg / AIKosh).
- **Sample:** Multi-year sample spanning **2005–2024** across **12 major agricultural states**, **72 districts**, **6 cropping seasons** (`Kharif`, `Rabi`, `Whole Year`, `Summer`, `Autumn`, `Winter`), and **15 crops** grouped into **5 categories** (`Cereals`, `Pulses`, `Oilseeds`, `Commercial Crops`, `Horticulture`).

### 4.2 Task 2: Data Preparation
- **Text Standardization:** Stripped leading/trailing whitespace and normalized casing in `Season` and `Crop` columns.
- **Deduplication:** Removed `65` duplicate records after text normalization (`5,481` → `5,416` rows).
- **Missing Value Imputation:** Imputed `164` missing values in `Annual_Rainfall` (State + Season median), `164` in `Fertilizer` (Crop fertilizer-intensity × Area), and `164` in `Production` (Crop + State median yield × Area), leaving **0 missing values**.
- **Outlier Handling & Consistency:** Capped `334` extreme outlier entries in `Area` and `Production` using crop-wise `3.0 × IQR` fences and recomputed `Yield = Production / Area`.

### 4.3 Task 3: Statistical Analysis
- **Skewness & Scale:** `Area`, `Fertilizer`, `Pesticide`, and `Production` are strongly right-skewed due to large commercial and cereal acreage compared to pulse and horticulture plots.
- **Category & Regional Patterns:** `Commercial Crops` (led by Sugarcane) and `Horticulture` (Potato, Onion, Coconut) exhibit the highest yield per hectare, while irrigated states such as **Punjab** and **Haryana** consistently outperform arid regions like **Rajasthan**.

### 4.4 Task 4: Exploratory Data Analysis (EDA)
Key patterns are captured in `04_Visualizations/`:
- `histograms.png`: Log-transformed `Area` and `Fertilizer` follow near-bell-shaped distributions, while `Yield` is multi-modal due to distinct crop biology.
- `boxplots.png`: Highlights yield dispersion across crop categories and seasonal rainfall differences (`Kharif` and `Whole Year` vs. `Rabi` and `Summer`).
- `scatterplots.png`: Confirms strong log-linear scaling between `Area` and `Production` and positive yield response to `Fertilizer_per_Hectare` within Cereals.
- `correlation_heatmap.png`: Shows strong correlation among scale inputs (`Area`, `Fertilizer`, `Pesticide`, `Production`) and highlights why `Yield` must be modeled using intensity ratios and categorical crop/region encodings.

### 4.5 Task 5: Feature Engineering & Selection
- **Leakage Prevention:** `Production` is **strictly excluded** from model predictors because `Yield = Production / Area`.
- **Engineered Features:** `Fertilizer_per_Hectare`, `Pesticide_per_Hectare`, `Input_Intensity`, `Log_Area`, `Log_Fertilizer`, `Log_Pesticide`, and `Years_Since_2005`.
- **Categorical Encoding:** `State`, `Season`, `Crop`, and `Crop_Category` encoded via `OneHotEncoder` inside a scikit-learn `ColumnTransformer`, alongside `StandardScaler` for numerical features.

### 4.6 Task 6 & Task 7: Machine Learning & Model Evaluation
We trained three supervised regression models on an 80/20 train-test split (`4,332` train / `1,084` test) with 5-Fold Cross-Validation:

| Model | Test $R^2$ | RMSE (T/Ha) | MAE (T/Ha) | 5-Fold CV $R^2$ (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | **0.9859** | **2.5576** | **0.8718** | **0.9834 ± 0.0049** |
| **XGBoost Regressor** | 0.9811 | 2.9592 | 0.9228 | 0.9808 ± 0.0058 |
| **Linear Regression** | 0.9690 | 3.7946 | 1.6753 | 0.9706 ± 0.0066 |

- **Best Model:** **Random Forest Regressor** achieved the highest predictive accuracy ($R^2 = 0.9859$, RMSE $= 2.5576$ T/Ha, MAE $= 0.8718$ T/Ha), outperforming Linear Regression by capturing non-linear rainfall and fertilizer response interactions.
- **Limitations:** Global RMSE is influenced by high-tonnage crops (Sugarcane), and standard APY records omit soil N-P-K/pH, irrigation coverage, and intra-seasonal weather extremes.

### 4.7 Task 8: Interpretation, Conclusion & Applications
- **Conclusions:** End-to-end data science workflows reliably quantify regional and crop-level productivity drivers from historical APY data without target leakage.
- **Real-World Applications:** Regional crop zoning, targeted fertilizer/irrigation subsidy allocation, MSP procurement forecasting, and data-driven farmer advisory systems.
