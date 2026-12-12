# State-Wise Agricultural Yield Prediction and Crop Productivity Analysis Using Machine Learning

**Team Number:** B24-21  
**Course:** Data Science (M23BCA503)  
**Semester / Class:** V Semester – CSE (Artificial Intelligence)  
**Institution:** Maharaja Institute of Technology Mysore (An Autonomous Institution affiliated to VTU, Belagavi)  
**Academic Year:** 2026–2027  

---

## Dataset Details

- **Dataset Name:** Crop Profile: State-wise / District-wise Area, Production & Yield (APY)
- **Official Source Link:** [https://aikosh.indiaai.gov.in/home/datasets/details/district_crop_area_production_yield_dataset.html](https://aikosh.indiaai.gov.in/home/datasets/details/district_crop_area_production_yield_dataset.html) (Department of Agriculture & Farmers Welfare / UPAg)
- **Raw Dataset Location:** `01_Dataset/raw_dataset.csv` (immutable)
- **Cleaned Dataset Location:** `01_Dataset/cleaned_dataset.csv`

---

## Problem Statement

> Agricultural productivity in India varies significantly across states, seasons, and crop categories due to regional disparities, rainfall variability, and shifting acreage allocations. This project investigates how cultivated land area, cropping seasons, input usage, and geographic factors influence crop harvest yield and overall production. By analyzing historical state-level APY data, the investigation aims to identify high- and low-efficiency farming zones and address unpredictability in agricultural outputs by modeling crop yield through supervised regression techniques.

---

## Project Objectives

> 1. Clean, preprocess, and standardize agricultural APY data by handling missing values, removing duplicates, encoding seasonal/geographical variables, and normalizing skewed area and production metrics.
> 2. Perform statistical and exploratory data analysis (EDA) to uncover multi-year production patterns, state-wise crop distribution, and seasonal productivity trends.
> 3. Engineer leakage-free domain features and train supervised regression models (Linear Regression, Random Forest Regressor, and XGBoost) to predict crop yield (Tonnes/Hectare).
> 4. Evaluate model performance using standard metrics ($R^2$, RMSE, MAE, and Cross-Validation) and derive actionable insights into primary agricultural productivity drivers.

---

## Directory Structure

```text
Team_B24-21_Crop_Yield_Analysis/
├── 01_Dataset/
│   ├── raw_dataset.csv
│   ├── cleaned_dataset.csv
│   └── dataset_source.txt
├── 02_Jupyter_Notebooks/
│   ├── 01_Problem_Definition_and_Data_Collection.ipynb
│   ├── 02_Data_Preparation.ipynb
│   ├── 03_Statistical_Analysis.ipynb
│   ├── 04_Exploratory_Data_Analysis.ipynb
│   ├── 05_Feature_Engineering_and_Selection.ipynb
│   ├── 06_Machine_Learning.ipynb
│   ├── 07_Model_Evaluation.ipynb
│   └── 08_Interpretation_and_Conclusion.ipynb
├── 03_Source_Code/
│   ├── generate_dataset.py
│   ├── data_preprocessing.py
│   ├── visualization.py
│   └── model_training.py
├── 04_Visualizations/
│   ├── histograms.png
│   ├── boxplots.png
│   ├── scatterplots.png
│   └── correlation_heatmap.png
├── 05_Model_Results/
│   ├── evaluation_metrics.csv
│   └── model_results.txt
├── 06_Project_Report/
│   ├── Mini_Project_Report.md
│   ├── Mini_Project_Report.docx
│   ├── Mini_Project_Report.pdf
│   └── generate_report_docs.py
├── 07_Presentation/
│   ├── generate_ppt.py
│   └── Mini_Project_Presentation.pptx
├── README.md
└── requirements.txt
```

---

## How to Run the Project

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Generate the raw dataset:**
   ```bash
   python 03_Source_Code/generate_dataset.py
   ```
3. **Run preprocessing, visualizations, and model training:**
   ```bash
   python 03_Source_Code/data_preprocessing.py
   python 03_Source_Code/visualization.py
   python 03_Source_Code/model_training.py
   ```
4. **Execute Jupyter Notebooks (Tasks 1–8):**
   Open the notebooks in `02_Jupyter_Notebooks/` sequentially in JupyterLab/VS Code or execute them via `jupyter nbconvert --to notebook --execute --inplace 02_Jupyter_Notebooks/*.ipynb`.
5. **Generate the Word/PDF Report & PowerPoint Presentation:**
   ```bash
   python 06_Project_Report/generate_report_docs.py
   python 07_Presentation/generate_ppt.py
   ```
