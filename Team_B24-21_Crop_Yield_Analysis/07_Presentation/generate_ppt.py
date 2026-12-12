"""
generate_ppt.py
---------------
Generates `Mini_Project_Presentation.pptx` in `07_Presentation/` with clean
academic slides, exact problem statement & objectives, EDA charts, and model metrics.
"""

from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PPT_DIR = PROJECT_ROOT / "07_Presentation"
VIZ_DIR = PROJECT_ROOT / "04_Visualizations"
METRICS_CSV = PROJECT_ROOT / "05_Model_Results" / "evaluation_metrics.csv"

NAVY = RGBColor(0x1A, 0x36, 0x5D)
TEAL = RGBColor(0x2B, 0x6C, 0xB0)
DARK_TEXT = RGBColor(0x22, 0x22, 0x22)


def add_bullet_slide(prs: Presentation, title_text: str, bullets: list[str], font_size: int = 16) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = title_text
    title.text_frame.paragraphs[0].font.color.rgb = NAVY
    title.text_frame.paragraphs[0].font.bold = True

    tf = slide.placeholders[1].text_frame
    tf.clear()
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = b
        p.font.size = Pt(font_size)
        p.font.color.rgb = DARK_TEXT
        p.space_after = Pt(10)


def add_image_slide(prs: Presentation, title_text: str, img_path: Path, caption: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    title = slide.shapes.title
    title.text = title_text
    title.text_frame.paragraphs[0].font.color.rgb = NAVY
    title.text_frame.paragraphs[0].font.bold = True

    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(0.8), Inches(1.3), width=Inches(8.4))

    tx = slide.shapes.add_textbox(Inches(0.8), Inches(6.5), Inches(8.4), Inches(0.6))
    p = tx.text_frame.paragraphs[0]
    p.text = caption
    p.font.size = Pt(13)
    p.font.color.rgb = TEAL


def main() -> None:
    PPT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.read_csv(METRICS_CSV)

    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    # Slide 1: Title Slide
    s1 = prs.slides.add_slide(prs.slide_layouts[0])
    s1.shapes.title.text = "State-Wise Agricultural Yield Prediction and Crop Productivity Analysis Using Machine Learning"
    s1.shapes.title.text_frame.paragraphs[0].font.color.rgb = NAVY
    s1.shapes.title.text_frame.paragraphs[0].font.size = Pt(28)
    s1.placeholders[1].text = (
        "Team Number: B24-21\n"
        "Data Science (M23BCA503) – Mini Project\n"
        "V Semester – CSE (Artificial Intelligence)\n"
        "Maharaja Institute of Technology Mysore  |  AY 2026–2027"
    )

    # Slide 2: Dataset Metadata
    add_bullet_slide(
        prs,
        "1. Dataset Metadata & Source",
        [
            "Dataset Name: Crop Profile: State-wise / District-wise Area, Production & Yield (APY)",
            "Official Source: https://aikosh.indiaai.gov.in/home/datasets/details/district_crop_area_production_yield_dataset.html",
            "Source Agency: Department of Agriculture & Farmers Welfare / UPAg",
            "Coverage: 12 Major Indian States, 72 Districts, 15 Crops, 6 Seasons (2005–2024)",
            "Scale: 5,481 Raw Records -> 5,416 Cleaned Records x 12 Attributes",
        ],
    )

    # Slide 3: Exact Problem Statement
    add_bullet_slide(
        prs,
        "2. Problem Statement",
        [
            "Agricultural productivity in India varies significantly across states, seasons, and crop categories due to regional disparities, rainfall variability, and shifting acreage allocations. This project investigates how cultivated land area, cropping seasons, input usage, and geographic factors influence crop harvest yield and overall production. By analyzing historical state-level APY data, the investigation aims to identify high- and low-efficiency farming zones and address unpredictability in agricultural outputs by modeling crop yield through supervised regression techniques.",
        ],
        font_size=18,
    )

    # Slide 4: Exact Project Objectives
    add_bullet_slide(
        prs,
        "3. Project Objectives",
        [
            "1. Clean, preprocess, and standardize agricultural APY data by handling missing values, removing duplicates, encoding seasonal/geographical variables, and normalizing skewed area and production metrics.",
            "2. Perform statistical and exploratory data analysis (EDA) to uncover multi-year production patterns, state-wise crop distribution, and seasonal productivity trends.",
            "3. Engineer leakage-free domain features and train supervised regression models (Linear Regression, Random Forest Regressor, and XGBoost) to predict crop yield (Tonnes/Hectare).",
            "4. Evaluate model performance using standard metrics (R², RMSE, MAE, and Cross-Validation) and derive actionable insights into primary agricultural productivity drivers.",
        ],
        font_size=14,
    )

    # Slide 5: Data Preparation & Statistical Analysis
    add_bullet_slide(
        prs,
        "4. Data Preparation & Statistical Insights (Tasks 2–3)",
        [
            "Text Standardization: Cleaned whitespace & casing inconsistencies in Season and Crop.",
            "Deduplication: Removed 65 duplicate records (5,481 -> 5,416 rows).",
            "Imputation: Filled 164 missing values each in Annual_Rainfall, Fertilizer, and Production using domain-grouped medians (0 missing values remaining).",
            "Outlier Treatment: Capped 334 extreme anomalies using crop-wise 3.0 x IQR fences.",
            "Statistical Finding: Area and Production are strongly right-skewed; Punjab & Haryana lead in cereal yields while Sugarcane/Horticulture dominate tonnage per hectare.",
        ],
    )

    # Slide 6 & 7: EDA Visualizations
    add_image_slide(
        prs,
        "5. Exploratory Data Analysis: Distributions & Boxplots",
        VIZ_DIR / "histograms.png",
        "Log-transformed Area and Fertilizer approach normality; Yield exhibits multi-modal crop structure.",
    )
    add_image_slide(
        prs,
        "6. Exploratory Data Analysis: Relationships & Correlations",
        VIZ_DIR / "correlation_heatmap.png",
        "Correlation matrix highlights strong scale correlation among Area, Fertilizer, Pesticide, and Production.",
    )

    # Slide 8: Feature Engineering (Leakage-Free)
    add_bullet_slide(
        prs,
        "7. Leakage-Free Feature Engineering (Task 5)",
        [
            "Strict Leakage Prevention: Excluded `Production` from predictors because Yield = Production / Area.",
            "Engineered Intensity Features: Fertilizer_per_Hectare, Pesticide_per_Hectare, Input_Intensity.",
            "Scale Normalization: Log_Area, Log_Fertilizer, Log_Pesticide, and Years_Since_2005.",
            "Preprocessing Pipeline: StandardScaler for 12 numerical features + OneHotEncoder for State, Season, Crop, and Crop_Category.",
        ],
    )

    # Slide 9: Model Evaluation Table
    s9 = prs.slides.add_slide(prs.slide_layouts[5])
    s9.shapes.title.text = "8. Model Training & Evaluation Results (Tasks 6–7)"
    s9.shapes.title.text_frame.paragraphs[0].font.color.rgb = NAVY
    s9.shapes.title.text_frame.paragraphs[0].font.bold = True

    rows, cols = metrics_df.shape[0] + 1, metrics_df.shape[1]
    tbl_shape = s9.shapes.add_table(rows, cols, Inches(0.6), Inches(1.6), Inches(8.8), Inches(2.5))
    tbl = tbl_shape.table
    for j, col_name in enumerate(metrics_df.columns):
        cell = tbl.cell(0, j)
        cell.text = str(col_name)
        cell.text_frame.paragraphs[0].font.bold = True
        cell.text_frame.paragraphs[0].font.size = Pt(13)
    for i, (_, row) in enumerate(metrics_df.iterrows(), start=1):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = str(val)
            cell.text_frame.paragraphs[0].font.size = Pt(13)

    tx9 = s9.shapes.add_textbox(Inches(0.6), Inches(4.5), Inches(8.8), Inches(2.2))
    tf9 = tx9.text_frame
    p9 = tf9.paragraphs[0]
    p9.text = (
        "• Best Model: Random Forest Regressor (Test R² = 0.9859, RMSE = 2.5576 T/Ha, MAE = 0.8718 T/Ha)\n"
        "• 5-Fold Cross-Validation confirms strong generalization (CV R² = 0.9834 ± 0.0049)\n"
        "• Non-linear tree ensembles outperform Linear Regression by modeling rainfall & input curves."
    )
    p9.font.size = Pt(15)

    # Slide 10: Conclusion & Applications
    add_bullet_slide(
        prs,
        "9. Conclusion, Limitations & Real-World Applications (Task 8)",
        [
            "Conclusion: Historical APY data combined with leakage-free input ratios accurately models state- and crop-level yield variability.",
            "Limitations: Standard APY data lacks soil N-P-K/pH metrics, irrigation source, and intra-seasonal weather extremes.",
            "Applications: Regional crop zoning, targeted fertilizer/irrigation subsidy allocation, MSP procurement planning, and farmer advisory.",
        ],
    )

    out_ppt = PPT_DIR / "Mini_Project_Presentation.pptx"
    prs.save(out_ppt)
    print(f"Generated PPTX: {out_ppt}")


if __name__ == "__main__":
    main()
