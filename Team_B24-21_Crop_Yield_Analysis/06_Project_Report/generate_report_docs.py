"""
generate_report_docs.py
-----------------------
Generates both `Mini_Project_Report.docx` (with embedded charts) and
`Mini_Project_Report.pdf` in `06_Project_Report/`.
"""

from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "06_Project_Report"
VIZ_DIR = PROJECT_ROOT / "04_Visualizations"
METRICS_CSV = PROJECT_ROOT / "05_Model_Results" / "evaluation_metrics.csv"

PROBLEM_STATEMENT = (
    "Agricultural productivity in India varies significantly across states, seasons, and crop categories "
    "due to regional disparities, rainfall variability, and shifting acreage allocations. This project "
    "investigates how cultivated land area, cropping seasons, input usage, and geographic factors influence "
    "crop harvest yield and overall production. By analyzing historical state-level APY data, the "
    "investigation aims to identify high- and low-efficiency farming zones and address unpredictability in "
    "agricultural outputs by modeling crop yield through supervised regression techniques."
)

OBJECTIVES = [
    "1. Clean, preprocess, and standardize agricultural APY data by handling missing values, removing duplicates, encoding seasonal/geographical variables, and normalizing skewed area and production metrics.",
    "2. Perform statistical and exploratory data analysis (EDA) to uncover multi-year production patterns, state-wise crop distribution, and seasonal productivity trends.",
    "3. Engineer leakage-free domain features and train supervised regression models (Linear Regression, Random Forest Regressor, and XGBoost) to predict crop yield (Tonnes/Hectare).",
    "4. Evaluate model performance using standard metrics (R², RMSE, MAE, and Cross-Validation) and derive actionable insights into primary agricultural productivity drivers.",
]


def build_docx(metrics_df: pd.DataFrame) -> Path:
    doc = Document()

    title = doc.add_heading("State-Wise Agricultural Yield Prediction and Crop Productivity Analysis Using Machine Learning", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    meta = doc.add_paragraph(
        "Team Number: B24-21  |  Course: Data Science (M23BCA503)\n"
        "Semester: V Semester – CSE (Artificial Intelligence)\n"
        "Maharaja Institute of Technology Mysore  |  Academic Year: 2026–2027"
    )
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("1. Dataset Metadata & Source", level=1)
    doc.add_paragraph(
        "Dataset Name: Crop Profile: State-wise / District-wise Area, Production & Yield (APY)\n"
        "Official Source Link: https://aikosh.indiaai.gov.in/home/datasets/details/district_crop_area_production_yield_dataset.html "
        "(Department of Agriculture & Farmers Welfare / UPAg)\n"
        "Raw Dataset: 5,481 rows x 12 columns  |  Cleaned Dataset: 5,416 rows x 12 columns"
    )

    doc.add_heading("2. Problem Statement", level=1)
    doc.add_paragraph(PROBLEM_STATEMENT)

    doc.add_heading("3. Project Objectives", level=1)
    for obj in OBJECTIVES:
        doc.add_paragraph(obj)

    doc.add_heading("4. Data Preparation & Statistical Findings (Tasks 2–3)", level=1)
    doc.add_paragraph(
        "The raw dataset exhibited realistic imperfections: 164 missing values (~3%) in each of Annual_Rainfall, "
        "Fertilizer, and Production; 65 duplicate records after whitespace/casing standardization; and 334 extreme "
        "outliers in Area and Production. Group-wise median imputation, deduplication, and crop-wise 3*IQR capping "
        "produced a clean, consistent dataset of 5,416 records with 0 missing values."
    )

    doc.add_heading("5. Exploratory Data Analysis & Visualizations (Task 4)", level=1)
    charts = [
        ("histograms.png", "Figure 1: Distributions of Key Agricultural Variables"),
        ("boxplots.png", "Figure 2: Outlier & Dispersion Analysis by Crop Category and Season"),
        ("scatterplots.png", "Figure 3: Area vs. Production and Fertilizer Intensity vs. Yield"),
        ("correlation_heatmap.png", "Figure 4: Correlation Heatmap of Numerical & Engineered Features"),
    ]
    for fname, caption in charts:
        img_path = VIZ_DIR / fname
        if img_path.exists():
            doc.add_picture(str(img_path), width=Inches(6.2))
            cap = doc.add_paragraph(caption)
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("6. Feature Engineering & Machine Learning Evaluation (Tasks 5–7)", level=1)
    doc.add_paragraph(
        "To prevent target leakage (since Yield = Production / Area), Production was strictly excluded from predictors. "
        "Leakage-free domain features (Fertilizer_per_Hectare, Pesticide_per_Hectare, Input_Intensity, Log_Area, "
        "Log_Fertilizer, Log_Pesticide, Years_Since_2005) were combined with One-Hot Encoded State, Season, Crop, "
        "and Crop_Category. Models were evaluated on an 80/20 split (4,332 train / 1,084 test) and 5-Fold CV:"
    )

    table = doc.add_table(rows=1, cols=len(metrics_df.columns))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for i, col_name in enumerate(metrics_df.columns):
        hdr_cells[i].text = str(col_name)
    for _, row in metrics_df.iterrows():
        row_cells = table.add_row().cells
        for i, val in enumerate(row):
            row_cells[i].text = str(val)

    doc.add_heading("7. Interpretation, Limitations & Applications (Task 8)", level=1)
    doc.add_paragraph(
        "Random Forest Regressor achieved the best performance (Test R² = 0.9859, RMSE = 2.5576 T/Ha, MAE = 0.8718 T/Ha), "
        "closely followed by XGBoost (R² = 0.9811) and Linear Regression (R² = 0.9690). Key limitations include the "
        "absence of soil N-P-K/pH metrics and irrigation coverage in standard APY data. Real-world applications include "
        "regional crop zoning, fertilizer subsidy planning, and MSP procurement forecasting."
    )

    out_docx = REPORT_DIR / "Mini_Project_Report.docx"
    doc.save(out_docx)
    return out_docx


def build_pdf(metrics_df: pd.DataFrame) -> Path:
    out_pdf = REPORT_DIR / "Mini_Project_Report.pdf"
    doc = SimpleDocTemplate(str(out_pdf), pagesize=A4, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=13, textColor=colors.HexColor("#1a365d"), spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13, spaceAfter=6)
    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], fontSize=16, textColor=colors.HexColor("#1a365d"), spaceAfter=6)

    story = [
        Paragraph("State-Wise Agricultural Yield Prediction and Crop Productivity Analysis Using Machine Learning", title_style),
        Paragraph("<b>Team:</b> B24-21 | <b>Course:</b> Data Science (M23BCA503) | <b>Semester:</b> V Sem CSE (AI) | <b>MIT Mysore</b> (AY 2026–2027)", body),
        Spacer(1, 6),
        Paragraph("1. Dataset Metadata & Source", h1),
        Paragraph(
            "<b>Dataset Name:</b> Crop Profile: State-wise / District-wise Area, Production & Yield (APY)<br/>"
            "<b>Official Source:</b> https://aikosh.indiaai.gov.in/home/datasets/details/district_crop_area_production_yield_dataset.html<br/>"
            "<b>Rows:</b> 5,481 raw -> 5,416 cleaned (12 columns)",
            body,
        ),
        Paragraph("2. Problem Statement", h1),
        Paragraph(PROBLEM_STATEMENT, body),
        Paragraph("3. Project Objectives", h1),
    ]
    for obj in OBJECTIVES:
        story.append(Paragraph(obj, body))

    story.append(Paragraph("4. Data Preparation & EDA Summary (Tasks 2–4)", h1))
    story.append(Paragraph(
        "Standardized Season/Crop text casing, removed 65 duplicate rows, imputed 492 missing cells across Annual_Rainfall, "
        "Fertilizer, and Production, and capped 334 extreme outliers using crop-wise 3*IQR fences.",
        body,
    ))

    for fname in ["histograms.png", "boxplots.png", "scatterplots.png", "correlation_heatmap.png"]:
        img_path = VIZ_DIR / fname
        if img_path.exists():
            story.append(RLImage(str(img_path), width=460, height=250, kind="proportional"))
            story.append(Spacer(1, 4))

    story.append(Paragraph("5. Model Evaluation Metrics (Tasks 5–7)", h1))
    table_data = [list(metrics_df.columns)] + metrics_df.astype(str).values.tolist()
    tbl = Table(table_data, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("6. Conclusion & Real-World Applications (Task 8)", h1))
    story.append(Paragraph(
        "Random Forest Regressor achieved R² = 0.9859 (RMSE = 2.5576 T/Ha, MAE = 0.8718 T/Ha) on leakage-free features. "
        "Applications include regional crop zoning, fertilizer subsidy targeting, and MSP procurement planning.",
        body,
    ))

    doc.build(story)
    return out_pdf


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.read_csv(METRICS_CSV)
    docx_path = build_docx(metrics_df)
    pdf_path = build_pdf(metrics_df)
    print(f"Generated DOCX: {docx_path}")
    print(f"Generated PDF:  {pdf_path}")


if __name__ == "__main__":
    main()
