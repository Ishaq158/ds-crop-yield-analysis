"""
visualization.py
----------------
Generates publication-quality EDA visualizations saved in `04_Visualizations/`:
- histograms.png
- boxplots.png
- scatterplots.png
- correlation_heatmap.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def generate_all_visualizations(
    cleaned_path: Path | None = None,
    out_dir: Path | None = None,
) -> None:
    project_root = Path(__file__).resolve().parent.parent
    if cleaned_path is None:
        cleaned_path = project_root / "01_Dataset" / "cleaned_dataset.csv"
    if out_dir is None:
        out_dir = project_root / "04_Visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cleaned_path)

    # 1. Histograms of key numerical variables
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    num_plots = [
        ("Area", "Cultivated Area (Hectares, Log Scale)", True, "#2b6cb0"),
        ("Annual_Rainfall", "Annual Rainfall (mm)", False, "#319795"),
        ("Fertilizer", "Fertilizer Usage (Tonnes, Log Scale)", True, "#dd6b20"),
        ("Yield", "Crop Yield (Tonnes / Hectare)", False, "#2f855a"),
    ]
    for ax, (col, title, use_log, color) in zip(axes.flat, num_plots):
        vals = np.log1p(df[col]) if use_log else df[col]
        sns.histplot(vals, bins=35, kde=True, ax=ax, color=color, edgecolor="white", alpha=0.8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(f"log1p({col})" if use_log else col)
        ax.set_ylabel("Record Count")
    fig.suptitle("Distributions of Key Agricultural Variables", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(out_dir / "histograms.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Boxplots across Crop Categories and Top Crops
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.boxplot(data=df, x="Crop_Category", y="Yield", hue="Crop_Category", legend=False, ax=axes[0], palette="Set2")
    axes[0].set_title("Crop Yield Distribution by Crop Category", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Crop Category")
    axes[0].set_ylabel("Yield (Tonnes / Hectare)")
    axes[0].tick_params(axis="x", rotation=20)

    sns.boxplot(data=df, x="Season", y="Annual_Rainfall", hue="Season", legend=False, ax=axes[1], palette="coolwarm")
    axes[1].set_title("Annual Rainfall Distribution by Cropping Season", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Season")
    axes[1].set_ylabel("Annual Rainfall (mm)")
    axes[1].tick_params(axis="x", rotation=20)

    fig.suptitle("Outlier & Dispersion Analysis (Boxplots)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_dir / "boxplots.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Scatterplots: Area vs Production & Fertilizer/ha vs Yield (Cereals & Commercial Crops)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sample_df = df.sample(n=min(2000, len(df)), random_state=42)

    sns.scatterplot(
        data=sample_df,
        x="Area",
        y="Production",
        hue="Crop_Category",
        alpha=0.65,
        s=30,
        ax=axes[0],
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Cultivated Area vs. Production (Log-Log Scale)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Area (Hectares)")
    axes[0].set_ylabel("Production (Tonnes)")

    cereals_df = sample_df[sample_df["Crop_Category"] == "Cereals"].copy()
    cereals_df["Fertilizer_per_Ha"] = cereals_df["Fertilizer"] / cereals_df["Area"]
    sns.scatterplot(
        data=cereals_df,
        x="Fertilizer_per_Ha",
        y="Yield",
        hue="Crop",
        alpha=0.7,
        s=35,
        ax=axes[1],
    )
    axes[1].set_title("Fertilizer Intensity vs. Yield (Cereals)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Fertilizer per Hectare (Tonnes/Ha)")
    axes[1].set_ylabel("Yield (Tonnes/Ha)")

    fig.suptitle("Bivariate Relationships in Indian Agricultural APY Data", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_dir / "scatterplots.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. Correlation Heatmap
    corr_df = df[["Crop_Year", "Area", "Annual_Rainfall", "Fertilizer", "Pesticide", "Production", "Yield"]].copy()
    corr_df["Fert_per_Ha"] = corr_df["Fertilizer"] / corr_df["Area"]
    corr_df["Pest_per_Ha"] = corr_df["Pesticide"] / corr_df["Area"]
    corr_matrix = corr_df.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        square=True,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Numerical & Engineered Features", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved 4 visualizations to: {out_dir}")


if __name__ == "__main__":
    generate_all_visualizations()
