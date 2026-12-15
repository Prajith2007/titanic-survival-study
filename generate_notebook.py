"""Build the Titanic Passenger Survival Study Jupyter Notebook using nbformat."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def make_titanic_notebook() -> nbf.NotebookNode:
    """Create a structured, colorful EDA + ML notebook for the Titanic study."""
    nb = nbf.v4.new_notebook()
    cells: list[nbf.NotebookNode] = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Titanic Passenger Survival Study

**Author:** PRAJIT S T (CIS941)

This study analyzes the Kaggle Titanic passenger dataset (**891 passengers**) to uncover the demographic, socioeconomic, and family factors that shaped survival chances, followed by Machine Learning survival prediction models.

**Project Pipeline:**
1. Load raw Kaggle Titanic dataset (`data/titanic.csv`)
2. Inspect and clean missing values & duplicates (`data/titanic_cleaned.csv`)
3. Analyze survival by gender, passenger class, age, ticket fare, family size, title, embarkation port, and cabin
4. Export **10 colorful visualizations** (`charts/`)
5. Train and evaluate **4 ML classification models**"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import sys
from pathlib import Path

ROOT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_cleaning import load_raw_titanic, clean_titanic_data, AGE_LABELS
from src.ml_models import train_and_evaluate_models

CHARTS_DIR = ROOT_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0B1120",
    "axes.facecolor": "#111827",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#E2E8F0",
    "axes.titlecolor": "#FFFFFF",
    "xtick.color": "#CBD5E1",
    "ytick.color": "#CBD5E1",
    "text.color": "#F8FAFC",
    "grid.color": "#1E293B",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "font.size": 11,
    "axes.titlesize": 13.5,
    "axes.titleweight": "bold",
    "figure.titlesize": 15.5,
    "figure.titleweight": "bold",
})

SURV_PALETTE = {"Did Not Survive": "#FF5E5B", "Survived": "#06D6A0"}

raw_df = load_raw_titanic(ROOT_DIR / "data" / "titanic.csv")
print(f"Raw Shape: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns")
print(f"Duplicate Rows: {int(raw_df.duplicated().sum())}")
display(raw_df.isna().sum().to_frame("Missing Values"))
raw_df.head()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Data Cleaning & Feature Engineering
We handle missing values systematically:
- **Age (177 missing)**: Imputed using the median age within each `(Sex, Pclass)` group.
- **Embarked (2 missing)**: Imputed with the mode (`S` = Southampton).
- **Cabin (687 missing)**: Captured as a binary `HasCabin` indicator and extracted `Deck` (`Unknown` when missing).
- **New Features**: `Title`, `FamilySize`, `IsAlone`, `AgeGroup`, and `FareBand`."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """df, clean_report = clean_titanic_data(raw_df)
df.to_csv(ROOT_DIR / "data" / "titanic_cleaned.csv", index=False)
print("Cleaning Summary:", clean_report)
display(df[["PassengerId", "Survived", "ClassLabel", "Sex", "Age", "Title", "FamilySize", "Fare", "Deck", "EmbarkedPort"]].head())"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Overall Survival & Raw Missing Data Audit
Only **38.38%** of passengers survived (342 out of 891)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), facecolor="#0B1120")
fig.suptitle("Titanic Dataset Overview: Survival Split & Missing Data Audit", y=0.98)

surv_counts = df["SurvivedLabel"].value_counts().reindex(["Did Not Survive", "Survived"])
axes[0].pie(
    surv_counts.values,
    labels=surv_counts.index,
    autopct=lambda p: f"{p:.1f}%\\n({int(round(p * len(df) / 100))})",
    startangle=130,
    colors=["#FF5E5B", "#06D6A0"],
    pctdistance=0.74,
    wedgeprops={"width": 0.46, "edgecolor": "#0B1120", "linewidth": 3},
    textprops={"color": "#FFFFFF", "fontsize": 11.5, "fontweight": "bold"},
)
axes[0].text(0, 0, f"{len(df)}\\nPassengers", ha="center", va="center", fontsize=12.5, fontweight="bold")
axes[0].set_title("Overall Passenger Survival")

missing_s = raw_df.isna().sum()
missing_s = missing_s[missing_s > 0].sort_values(ascending=True)
bars_m = axes[1].barh(missing_s.index, missing_s.values, color=["#38BDF8", "#FBBF24", "#A855F7"], height=0.55)
axes[1].set_title("Missing Values Found Before Cleaning")
axes[1].set_xlabel("Missing Record Count")
axes[1].grid(axis="x", alpha=0.45)
for bar in bars_m:
    w = bar.get_width()
    axes[1].text(w + 10, bar.get_y() + bar.get_height() / 2, f"{int(w)} ({w/len(raw_df)*100:.1f}%)", va="center", fontweight="bold")
axes[1].set_xlim(0, missing_s.max() * 1.24)

plt.tight_layout()
fig.savefig(CHARTS_DIR / "01_overall_survival_and_missing_data.png", dpi=200, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Survival by Gender & Passenger Class
"Women and children first" and ticket class privilege strongly dictated survival outcomes."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), facecolor="#0B1120")
fig.suptitle("Primary Survival Drivers: Gender & Passenger Class", y=0.98)

sex_rate = (df.groupby("Sex")["Survived"].mean() * 100).reindex(["female", "male"])
sex_cnt = df.groupby("Sex")["Survived"].agg(["sum", "count"]).reindex(["female", "male"])
bars_sex = axes[0].bar(["Female", "Male"], sex_rate.values, color=["#EC4899", "#38BDF8"], width=0.52)
axes[0].set_title("Survival Rate by Gender")
axes[0].set_ylabel("Survival Rate (%)")
axes[0].set_ylim(0, 95)
axes[0].grid(axis="y", alpha=0.45)
for bar, (_, row) in zip(bars_sex, sex_cnt.iterrows()):
    h = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.1f}%\\n({int(row['sum'])}/{int(row['count'])})", ha="center", fontweight="bold")

cls_rate = (df.groupby("ClassLabel")["Survived"].mean() * 100).reindex(["1st Class", "2nd Class", "3rd Class"])
cls_cnt = df.groupby("ClassLabel")["Survived"].agg(["sum", "count"]).reindex(["1st Class", "2nd Class", "3rd Class"])
bars_cls = axes[1].bar(cls_rate.index, cls_rate.values, color=["#FBBF24", "#A855F7", "#FF5E5B"], width=0.55)
axes[1].set_title("Survival Rate by Passenger Class")
axes[1].set_ylabel("Survival Rate (%)")
axes[1].set_ylim(0, 82)
axes[1].grid(axis="y", alpha=0.45)
for bar, (_, row) in zip(bars_cls, cls_cnt.iterrows()):
    h = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.1f}%\\n({int(row['sum'])}/{int(row['count'])})", ha="center", fontweight="bold")

plt.tight_layout()
fig.savefig(CHARTS_DIR / "02_survival_by_gender_and_class.png", dpi=200, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Gender × Passenger Class Interaction
Looking at gender and class together reveals an extreme gap: **96.8% of 1st-Class women** survived compared to just **13.5% of 3rd-Class men**."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """pivot_gc = (df.pivot_table(index="Sex", columns="ClassLabel", values="Survived", aggfunc="mean") * 100)[["1st Class", "2nd Class", "3rd Class"]]
pivot_gc.index = ["Female", "Male"]

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), facecolor="#0B1120")
fig.suptitle("Combined Effect of Gender & Ticket Class on Survival", y=0.98)

sns.heatmap(
    pivot_gc,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    linewidths=1.2,
    linecolor="#0B1120",
    cbar_kws={"label": "Survival Rate (%)"},
    ax=axes[0],
)
axes[0].set_title("Survival Rate (%) Matrix: Gender × Class")
axes[0].set_ylabel("Gender")
axes[0].set_xlabel("Passenger Class")

gc_df = (df.groupby(["ClassLabel", "Sex"])["Survived"].mean() * 100).reset_index()
gc_df["Sex"] = gc_df["Sex"].str.title()
sns.barplot(
    data=gc_df,
    x="ClassLabel",
    y="Survived",
    hue="Sex",
    order=["1st Class", "2nd Class", "3rd Class"],
    palette={"Female": "#EC4899", "Male": "#38BDF8"},
    ax=axes[1],
)
axes[1].set_title("Grouped Survival Rate by Class & Gender")
axes[1].set_xlabel("Passenger Class")
axes[1].set_ylabel("Survival Rate (%)")
axes[1].set_ylim(0, 112)
axes[1].grid(axis="y", alpha=0.45)
axes[1].legend(title="Gender", frameon=True, facecolor="#1E293B", edgecolor="#334155")
for container in axes[1].containers:
    axes[1].bar_label(container, fmt="%.1f%%", padding=3, fontsize=9.5, fontweight="bold")

plt.tight_layout()
fig.savefig(CHARTS_DIR / "03_gender_class_interaction.png", dpi=200, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. Age Distribution & Age Group Survival
Children (`0–12`) had the highest survival rate among all age brackets."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), facecolor="#0B1120")
fig.suptitle("Age Impact on Survival Chances", y=0.98)

sns.histplot(
    data=df,
    x="Age",
    hue="SurvivedLabel",
    kde=True,
    bins=24,
    palette=SURV_PALETTE,
    alpha=0.52,
    edgecolor="#0B1120",
    ax=axes[0],
)
axes[0].set_title("Age Distribution: Survivors vs. Non-Survivors")
axes[0].set_xlabel("Age (Years)")
axes[0].set_ylabel("Passenger Count")
axes[0].grid(True, alpha=0.4)

age_rate = (df.groupby("AgeGroup", observed=False)["Survived"].mean() * 100).reindex(AGE_LABELS)
age_cnt = df.groupby("AgeGroup", observed=False)["Survived"].count().reindex(AGE_LABELS)
colors_age = ["#06D6A0", "#38BDF8", "#A855F7", "#FBBF24", "#FF5E5B"]
bars_a = axes[1].bar(range(len(age_rate)), age_rate.values, color=colors_age, width=0.58)
axes[1].set_xticks(range(len(age_rate)))
axes[1].set_xticklabels(AGE_LABELS, rotation=16, ha="right")
axes[1].set_title("Survival Rate Across Age Brackets")
axes[1].set_ylabel("Survival Rate (%)")
axes[1].set_ylim(0, 74)
axes[1].grid(axis="y", alpha=0.45)
for bar, n_cnt in zip(bars_a, age_cnt.values):
    h = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%\\n(n={n_cnt})", ha="center", fontsize=9.5, fontweight="bold")

plt.tight_layout()
fig.savefig(CHARTS_DIR / "04_age_distribution_and_groups.png", dpi=200, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6. Ticket Fare & Economic Status
Higher ticket fares strongly correlate with 1st-class cabins and much better lifeboat access."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), facecolor="#0B1120")
fig.suptitle("Ticket Fare & Socioeconomic Survival Advantage", y=0.98)

sns.boxplot(
    data=df,
    x="ClassLabel",
    y="Fare",
    hue="SurvivedLabel",
    order=["1st Class", "2nd Class", "3rd Class"],
    palette=SURV_PALETTE,
    showfliers=False,
    ax=axes[0],
)
axes[0].set_title("Fare Distribution by Class & Survival (Outliers Hidden)")
axes[0].set_xlabel("Passenger Class")
axes[0].set_ylabel("Ticket Fare (£)")
axes[0].grid(axis="y", alpha=0.45)
axes[0].legend(title="Outcome", frameon=True, facecolor="#1E293B", edgecolor="#334155")

fare_rate = (df.groupby("FareBand", observed=False)["Survived"].mean() * 100).reindex(["Low", "Medium", "High", "Luxury"])
bars_f = axes[1].bar(fare_rate.index, fare_rate.values, color=["#64748B", "#38BDF8", "#A855F7", "#FBBF24"], width=0.55)
axes[1].set_title("Survival Rate by Ticket Fare Quartile")
axes[1].set_xlabel("Fare Quartile")
axes[1].set_ylabel("Survival Rate (%)")
axes[1].set_ylim(0, 72)
axes[1].grid(axis="y", alpha=0.45)
for bar in bars_f:
    h = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", fontweight="bold")

plt.tight_layout()
fig.savefig(CHARTS_DIR / "05_fare_and_class_analysis.png", dpi=200, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 7. Family Size & Honorific Titles
Small families (**2–4 members**) survived at significantly higher rates than solo travelers or very large families (**5+**), while titles (`Mrs`, `Miss`, `Master`) capture both gender and age effects."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), facecolor="#0B1120")
fig.suptitle("Family Structure & Passenger Titles vs. Survival", y=0.98)

fam_rate = df.groupby("FamilySize")["Survived"].mean() * 100
fam_cnt = df.groupby("FamilySize")["Survived"].count()
bars_fam = axes[0].bar(fam_rate.index.astype(str), fam_rate.values, color=sns.color_palette("cool", n_colors=len(fam_rate)), width=0.6)
axes[0].set_title("Survival Rate by Total Family Size (SibSp + Parch + 1)")
axes[0].set_xlabel("Family Size")
axes[0].set_ylabel("Survival Rate (%)")
axes[0].set_ylim(0, 88)
axes[0].grid(axis="y", alpha=0.45)
for bar, n_cnt in zip(bars_fam, fam_cnt.values):
    h = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%\\n(n={n_cnt})", ha="center", fontsize=8.8, fontweight="bold")

title_rate = (df.groupby("Title")["Survived"].mean() * 100).sort_values(ascending=True)
title_cnt = df.groupby("Title")["Survived"].count().reindex(title_rate.index)
bars_t = axes[1].barh(title_rate.index, title_rate.values, color=["#FF5E5B", "#A855F7", "#FBBF24", "#38BDF8", "#06D6A0"], height=0.58)
axes[1].set_title("Survival Rate by Passenger Title")
axes[1].set_xlabel("Survival Rate (%)")
axes[1].set_xlim(0, 96)
axes[1].grid(axis="x", alpha=0.45)
for bar, n_cnt in zip(bars_t, title_cnt.values):
    w = bar.get_width()
    axes[1].text(w + 1.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}% (n={n_cnt})", va="center", fontweight="bold")

plt.tight_layout()
fig.savefig(CHARTS_DIR / "06_family_size_and_titles.png", dpi=200, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 8. Embarkation Port & Cabin Record Availability
Passengers boarding at **Cherbourg** (many 1st-class travelers) and passengers with a recorded **Cabin** had dramatically higher survival rates."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), facecolor="#0B1120")
fig.suptitle("Embarkation Port & Cabin Record Impact", y=0.98)

port_rate = (df.groupby("EmbarkedPort")["Survived"].mean() * 100).sort_values(ascending=False)
bars_p = axes[0].bar(port_rate.index, port_rate.values, color=["#06D6A0", "#38BDF8", "#FF5E5B"], width=0.52)
axes[0].set_title("Survival Rate by Embarkation Port")
axes[0].set_ylabel("Survival Rate (%)")
axes[0].set_ylim(0, 70)
axes[0].grid(axis="y", alpha=0.45)
for bar in bars_p:
    h = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", fontweight="bold")

cab_rate = (df.groupby("HasCabin")["Survived"].mean() * 100).reindex([0, 1])
bars_cab = axes[1].bar(["No Cabin Listed", "Has Cabin Listed"], cab_rate.values, color=["#FF5E5B", "#FBBF24"], width=0.5)
axes[1].set_title("Survival Rate by Cabin Record Availability")
axes[1].set_ylabel("Survival Rate (%)")
axes[1].set_ylim(0, 82)
axes[1].grid(axis="y", alpha=0.45)
for bar in bars_cab:
    h = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.1f}%", ha="center", fontweight="bold")

plt.tight_layout()
fig.savefig(CHARTS_DIR / "07_embarked_and_cabin_impact.png", dpi=200, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 9. Feature Correlation Matrix
Encoding `IsFemale` (`Sex == 'female'`) reveals how strongly gender, cabin ownership, fare, and passenger class correlate with survival."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """corr_df = df[["Survived", "Pclass", "Age", "Fare", "FamilySize", "IsAlone", "HasCabin"]].copy()
corr_df["IsFemale"] = (df["Sex"] == "female").astype(int)
corr = corr_df.corr()

fig, ax = plt.subplots(figsize=(10, 7.5), facecolor="#0B1120")
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.8,
    linecolor="#0B1120",
    ax=ax,
)
ax.set_title("Correlation Matrix of Key Survival Features", pad=12)
plt.tight_layout()
fig.savefig(CHARTS_DIR / "08_feature_correlation_heatmap.png", dpi=200, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 10. Machine Learning Survival Prediction Models
We train and evaluate **Logistic Regression**, **Decision Tree**, **Random Forest**, and **Gradient Boosting** on an 80/20 stratified holdout split + 5-fold Stratified Cross-Validation."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """ml_res = train_and_evaluate_models(df)
display(ml_res.metrics_df)
print(f"Best Performing Model: {ml_res.best_model_name}")

fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor="#0B1120")
fig.suptitle("Machine Learning Model Performance & ROC Curves", y=0.98)

melted = ml_res.metrics_df.melt(
    id_vars="Model",
    value_vars=["Test Accuracy", "F1 Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score",
)
sns.barplot(
    data=melted,
    x="Model",
    y="Score",
    hue="Metric",
    palette=["#38BDF8", "#A855F7", "#06D6A0"],
    ax=axes[0],
)
axes[0].set_title("Model Benchmark Comparison")
axes[0].set_ylim(0, 1.08)
axes[0].tick_params(axis="x", rotation=12)
axes[0].grid(axis="y", alpha=0.45)
axes[0].legend(frameon=True, facecolor="#1E293B", edgecolor="#334155")
for container in axes[0].containers:
    axes[0].bar_label(container, fmt="%.2f", padding=2, fontsize=8.5, fontweight="bold")

roc_colors = ["#06D6A0", "#FBBF24", "#38BDF8", "#EC4899"]
for (name, (fpr, tpr, auc)), col in zip(ml_res.roc_curves.items(), roc_colors):
    axes[1].plot(fpr, tpr, lw=2.5, color=col, label=f"{name} (AUC = {auc:.3f})")
axes[1].plot([0, 1], [0, 1], linestyle="--", color="#64748B", lw=1.5, label="Random Baseline")
axes[1].set_title("ROC Curves on Test Set (20% Holdout)")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].grid(True, alpha=0.45)
axes[1].legend(loc="lower right", frameon=True, facecolor="#1E293B", edgecolor="#334155")

plt.tight_layout()
fig.savefig(CHARTS_DIR / "09_ml_model_comparison_roc.png", dpi=200, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(15.5, 6), facecolor="#0B1120")
fig.suptitle(f"Model Diagnostics: {ml_res.best_model_name}", y=0.98)

sns.heatmap(
    ml_res.best_confusion_matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Pred: No", "Pred: Yes"],
    yticklabels=["Actual: No", "Actual: Yes"],
    linewidths=1.2,
    linecolor="#0B1120",
    ax=axes[0],
)
axes[0].set_title("Confusion Matrix (Test Split)")

top_fi = ml_res.feature_importance_df.head(12).iloc[::-1]
bars_fi = axes[1].barh(top_fi["Feature"], top_fi["Importance"], color=sns.color_palette("viridis", n_colors=len(top_fi)), height=0.65)
axes[1].set_title("Top 12 Most Influential Survival Predictors")
axes[1].set_xlabel("Relative Feature Importance")
axes[1].grid(axis="x", alpha=0.45)
for bar in bars_fi:
    w = bar.get_width()
    axes[1].text(w + 0.004, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9, fontweight="bold")
axes[1].set_xlim(0, top_fi["Importance"].max() * 1.18)

plt.tight_layout()
fig.savefig(CHARTS_DIR / "10_confusion_matrix_and_feature_importance.png", dpi=200, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Key Conclusions
- **Gender & Class were decisive**: Female passengers survived at **74.2%** vs. **18.9%** for males; 1st Class survived at **63.0%** vs. **24.2%** in 3rd Class.
- **Age & Family Size mattered**: Children (`0–12`) and small families (`2–4` people) had significantly better odds than solo travelers or large families (`5+`).
- **Economic status & Cabin records**: Luxury fare-band passengers and those with recorded cabins had much higher survival rates.
- **Machine Learning**: Tree-ensemble and linear classifiers accurately predict passenger survival using demographic, ticket, and family features."""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    }
    return nb


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    out_path = base / "notebooks" / "titanic_survival_study.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        nbf.write(make_titanic_notebook(), fh)
    print(f"Wrote {out_path}")
