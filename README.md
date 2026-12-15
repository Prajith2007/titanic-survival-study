# 🚢 Titanic Passenger Survival Study

**Author:** **PRAJIT S T (CIS941)**

An end-to-end **Data Science & Machine Learning** study investigating what demographic, socioeconomic, and family factors affected passenger survival aboard the RMS Titanic (**891 passengers**, Kaggle Titanic dataset).

---

## 🎯 Project Scope

1. **Dataset Acquisition**: Kaggle Titanic passenger dataset (`data/titanic.csv` — 891 rows, 12 features).
2. **Data Loading & Cleaning (`src/data_cleaning.py`)**:
   - Checked for duplicates (`0` found).
   - Fixed **866 missing values** -> `0` missing values remaining in `data/titanic_cleaned.csv`:
     - `Age` (`177` missing): imputed with `(Sex, Pclass)` group medians.
     - `Embarked` (`2` missing): imputed with mode (`Southampton`).
     - `Cabin` (`687` missing): engineered `HasCabin` (`0/1`) and `Deck` (`Unknown` for missing).
   - Engineered `Title`, `FamilySize`, `IsAlone`, `AgeGroup`, and `FareBand`.
3. **Exploratory Data Analysis & Visualization (`notebooks/titanic_survival_study.ipynb`)**:
   - Generated **10 high-resolution colorful charts** (`charts/`).
4. **Machine Learning Prediction (`src/ml_models.py`)**:
   - Benchmarked 4 classifiers using a leakage-safe `ColumnTransformer` + `Pipeline` with 5-Fold Stratified Cross-Validation and an 80/20 holdout test split.
5. **Interactive Web Dashboard & Live Predictor (`app.py`)**:
   - Built with **Streamlit** & **Plotly**, including a real-time **What-If Survival Predictor**.

---

## 📊 Key Findings

- **Overall Survival Rate**: Only **38.4%** (`342` of `891` passengers) survived.
- **Gender Impact**: **74.2%** of female passengers survived vs. **18.9%** of male passengers.
- **Passenger Class**: **1st Class** passengers survived at **63.0%**, **2nd Class** at **47.3%**, and **3rd Class** at **24.2%**.
- **Gender × Class Gap**: **96.8%** of 1st-Class women survived compared to just **13.5%** of 3rd-Class men.
- **Family Size & Titles**: Small families (`2–4` members, peaking at **72%** for size 4) had far better odds than solo travelers (**30%**) or large families (`5+`). Titles `Mrs` (**79.4%**), `Miss` (**70.3%**), and `Master` (**57.5%**) strongly outperformed `Mr` (**15.7%**).
- **Ticket Fare & Cabin**: Passengers with a recorded cabin survived at much higher rates than those without, and Luxury-tier fare payers significantly outperformed Low-tier fare payers.

---

## 🤖 Machine Learning Model Benchmark

| Model | Test Accuracy | 5-Fold CV Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **84.92%** | **82.59%** | **0.8281** | **0.7681** | **0.7970** | **0.8689** |
| Gradient Boosting | 81.01% | 81.89% | 0.8070 | 0.6667 | 0.7302 | 0.8489 |
| Decision Tree | 81.01% | 80.62% | 0.7692 | 0.7246 | 0.7463 | 0.8443 |
| Random Forest | 81.01% | 82.03% | 0.8070 | 0.6667 | 0.7302 | 0.8428 |

---

## 🖼️ Visual Chart Gallery (10 Charts)

| Overall Survival & Missing Data | Gender & Passenger Class |
| :---: | :---: |
| ![Overall Survival and Missing Data](charts/01_overall_survival_and_missing_data.png) | ![Survival by Gender and Class](charts/02_survival_by_gender_and_class.png) |

| Gender × Class Interaction | Age Distribution & Groups |
| :---: | :---: |
| ![Gender Class Interaction](charts/03_gender_class_interaction.png) | ![Age Distribution and Groups](charts/04_age_distribution_and_groups.png) |

| Fare & Class Analysis | Family Size & Titles |
| :---: | :---: |
| ![Fare and Class Analysis](charts/05_fare_and_class_analysis.png) | ![Family Size and Titles](charts/06_family_size_and_titles.png) |

| Embarked Port & Cabin Impact | Feature Correlation Matrix |
| :---: | :---: |
| ![Embarked and Cabin Impact](charts/07_embarked_and_cabin_impact.png) | ![Feature Correlation Heatmap](charts/08_feature_correlation_heatmap.png) |

| ML Model Benchmark & ROC Curves | Confusion Matrix & Feature Importance |
| :---: | :---: |
| ![ML Model Comparison and ROC](charts/09_ml_model_comparison_roc.png) | ![Confusion Matrix and Feature Importance](charts/10_confusion_matrix_and_feature_importance.png) |

---

## 📁 Project Structure

```text
titanic-survival-study/
├── app.py                                # Interactive Streamlit dashboard + live ML predictor
├── requirements.txt                      # Python dependencies
├── .gitignore                            # Git ignore rules
├── .streamlit/
│   └── config.toml                       # Dark theme configuration
├── data/
│   ├── titanic.csv                       # Raw Kaggle Titanic dataset (891 rows)
│   └── titanic_cleaned.csv               # Cleaned & feature-engineered dataset (0 nulls)
├── notebooks/
│   └── titanic_survival_study.ipynb      # Executed EDA + ML Jupyter Notebook
├── src/
│   ├── data_cleaning.py                  # Data cleaning & feature engineering pipeline
│   ├── ml_models.py                      # Scikit-learn training & evaluation pipeline
│   └── generate_notebook.py              # Reproducible notebook generator
└── charts/                               # 10 exported high-resolution PNG charts
```

---

## 🚀 How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/titanic-survival-study.git
cd titanic-survival-study

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run data cleaning & notebook or launch the interactive dashboard
python src/data_cleaning.py
streamlit run app.py
```

---

**Created by PRAJIT S T (CIS941)**
