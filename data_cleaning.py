"""Data loading, cleaning, and feature-engineering helpers for the Titanic study."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

AGE_BINS = [0, 12, 19, 35, 55, 100]
AGE_LABELS = ["Child (0-12)", "Teen (13-19)", "Young Adult (20-35)", "Adult (36-55)", "Senior (56+)"]
CLASS_LABELS = {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}
EMBARKED_NAMES = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
COMMON_TITLES = {"Mr", "Miss", "Mrs", "Master"}


def _normalize_title(name: str) -> str:
    """Extract and normalize passenger honorific title from full name."""
    raw = str(name).split(",")[1].split(".")[0].strip() if "," in str(name) else "Rare"
    aliases = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
    title = aliases.get(raw, raw)
    return title if title in COMMON_TITLES else "Rare"


def load_raw_titanic(csv_path: str | Path = "data/titanic.csv") -> pd.DataFrame:
    """Load the raw Kaggle Titanic CSV dataset."""
    return pd.read_csv(Path(csv_path))


def clean_titanic_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean missing values, remove duplicates, and engineer survival features."""
    cleaned = df.copy()

    before_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates().drop_duplicates(subset=["PassengerId"]).reset_index(drop=True)
    duplicates_removed = before_rows - len(cleaned)

    nulls_before = int(cleaned.isna().sum().sum())

    # Impute Age via (Sex, Pclass) group medians, then global median fallback
    group_age_median = cleaned.groupby(["Sex", "Pclass"])["Age"].transform("median")
    cleaned["Age"] = cleaned["Age"].fillna(group_age_median).fillna(cleaned["Age"].median())

    # Impute Embarked with most frequent port and Fare with class median if any missing
    cleaned["Embarked"] = cleaned["Embarked"].fillna(cleaned["Embarked"].mode().iloc[0])
    cleaned["Fare"] = cleaned["Fare"].fillna(cleaned.groupby("Pclass")["Fare"].transform("median"))

    # Cabin features (687 missing -> treat explicitly as 'Unknown' deck + binary flag)
    cleaned["HasCabin"] = cleaned["Cabin"].notna().astype(int)
    cleaned["Deck"] = cleaned["Cabin"].fillna("Unknown").astype(str).str[0]
    cleaned.loc[cleaned["Cabin"].isna(), "Deck"] = "Unknown"
    cleaned["Cabin"] = cleaned["Cabin"].fillna("Unknown")

    # Feature engineering
    cleaned["Title"] = cleaned["Name"].apply(_normalize_title)
    cleaned["FamilySize"] = cleaned["SibSp"] + cleaned["Parch"] + 1
    cleaned["IsAlone"] = (cleaned["FamilySize"] == 1).astype(int)
    cleaned["AgeGroup"] = pd.cut(cleaned["Age"], bins=AGE_BINS, labels=AGE_LABELS, include_lowest=True)
    cleaned["FareBand"] = pd.qcut(cleaned["Fare"], q=4, labels=["Low", "Medium", "High", "Luxury"])
    cleaned["ClassLabel"] = cleaned["Pclass"].map(CLASS_LABELS)
    cleaned["EmbarkedPort"] = cleaned["Embarked"].map(EMBARKED_NAMES)
    cleaned["SurvivedLabel"] = cleaned["Survived"].map({0: "Did Not Survive", 1: "Survived"})

    report = {
        "rows_after_cleaning": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "nulls_before": nulls_before,
        "nulls_after": int(cleaned.isna().sum().sum()),
    }
    return cleaned, report


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    raw_df = load_raw_titanic(base / "data" / "titanic.csv")
    clean_df, summary = clean_titanic_data(raw_df)
    clean_df.to_csv(base / "data" / "titanic_cleaned.csv", index=False)
    print("Cleaning report:", summary)
