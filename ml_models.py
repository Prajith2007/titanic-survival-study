"""Machine Learning pipeline to predict Titanic passenger survival."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC_FEATURES = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "IsAlone", "HasCabin", "Pclass"]
CATEGORICAL_FEATURES = ["Sex", "Embarked", "Title", "Deck"]


@dataclass
class SurvivalModelResults:
    """Container for trained model metrics, predictions, and feature importances."""

    metrics_df: pd.DataFrame
    best_model_name: str
    best_pipeline: Pipeline
    y_test: pd.Series
    best_y_pred: np.ndarray
    best_confusion_matrix: np.ndarray
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]]
    feature_importance_df: pd.DataFrame


def build_preprocessor() -> ColumnTransformer:
    """Create leakage-safe preprocessing transformer for numeric and categorical columns."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def train_and_evaluate_models(df: pd.DataFrame, random_state: int = 42) -> SurvivalModelResults:
    """Train four classifiers, evaluate on holdout + 5-fold CV, and return full diagnostics."""
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    y = df["Survived"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=7, min_samples_leaf=3, random_state=random_state
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180, learning_rate=0.05, max_depth=3, random_state=random_state
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    rows: list[dict[str, float | str]] = []
    pipelines: dict[str, Pipeline] = {}
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", estimator)])
        cv_acc = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy").mean())
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        auc = float(roc_auc_score(y_test, y_prob))
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        rows.append(
            {
                "Model": name,
                "Test Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "CV Accuracy (5-Fold)": round(cv_acc, 4),
                "Precision": round(float(precision_score(y_test, y_pred)), 4),
                "Recall": round(float(recall_score(y_test, y_pred)), 4),
                "F1 Score": round(float(f1_score(y_test, y_pred)), 4),
                "ROC-AUC": round(auc, 4),
            }
        )
        pipelines[name] = pipe
        roc_curves[name] = (fpr, tpr, auc)

    metrics_df = pd.DataFrame(rows).sort_values(["ROC-AUC", "Test Accuracy"], ascending=False).reset_index(drop=True)
    best_name = str(metrics_df.loc[0, "Model"])
    best_pipe = pipelines[best_name]
    best_pred = best_pipe.predict(X_test)
    best_cm = confusion_matrix(y_test, best_pred)

    # Extract feature importances from best tree/forest/boosting model (or Random Forest fallback)
    imp_pipe = best_pipe if hasattr(best_pipe.named_steps["clf"], "feature_importances_") else pipelines["Random Forest"]
    feature_names = imp_pipe.named_steps["prep"].get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
    importances = imp_pipe.named_steps["clf"].feature_importances_
    fi_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    return SurvivalModelResults(
        metrics_df=metrics_df,
        best_model_name=best_name,
        best_pipeline=best_pipe,
        y_test=y_test,
        best_y_pred=best_pred,
        best_confusion_matrix=best_cm,
        roc_curves=roc_curves,
        feature_importance_df=fi_df,
    )
