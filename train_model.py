"""
Lab 12 - Open-Ended Lab: Delivery Time Prediction & Delay Alert System
Trains a Linear Regression pipeline (estimated delivery time in minutes) and
compares four classification pipelines (Delay Alert: >= 45 minutes) on a
stratified 60/20/20 train/validation/test split, then saves the selected
pipelines and metadata to model/models.joblib.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Food_Delivery_Times.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "models.joblib"

RANDOM_STATE = 42
CUTOFF_MIN = 45.0
TARGET_COL = "Delivery_Time_min"
ID_COL = "Order_ID"

NUMERIC_FEATURES = [
    "Distance_km",
    "Preparation_Time_min",
    "Courier_Experience_yrs",
]
CATEGORICAL_FEATURES = [
    "Weather",
    "Traffic_Level",
    "Time_of_Day",
    "Vehicle_Type",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_RANGES = {
    "Distance_km": (0.5, 20.0),
    "Preparation_Time_min": (5.0, 30.0),
    "Courier_Experience_yrs": (0.0, 10.0),
}
FEATURE_UNITS = {
    "Distance_km": "km",
    "Preparation_Time_min": "minutes",
    "Courier_Experience_yrs": "years",
}
CATEGORICAL_OPTIONS = {
    "Weather": ["Clear", "Rainy", "Foggy", "Snowy", "Windy"],
    "Traffic_Level": ["Low", "Medium", "High"],
    "Time_of_Day": ["Morning", "Afternoon", "Evening", "Night"],
    "Vehicle_Type": ["Bike", "Scooter", "Car"],
}
CLASS_LABELS = {
    0: "On-Time (< 45 min)",
    1: "Delay Alert (>= 45 min)",
}


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Create a leakage-free ColumnTransformer fit only on training data."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
        ]
    )


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Place Food_Delivery_Times.csv in data/."
        )

    # -----------------------------------------------------------------------
    # 1. Load & Inspect Dataset with Pandas
    # -----------------------------------------------------------------------
    print("=" * 72)
    print("1. PANDAS DATA INVESTIGATION")
    print("=" * 72)
    df = pd.read_csv(DATA_PATH)
    rows_before = len(df)
    print(f"Row count before cleaning: {rows_before}")
    print("\n--- df.info() ---")
    df.info()

    print("\n--- Missing values (df.isna().sum()) ---")
    print(df.isna().sum())
    print(f"Rows with at least one missing value: {df.isna().any(axis=1).sum()}")

    print("\n--- Duplicate rows ---")
    print(f"Exact duplicates (df.duplicated().sum()): {df.duplicated().sum()}")
    print(
        "Duplicates ignoring Order_ID: "
        f"{df.drop(columns=[ID_COL]).duplicated().sum()}"
    )

    # Cleaning check: drop rows only if target is missing or non-positive,
    # or exact duplicates exist. Retain the 117 rows with missing feature values
    # and impute them inside the pipelines fit strictly on training rows.
    df_clean = df.drop_duplicates().dropna(subset=[TARGET_COL]).copy()
    df_clean = df_clean[df_clean[TARGET_COL] > 0].copy()
    rows_after = len(df_clean)
    print(f"\nRow count after cleaning: {rows_after}")
    print(
        "Cleaning decision: Retained all 1,000 rows (0 duplicates, 0 missing/invalid "
        "targets). The 117 rows (11.7%) with missing feature values in Weather, "
        "Traffic_Level, Time_of_Day, or Courier_Experience_yrs are preserved and "
        "imputed inside each scikit-learn Pipeline using training-set statistics only."
    )

    # Targets & Feature Matrix (excluding Order_ID and both targets)
    y_reg = df_clean[TARGET_COL].astype(float)
    y_clf = (df_clean[TARGET_COL] >= CUTOFF_MIN).astype(int)
    X = df_clean[FEATURE_COLUMNS].copy()

    # -----------------------------------------------------------------------
    # 2. Stratified 60 / 20 / 20 Split (Reserve Test Rows First)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("2. STRATIFIED 60/20/20 SPLIT (TEST RESERVED FIRST, SEED=42)")
    print("=" * 72)
    idx_all = df_clean.index.to_numpy()
    idx_train_val, idx_test = train_test_split(
        idx_all,
        test_size=0.20,
        stratify=y_clf.loc[idx_all],
        random_state=RANDOM_STATE,
    )
    idx_train, idx_val = train_test_split(
        idx_train_val,
        test_size=0.25,  # 0.25 of 80% = 20% overall
        stratify=y_clf.loc[idx_train_val],
        random_state=RANDOM_STATE,
    )

    X_train, X_val, X_test = X.loc[idx_train], X.loc[idx_val], X.loc[idx_test]
    y_reg_train, y_reg_val, y_reg_test = (
        y_reg.loc[idx_train],
        y_reg.loc[idx_val],
        y_reg.loc[idx_test],
    )
    y_clf_train, y_clf_val, y_clf_test = (
        y_clf.loc[idx_train],
        y_clf.loc[idx_val],
        y_clf.loc[idx_test],
    )

    for name, y_part in [
        ("Train (60%)", y_clf_train),
        ("Validation (20%)", y_clf_val),
        ("Test (20%)", y_clf_test),
    ]:
        counts = y_part.value_counts().sort_index().to_dict()
        assert set(counts.keys()) == {0, 1}, f"Both classes must exist in {name}"
        pos_rate = y_part.mean() * 100
        print(
            f"{name:17s} -> n={len(y_part):3d} | "
            f"Class 0 (On-Time): {counts[0]:3d} | "
            f"Class 1 (Delay >=45m): {counts[1]:3d} ({pos_rate:.1f}%)"
        )

    # -----------------------------------------------------------------------
    # 3. Training-Set Exploration (Class Counts & Grouped Summaries)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("3. TRAINING-SET EXPLORATION")
    print("=" * 72)
    train_df = X_train.copy()
    train_df[TARGET_COL] = y_reg_train
    train_df["Delay_Alert"] = y_clf_train

    print("\n--- Grouped Summary by Traffic_Level (Training Rows) ---")
    traffic_summary = (
        train_df.groupby("Traffic_Level", dropna=False)
        .agg(
            Orders=(TARGET_COL, "count"),
            Mean_Delivery_Min=(TARGET_COL, "mean"),
            Median_Delivery_Min=(TARGET_COL, "median"),
            Delay_Rate_Pct=("Delay_Alert", lambda s: s.mean() * 100),
        )
        .round(2)
    )
    print(traffic_summary)

    print("\n--- Grouped Summary by Weather (Training Rows) ---")
    weather_summary = (
        train_df.groupby("Weather", dropna=False)
        .agg(
            Orders=(TARGET_COL, "count"),
            Mean_Delivery_Min=(TARGET_COL, "mean"),
            Delay_Rate_Pct=("Delay_Alert", lambda s: s.mean() * 100),
        )
        .round(2)
    )
    print(weather_summary)

    print("\n--- Numerical Feature Correlations with Delivery_Time_min (Training Rows) ---")
    print(
        train_df[NUMERIC_FEATURES + [TARGET_COL]]
        .corr()[TARGET_COL]
        .drop(TARGET_COL)
        .round(3)
    )

    # -----------------------------------------------------------------------
    # 4. Regression: Linear Regression vs. Training-Median Baseline
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("4. REGRESSION COMPARISON (VALIDATION SET)")
    print("=" * 72)
    train_median = float(y_reg_train.median())
    baseline_val_preds = np.full(len(y_reg_val), train_median)
    baseline_val_mae = float(mean_absolute_error(y_reg_val, baseline_val_preds))

    reg_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", LinearRegression()),
        ]
    )
    reg_pipeline.fit(X_train, y_reg_train)
    reg_val_preds = reg_pipeline.predict(X_val)
    reg_val_mae = float(mean_absolute_error(y_reg_val, reg_val_preds))

    print(f"Training median prediction : {train_median:.2f} minutes")
    print(f"Median baseline val MAE    : {baseline_val_mae:.2f} minutes")
    print(f"Linear Regression val MAE  : {reg_val_mae:.2f} minutes")
    print(
        f"MAE reduction over baseline: "
        f"{baseline_val_mae - reg_val_mae:.2f} minutes "
        f"({(1 - reg_val_mae / baseline_val_mae) * 100:.1f}%)"
    )

    # -----------------------------------------------------------------------
    # 5. Four-Classifier Comparison (Primary Metric: Recall)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("5. FOUR-CLASSIFIER COMPARISON (VALIDATION SET | PRIMARY METRIC: RECALL)")
    print("=" * 72)
    classifier_specs = [
        (
            "Logistic Regression",
            "max_iter=1000, default regularization, scaled numericals",
            True,
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        (
            "Decision Tree",
            "max_depth=5, min_samples_leaf=5",
            False,
            DecisionTreeClassifier(
                max_depth=5, min_samples_leaf=5, random_state=RANDOM_STATE
            ),
        ),
        (
            "Random Forest",
            "n_estimators=200, max_depth=8, min_samples_leaf=3",
            False,
            RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Support Vector Machine (SVM)",
            "kernel='rbf', C=1.0, scaled numericals",
            True,
            SVC(kernel="rbf", C=1.0, random_state=RANDOM_STATE),
        ),
    ]

    val_results = []
    fitted_classifiers = {}

    for clf_name, settings_str, scale_num, estimator in classifier_specs:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=scale_num)),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_clf_train)
        preds = pipe.predict(X_val)

        rec = float(recall_score(y_clf_val, preds))
        prec = float(precision_score(y_clf_val, preds))
        f1 = float(f1_score(y_clf_val, preds))
        acc = float(accuracy_score(y_clf_val, preds))
        tn, fp, fn, tp = confusion_matrix(y_clf_val, preds).ravel()

        val_results.append(
            {
                "Classifier": clf_name,
                "Key settings": settings_str,
                "Recall": rec,
                "Precision": prec,
                "F1": f1,
                "Accuracy": acc,
                "FN": int(fn),
                "FP": int(fp),
            }
        )
        fitted_classifiers[clf_name] = pipe

    results_df = pd.DataFrame(val_results)
    print(results_df.to_string(index=False))

    # Select classifier with highest Validation Recall (tie-break by F1, then Precision)
    results_sorted = results_df.sort_values(
        by=["Recall", "F1", "Precision"], ascending=False
    )
    best_row = results_sorted.iloc[0]
    best_clf_name = str(best_row["Classifier"])
    best_clf_pipeline = fitted_classifiers[best_clf_name]
    print(
        f"\nSelected Classifier: {best_clf_name} "
        f"(Val Recall={best_row['Recall']:.4f}, "
        f"Precision={best_row['Precision']:.4f}, F1={best_row['F1']:.4f})"
    )

    # -----------------------------------------------------------------------
    # 6. Final One-Time Evaluation on Reserved Test Set
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("6. FINAL ONE-TIME EVALUATION ON RESERVED TEST SET (n=200)")
    print("=" * 72)
    baseline_test_mae = float(
        mean_absolute_error(y_reg_test, np.full(len(y_reg_test), train_median))
    )
    reg_test_preds = reg_pipeline.predict(X_test)
    reg_test_mae = float(mean_absolute_error(y_reg_test, reg_test_preds))

    clf_test_preds = best_clf_pipeline.predict(X_test)
    test_recall = float(recall_score(y_clf_test, clf_test_preds))
    test_precision = float(precision_score(y_clf_test, clf_test_preds))
    test_f1 = float(f1_score(y_clf_test, clf_test_preds))
    test_acc = float(accuracy_score(y_clf_test, clf_test_preds))
    cm = confusion_matrix(y_clf_test, clf_test_preds)
    tn, fp, fn, tp = cm.ravel()

    print(f"Median baseline test MAE    : {baseline_test_mae:.2f} minutes")
    print(f"Linear Regression test MAE  : {reg_test_mae:.2f} minutes")
    print(f"\nSelected Classifier ({best_clf_name}) Test Metrics:")
    print(f"  Recall (primary) : {test_recall:.4f}")
    print(f"  Precision        : {test_precision:.4f}")
    print(f"  F1-score         : {test_f1:.4f}")
    print(f"  Accuracy         : {test_acc:.4f}")
    print("\nConfusion Matrix (rows=Actual, cols=Predicted):")
    cm_df = pd.DataFrame(
        cm,
        index=["Actual 0 (On-Time)", "Actual 1 (Delay >=45m)"],
        columns=["Pred 0 (On-Time)", "Pred 1 (Delay >=45m)"],
    )
    print(cm_df)

    # -----------------------------------------------------------------------
    # 7. Save Both Fitted Pipelines & Metadata to model/models.joblib
    # -----------------------------------------------------------------------
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "regression_pipeline": reg_pipeline,
        "classification_pipeline": best_clf_pipeline,
        "regression_model_name": "Linear Regression",
        "classification_model_name": best_clf_name,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_ranges": FEATURE_RANGES,
        "feature_units": FEATURE_UNITS,
        "categorical_options": CATEGORICAL_OPTIONS,
        "target_name": TARGET_COL,
        "target_unit": "minutes",
        "cutoff": CUTOFF_MIN,
        "class_labels": CLASS_LABELS,
        "primary_metric": "Recall",
        "random_state": RANDOM_STATE,
        "validation_metrics": {
            "baseline_mae": baseline_val_mae,
            "regression_mae": reg_val_mae,
            "classifier_table": val_results,
        },
        "test_metrics": {
            "baseline_mae": baseline_test_mae,
            "regression_mae": reg_test_mae,
            "recall": test_recall,
            "precision": test_precision,
            "f1": test_f1,
            "accuracy": test_acc,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nSaved fitted pipelines and metadata to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
