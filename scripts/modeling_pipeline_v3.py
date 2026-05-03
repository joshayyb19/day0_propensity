"""
============================================================
modeling_pipeline_v3.py
Day-0 Activation Propensity Model — Production-Grade V3 Pipeline
UnionDigital Bank Wallet
============================================================
Executable:
    python modeling_pipeline_v3.py

Requires in the same directory:
    - v2_utilities.py
    - explainability.py

Input files expected by default:
    - ml_ready_features.csv
    - ml_ready_features_April.csv

Scope:
    - No feature engineering; input features are already engineered.
    - ts_acct_created is metadata for time-based splitting only.
    - OOT2 evaluation is kept fully out of training, validation, tuning,
      calibration, and threshold fitting logic except where explicitly reported
      as OOT2 performance diagnostics.
============================================================
"""

from __future__ import annotations

import json
import os
import pickle
import time
import warnings
from datetime import datetime
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import loguniform, randint, uniform

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier

from v2_utilities import (
    anova_feature_screening,
    categorical_cramers_v_pairs,
    chi_square_feature_screening,
    compute_psi_table,
    decile_lift_table,
    ks_statistic,
    oot_time_split,
    pearson_high_corr_pairs,
    walk_forward_cv,
)

from explainability import (
    explain_tree_model_shap,
    get_top_shap_reasons,
    logistic_regression_odds_ratios,
)

warnings.filterwarnings("ignore")
np.random.seed(42)


# ============================================================
# Configuration
# ============================================================

RANDOM_STATE = 42

MAIN_PATH = "/Users/joshua.dataintern/day0_propensity/data/ml_ready_features.csv"
OOT2_PATH = "/Users/joshua.dataintern/day0_propensity/data/ml_ready_features_April.csv"
TARGET = "target_funded_72h"
TS_COL = "ts_acct_created"

# Time-split cutoffs for the main modeling file.
# Adjust only if the training file date range changes.
TRAIN_END = "2026-02-14"
VAL_END = "2026-03-01"

# Business economics for threshold menu.
REVENUE_PER_FUNDER = 500.0
COST_PER_INTERVENTION = 10.0

# Tuning controls. Increase N_ITER_* if runtime budget allows.
N_SPLITS_TUNING = 5
N_ITER_LR = 20
N_ITER_XGB = 20

# SHAP controls.
SHAP_SAMPLE_SIZE = 10_000
TOP_SHAP_REASONS = 3

ARTIFACT_DIR = "artifacts"
PLOT_DIR = "plots"
REPORT_DIR = "reports"

# Current ground-truth feature set. Do not auto-discover old notebook features.
FEATURE_COLS = [
    "Married_OFW_Flag",
    "Senior_Saver_Flag",
    "DOA_Extreme_Flag",
    "High_Risk_Credit_Seeker",
    "Young_Hustler",
    "Employed_With_Purpose_Flag",
    "Young_Savings_Illusion",
    "Prime_Transactor",
    "profile_age",
    "acct_created_hour",
    "is_reg_weekend",
    "profile_monthly_txn_score",
    "is_female",
    "is_married",
    "is_ofw",
    "is_retired",
    "is_regular_employed",
    "is_gig_parttime",
    "is_missing_occupation",
    "is_missing_source_of_funds",
    "intent_is_savings",
    "intent_is_transactional",
    "intent_is_business",
    "intent_is_credit",
    "intent_is_salary",
    "intent_is_others",
    "geo_tier_Peri-Urban",
    "geo_tier_Provincial",
]

NUMERIC_FEATS_BASE = [
    "profile_age",
    "acct_created_hour",
    "profile_monthly_txn_score",
]

CATEGORICAL_FEATS_BASE = [
    feature for feature in FEATURE_COLS
    if feature not in NUMERIC_FEATS_BASE
]


# ============================================================
# General helpers
# ============================================================

def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def ensure_dirs() -> None:
    for path in [ARTIFACT_DIR, PLOT_DIR, REPORT_DIR]:
        os.makedirs(path, exist_ok=True)


def resolve_path(path: str, fallback_paths: Sequence[str] = ()) -> str:
    """Resolve a file path with optional local fallback names."""
    if os.path.exists(path):
        return path

    for candidate in fallback_paths:
        if os.path.exists(candidate):
            return candidate

    raise FileNotFoundError(
        f"Could not find '{path}'. Checked fallbacks: {list(fallback_paths)}"
    )


def validate_schema(df: pd.DataFrame, name: str) -> None:
    required = [TARGET, TS_COL] + FEATURE_COLS
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")

    unexpected_model_cols = [
        col for col in df.columns
        if col not in required
    ]

    if unexpected_model_cols:
        print(f"Note: {name} has extra columns that will be ignored: {unexpected_model_cols}")

    null_counts = df[required].isna().sum()
    null_counts = null_counts[null_counts > 0]

    if len(null_counts) > 0:
        raise ValueError(
            f"{name} contains missing values in model-required columns. "
            f"No imputation is performed in V3. Nulls:\n{null_counts}"
        )


def safe_one_hot_encoder() -> OneHotEncoder:
    """Create OneHotEncoder compatible with recent and older sklearn versions."""
    try:
        return OneHotEncoder(
            drop="first",
            sparse_output=False,
            handle_unknown="ignore",
        )
    except TypeError:
        return OneHotEncoder(
            drop="first",
            sparse=False,
            handle_unknown="ignore",
        )


def prepare_xgb_matrix(
    df: pd.DataFrame,
    features: Sequence[str],
    categorical_features: Sequence[str],
) -> pd.DataFrame:
    """Prepare a DataFrame for XGBoost native categorical support."""
    out = df[list(features)].copy()

    for col in categorical_features:
        # Current dataset is numeric/binary; cast categoricals consistently.
        out[col] = pd.to_numeric(out[col], errors="raise").astype(int).astype("category")

    for col in features:
        if col not in categorical_features:
            out[col] = pd.to_numeric(out[col], errors="raise")

    return out


def align_xgb_categories(matrices: Sequence[pd.DataFrame], categorical_features: Sequence[str]) -> None:
    """Align pandas category levels across train/validation matrices only."""
    for col in categorical_features:
        all_categories = sorted(
            set().union(*[set(matrix[col].cat.categories) for matrix in matrices])
        )
        for matrix in matrices:
            matrix[col] = matrix[col].cat.set_categories(all_categories)


def make_lr_pipeline(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    C: float = 1.0,
    penalty: str = "l2",
    class_weight: Any = "balanced",
) -> Pipeline:
    """Create Logistic Regression pipeline with scaling and one-hot encoding."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(numeric_features)),
            ("cat", safe_one_hot_encoder(), list(categorical_features)),
        ],
        remainder="drop",
    )

    classifier = LogisticRegression(
        max_iter=5000,
        random_state=RANDOM_STATE,
        solver="saga",
        C=C,
        penalty=penalty,
        class_weight=class_weight,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def compute_scale_pos_weight(y: Sequence[int]) -> float:
    y = np.asarray(y)
    neg = int((y == 0).sum())
    pos = int((y == 1).sum())

    if pos == 0:
        raise ValueError("Cannot compute scale_pos_weight because there are no positives.")

    return neg / pos


def make_xgb_model(scale_pos_weight: float, **params: Any) -> XGBClassifier:
    """Create XGBoost classifier with native categorical support."""
    base_params = {
        "enable_categorical": True,
        "scale_pos_weight": scale_pos_weight,
        "random_state": RANDOM_STATE,
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "verbosity": 0,
        "n_jobs": -1,
    }
    base_params.update(params)
    return XGBClassifier(**base_params)


def evaluate_scores(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute ranking, calibration, and point metrics for one score vector."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)

    ks = ks_statistic(y_true, y_score)

    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "ks": float(ks["ks_statistic"]),
        "brier": float(brier_score_loss(y_true, y_score)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "flagged_users": int(y_pred.sum()),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def point_metrics_at_thresholds(
    y_true: Sequence[int],
    y_score: Sequence[float],
    thresholds: Dict[str, float],
) -> pd.DataFrame:
    """Compute precision, recall, F1, and flagged users at named thresholds."""
    rows = []
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    for name, threshold in thresholds.items():
        y_pred = (y_score >= threshold).astype(int)
        rows.append({
            "threshold_name": name,
            "threshold": float(threshold),
            "flagged_users": int(y_pred.sum()),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
        })

    return pd.DataFrame(rows)


def plot_precision_recall_curve(
    y_true: Sequence[int],
    score_dict: Dict[str, Sequence[float]],
    output_path: str,
) -> None:
    plt.figure(figsize=(8, 6))

    for name, scores in score_dict.items():
        precision, recall, _ = precision_recall_curve(y_true, scores)
        pr_auc = average_precision_score(y_true, scores)
        plt.plot(recall, precision, linewidth=2, label=f"{name} PR-AUC={pr_auc:.4f}")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve — OOT2")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def plot_calibration_curve(
    y_true: Sequence[int],
    uncalibrated_scores: Sequence[float],
    calibrated_scores: Sequence[float],
    output_path: str,
) -> None:
    plt.figure(figsize=(8, 6))

    for label, scores in [
        ("XGBoost uncalibrated", uncalibrated_scores),
        ("XGBoost calibrated", calibrated_scores),
    ]:
        prob_true, prob_pred = calibration_curve(
            y_true,
            scores,
            n_bins=10,
            strategy="quantile",
        )
        plt.plot(prob_pred, prob_true, marker="o", linewidth=2, label=label)

    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="gray", label="Perfect calibration")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed funding rate")
    plt.title("Calibration Curve / Reliability Diagram — OOT2")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def plot_roc_and_lift(
    y_true: Sequence[int],
    score_dict: Dict[str, Sequence[float]],
    lift_table: pd.DataFrame,
    output_path: str,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    for name, scores in score_dict.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        ax1.plot(fpr, tpr, linewidth=2, label=f"{name} AUC={auc:.4f}")

    ax1.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="gray")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve — OOT2")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.bar(lift_table["decile"].astype(str), lift_table["lift"], edgecolor="white")
    ax2.axhline(1.0, linestyle="--", linewidth=1, color="gray")
    ax2.set_xlabel("Decile, 1 = highest score")
    ax2.set_ylabel("Lift vs baseline")
    ax2.set_title("Decile Lift — Calibrated XGBoost")
    ax2.grid(axis="y", alpha=0.3)

    for idx, row in lift_table.iterrows():
        ax2.text(
            idx,
            row["lift"] + 0.03,
            f"{row['lift']:.2f}",
            ha="center",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def threshold_optimization_menu(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    revenue_per_funder: float,
    cost_per_intervention: float,
    thresholds: Sequence[float] = tuple(np.round(np.arange(0.10, 0.91, 0.05), 2)),
) -> pd.DataFrame:
    """Create threshold economics table for CRM targeting."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    rows = []

    for threshold in thresholds:
        y_pred = (y_score >= threshold).astype(int)
        flagged_users = int(y_pred.sum())
        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        expected_funders = flagged_users * precision
        net_gain = (
            expected_funders * revenue_per_funder
            - flagged_users * cost_per_intervention
        )

        rows.append({
            "threshold": float(threshold),
            "flagged_users": flagged_users,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "expected_funders": float(expected_funders),
            "net_gain": float(net_gain),
        })

    out = pd.DataFrame(rows)
    out["is_max_net_gain"] = False
    out["is_max_precision_recall_ge_50"] = False

    if len(out) > 0:
        out.loc[out["net_gain"].idxmax(), "is_max_net_gain"] = True

    eligible = out[out["recall"] >= 0.50]
    if len(eligible) > 0:
        out.loc[eligible["precision"].idxmax(), "is_max_precision_recall_ge_50"] = True

    return out


def calibrate_prefit_classifier(
    fitted_model: Any,
    X_cal: pd.DataFrame,
    y_cal: Sequence[int],
    *,
    method: str = "isotonic",
) -> CalibratedClassifierCV:
    """
    Calibrate an already-fitted classifier using validation data.

    Compatible with both newer sklearn FrozenEstimator API and older cv='prefit'.
    """
    try:
        from sklearn.frozen import FrozenEstimator
        calibrator = CalibratedClassifierCV(
            estimator=FrozenEstimator(fitted_model),
            method=method,
        )
    except Exception:
        calibrator = CalibratedClassifierCV(
            estimator=fitted_model,
            method=method,
            cv="prefit",
        )

    calibrator.fit(X_cal, y_cal)
    return calibrator


def json_default(obj: Any) -> Any:
    """JSON serializer for numpy, pandas, and timestamp objects."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, set):
        return sorted(list(obj))
    return str(obj)


def save_pickle(obj: Any, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


# ============================================================
# Main pipeline
# ============================================================

def main() -> None:
    ensure_dirs()

    # ========================================================
    # Phase 0: Load data and define configurable economics
    # ========================================================
    section("PHASE 0 — LOAD DATA & CONFIGURATION")

    main_path = resolve_path(MAIN_PATH, fallback_paths=["ml_ready_features (1).csv"])
    oot2_path = resolve_path(OOT2_PATH, fallback_paths=[])

    main_df = pd.read_csv(main_path)
    oot2_df = pd.read_csv(oot2_path)

    validate_schema(main_df, "main_df")
    validate_schema(oot2_df, "oot2_df")

    main_df[TS_COL] = pd.to_datetime(main_df[TS_COL], errors="raise")
    oot2_df[TS_COL] = pd.to_datetime(oot2_df[TS_COL], errors="raise")

    print(f"Main file : {main_path}")
    print(f"OOT2 file : {oot2_path}")
    print(f"Main data : {main_df.shape[0]:,} rows × {main_df.shape[1]} cols")
    print(f"OOT2 data : {oot2_df.shape[0]:,} rows × {oot2_df.shape[1]} cols")
    print(f"Main target rate : {main_df[TARGET].mean() * 100:.2f}%")
    print(f"OOT2 target rate : {oot2_df[TARGET].mean() * 100:.2f}%")
    print(f"Revenue per funder: {REVENUE_PER_FUNDER:.2f}")
    print(f"Cost per intervention: {COST_PER_INTERVENTION:.2f}")

    # ========================================================
    # Phase 1: OOT split
    # ========================================================
    section("PHASE 1 — TIME-BASED OOT SPLIT")

    splits = oot_time_split(
        df=main_df,
        timestamp_col=TS_COL,
        cutoff_dates=[TRAIN_END, VAL_END],
        sort=True,
        reset_index=True,
    )

    train_df = splits["train"]
    val_df = splits["val"]
    unused_main_test_df = splits["test"]

    for label, df_part in [
        ("Train", train_df),
        ("Validation", val_df),
        ("Unused main post-val", unused_main_test_df),
        ("OOT2", oot2_df),
    ]:
        if len(df_part) == 0:
            print(f"{label:<22} n=0")
            continue

        print(
            f"{label:<22} n={len(df_part):>8,} "
            f"target={df_part[TARGET].mean() * 100:>6.2f}% "
            f"range={df_part[TS_COL].min().date()} → {df_part[TS_COL].max().date()}"
        )

    # ========================================================
    # Phase 2: Feature classification
    # ========================================================
    section("PHASE 2 — FEATURE CLASSIFICATION")

    all_features = list(FEATURE_COLS)
    numeric_features = list(NUMERIC_FEATS_BASE)
    categorical_features = list(CATEGORICAL_FEATS_BASE)

    print(f"Total features: {len(all_features)}")
    print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Categorical/binary features ({len(categorical_features)}): {categorical_features}")

    # ========================================================
    # Phase 3: Chi-square and ANOVA screening, train only
    # ========================================================
    section("PHASE 3 — TRAIN-ONLY STATISTICAL SCREENING")

    chi2_report = chi_square_feature_screening(
        train_df=train_df,
        target_col=TARGET,
        categorical_features=categorical_features,
    )
    chi2_report.to_csv(os.path.join(REPORT_DIR, "chi_square_report.csv"), index=False)
    print("Chi-square screening, top 10 by Cramér's V:")
    print(
        chi2_report[["feature", "chi2_stat", "p_value", "cramers_v", "note"]]
        .head(10)
        .to_string(index=False)
    )

    anova_report = anova_feature_screening(
        train_df=train_df,
        target_col=TARGET,
        numeric_features=numeric_features,
    )
    anova_report.to_csv(os.path.join(REPORT_DIR, "anova_report.csv"), index=False)
    print("\nANOVA screening:")
    print(anova_report[["feature", "f_stat", "p_value", "note"]].to_string(index=False))

    # ========================================================
    # Phase 4: Multicollinearity resolution
    # ========================================================
    section("PHASE 4 — MULTICOLLINEARITY DETECTION & RESOLUTION")

    pearson_pairs = pearson_high_corr_pairs(
        df=train_df,
        numeric_features=numeric_features,
        threshold=0.85,
    )
    cramers_pairs = categorical_cramers_v_pairs(
        df=train_df,
        categorical_features=categorical_features,
        threshold=0.80,
    )

    pearson_pairs.to_csv(os.path.join(REPORT_DIR, "pearson_high_corr_pairs.csv"), index=False)
    cramers_pairs.to_csv(os.path.join(REPORT_DIR, "categorical_cramers_v_pairs.csv"), index=False)

    print("Pearson high-correlation pairs:")
    print("None" if pearson_pairs.empty else pearson_pairs.to_string(index=False))
    print("\nCramér's V high-association pairs:")
    print("None" if cramers_pairs.empty else cramers_pairs.to_string(index=False))

    chi2_strength = chi2_report.set_index("feature")["cramers_v"].to_dict()
    max_f = anova_report["f_stat"].max()
    anova_strength = {
        row["feature"]: row["f_stat"] / max_f if max_f and max_f > 0 else 0.0
        for _, row in anova_report.iterrows()
    }

    features_to_drop = set()

    for _, row in pearson_pairs.iterrows():
        f1, f2 = row["feature_1"], row["feature_2"]
        s1 = anova_strength.get(f1, 0.0)
        s2 = anova_strength.get(f2, 0.0)
        drop = f2 if s1 >= s2 else f1
        features_to_drop.add(drop)
        print(f"Pearson drop candidate: {drop} weaker of {f1} vs {f2}")

    for _, row in cramers_pairs.iterrows():
        f1, f2 = row["feature_1"], row["feature_2"]
        s1 = chi2_strength.get(f1, 0.0)
        s2 = chi2_strength.get(f2, 0.0)
        drop = f2 if s1 >= s2 else f1
        features_to_drop.add(drop)
        print(f"Cramér's V drop candidate: {drop} weaker of {f1} vs {f2}")

    final_features = [feature for feature in all_features if feature not in features_to_drop]
    final_numeric = [feature for feature in numeric_features if feature not in features_to_drop]
    final_categorical = [feature for feature in categorical_features if feature not in features_to_drop]

    print(f"\nDropped features: {sorted(features_to_drop) if features_to_drop else 'None'}")
    print(f"Final feature count: {len(final_features)}")

    # ========================================================
    # Phase 5: Encoding, dual path
    # ========================================================
    section("PHASE 5 — ENCODING & MATRIX PREPARATION")

    y_train = train_df[TARGET].astype(int).values
    y_val = val_df[TARGET].astype(int).values
    y_test = oot2_df[TARGET].astype(int).values

    X_train_xgb = prepare_xgb_matrix(train_df, final_features, final_categorical)
    X_val_xgb = prepare_xgb_matrix(val_df, final_features, final_categorical)
    X_test_xgb = prepare_xgb_matrix(oot2_df, final_features, final_categorical)
    # Align category levels using train + validation only.
    # OOT2 may contain unseen categories; XGBoost handles those as missing/unseen
    # under native categorical processing.
    align_xgb_categories([X_train_xgb, X_val_xgb], final_categorical)

    X_train_lr = train_df[final_features].copy()
    X_val_lr = val_df[final_features].copy()
    X_test_lr = oot2_df[final_features].copy()

    scale_pos_weight = compute_scale_pos_weight(y_train)

    print(f"XGBoost train matrix: {X_train_xgb.shape}")
    print(f"LR train matrix     : {X_train_lr.shape}")
    print(f"Train positive rate : {y_train.mean() * 100:.2f}%")
    print(f"scale_pos_weight   : {scale_pos_weight:.3f}")

    # ========================================================
    # Phase 6: Walk-forward CV, XGBoost stability
    # ========================================================
    section("PHASE 6 — WALK-FORWARD CV STABILITY")

    # Intentional: this stability diagnostic uses the full historical main file
    # (including post-validation rows). Final model evaluation is still done on
    # the separate OOT2 holdout.
    wf_df = main_df[[TARGET, TS_COL] + final_features].copy()
    for col in final_categorical:
        wf_df[col] = pd.to_numeric(wf_df[col], errors="raise").astype(int).astype("category")

    def wf_xgb_factory() -> XGBClassifier:
        return make_xgb_model(
            scale_pos_weight=scale_pos_weight,
            n_estimators=300,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
        )

    fold_metrics, fold_importances, stability = walk_forward_cv(
        df=wf_df,
        target_col=TARGET,
        feature_cols=final_features,
        model_factory=wf_xgb_factory,
        timestamp_col=TS_COL,
        n_splits=5,
    )

    fold_metrics.to_csv(os.path.join(REPORT_DIR, "walk_forward_metrics.csv"), index=False)
    fold_importances.to_csv(os.path.join(REPORT_DIR, "walk_forward_importances.csv"), index=False)
    stability.to_csv(os.path.join(REPORT_DIR, "walk_forward_feature_stability.csv"), index=False)

    print(fold_metrics[["fold", "train_rows", "val_rows", "auc", "pr_auc"]].to_string(index=False))
    print(
        f"Mean AUC={fold_metrics['auc'].mean():.4f} ± {fold_metrics['auc'].std():.4f}; "
        f"Mean PR-AUC={fold_metrics['pr_auc'].mean():.4f} ± {fold_metrics['pr_auc'].std():.4f}"
    )

    # ========================================================
    # Phase 7: Hyperparameter tuning
    # ========================================================
    section("PHASE 7 — HYPERPARAMETER TUNING")

    tscv = TimeSeriesSplit(n_splits=N_SPLITS_TUNING)

    lr_base = make_lr_pipeline(
        numeric_features=final_numeric,
        categorical_features=final_categorical,
    )

    lr_param_dist = {
        "classifier__C": loguniform(1e-3, 1e3),
        "classifier__penalty": ["l1", "l2"],
        "classifier__class_weight": [None, "balanced"],
    }

    print("Tuning Logistic Regression...")
    t0 = time.time()
    lr_search = RandomizedSearchCV(
        estimator=lr_base,
        param_distributions=lr_param_dist,
        n_iter=N_ITER_LR,
        scoring="average_precision",
        cv=tscv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    lr_search.fit(X_train_lr, y_train)
    print(f"LR tuning done in {time.time() - t0:.1f}s")
    print(f"Best LR PR-AUC CV: {lr_search.best_score_:.4f}")
    print(f"Best LR params: {lr_search.best_params_}")

    xgb_base = make_xgb_model(scale_pos_weight=scale_pos_weight)

    xgb_param_dist = {
        "max_depth": randint(2, 7),
        "learning_rate": loguniform(0.01, 0.20),
        "subsample": uniform(0.60, 0.40),
        "colsample_bytree": uniform(0.60, 0.40),
        "n_estimators": randint(200, 800),
    }

    print("\nTuning XGBoost...")
    t0 = time.time()
    xgb_search = RandomizedSearchCV(
        estimator=xgb_base,
        param_distributions=xgb_param_dist,
        n_iter=N_ITER_XGB,
        scoring="average_precision",
        cv=tscv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    xgb_search.fit(X_train_xgb, y_train)
    print(f"XGBoost tuning done in {time.time() - t0:.1f}s")
    print(f"Best XGBoost PR-AUC CV: {xgb_search.best_score_:.4f}")
    print(f"Best XGBoost params: {xgb_search.best_params_}")

    pd.DataFrame(lr_search.cv_results_).to_csv(os.path.join(REPORT_DIR, "lr_random_search_results.csv"), index=False)
    pd.DataFrame(xgb_search.cv_results_).to_csv(os.path.join(REPORT_DIR, "xgb_random_search_results.csv"), index=False)

    # ========================================================
    # Phase 8: Final training and XGBoost calibration
    # ========================================================
    section("PHASE 8 — FINAL TRAINING & PROBABILITY CALIBRATION")

    lr_final = clone(lr_search.best_estimator_)
    lr_final.fit(X_train_lr, y_train)

    xgb_final_params = dict(xgb_search.best_params_)
    # Early stopping is applied after tuning, using validation only.
    xgb_final = make_xgb_model(
        scale_pos_weight=scale_pos_weight,
        **xgb_final_params,
    )

    xgb_final.fit(
        X_train_xgb,
        y_train,
        eval_set=[(X_val_xgb, y_val)],
        early_stopping_rounds=30,
        verbose=False,
    )

    xgb_val_uncalibrated = xgb_final.predict_proba(X_val_xgb)[:, 1]
    print(f"Validation PR-AUC before calibration: {average_precision_score(y_val, xgb_val_uncalibrated):.4f}")

    xgb_calibrated = calibrate_prefit_classifier(
        fitted_model=xgb_final,
        X_cal=X_val_xgb,
        y_cal=y_val,
        method="isotonic",
    )

    xgb_val_calibrated = xgb_calibrated.predict_proba(X_val_xgb)[:, 1]
    print(f"Validation PR-AUC after calibration : {average_precision_score(y_val, xgb_val_calibrated):.4f}")

    # ========================================================
    # Phase 9: Comprehensive OOT2 evaluation
    # ========================================================
    section("PHASE 9 — COMPREHENSIVE OOT2 EVALUATION")

    lr_proba = lr_final.predict_proba(X_test_lr)[:, 1]
    xgb_uncalibrated_proba = xgb_final.predict_proba(X_test_xgb)[:, 1]
    xgb_calibrated_proba = xgb_calibrated.predict_proba(X_test_xgb)[:, 1]

    top_decile_threshold = float(np.quantile(xgb_calibrated_proba, 0.90))

    model_scores = {
        "Logistic Regression": lr_proba,
        "XGBoost Uncalibrated": xgb_uncalibrated_proba,
        "XGBoost Calibrated": xgb_calibrated_proba,
    }

    model_comparison_rows = []
    for model_name, scores in model_scores.items():
        metrics = evaluate_scores(y_test, scores, threshold=0.5)
        model_comparison_rows.append({
            "model": model_name,
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "ks": metrics["ks"],
            "brier": metrics["brier"],
            "precision_at_0_5": metrics["precision"],
            "recall_at_0_5": metrics["recall"],
            "f1_at_0_5": metrics["f1"],
            "flagged_at_0_5": metrics["flagged_users"],
        })

    model_comparison = pd.DataFrame(model_comparison_rows).sort_values("pr_auc", ascending=False)
    model_comparison.to_csv(os.path.join(REPORT_DIR, "model_comparison_oot2.csv"), index=False)
    print(model_comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    threshold_metrics = point_metrics_at_thresholds(
        y_true=y_test,
        y_score=xgb_calibrated_proba,
        thresholds={
            "default_0_5": 0.50,
            "top_decile_cutoff": top_decile_threshold,
        },
    )
    threshold_metrics.to_csv(os.path.join(REPORT_DIR, "point_metrics_thresholds_oot2.csv"), index=False)
    print("\nPoint metrics for calibrated XGBoost:")
    print(threshold_metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    lift_table = decile_lift_table(y_test, xgb_calibrated_proba, n_bins=10)
    lift_table.to_csv(os.path.join(REPORT_DIR, "decile_lift_table_oot2.csv"), index=False)
    print("\nDecile lift table, calibrated XGBoost:")
    print(lift_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    ks_xgb_cal = ks_statistic(y_test, xgb_calibrated_proba)
    print(f"\nCalibrated XGBoost KS: {ks_xgb_cal['ks_statistic']:.4f}")

    calibration_plot_path = os.path.join(PLOT_DIR, "calibration_curve_oot2.png")
    pr_curve_path = os.path.join(PLOT_DIR, "precision_recall_curve_oot2.png")
    roc_lift_path = os.path.join(PLOT_DIR, "roc_and_decile_lift_oot2.png")

    plot_calibration_curve(
        y_true=y_test,
        uncalibrated_scores=xgb_uncalibrated_proba,
        calibrated_scores=xgb_calibrated_proba,
        output_path=calibration_plot_path,
    )
    plot_precision_recall_curve(
        y_true=y_test,
        score_dict=model_scores,
        output_path=pr_curve_path,
    )
    plot_roc_and_lift(
        y_true=y_test,
        score_dict={
            "Logistic Regression": lr_proba,
            "XGBoost Calibrated": xgb_calibrated_proba,
        },
        lift_table=lift_table,
        output_path=roc_lift_path,
    )

    print(f"Saved calibration plot: {calibration_plot_path}")
    print(f"Saved PR curve: {pr_curve_path}")
    print(f"Saved ROC/lift plot: {roc_lift_path}")

    # ========================================================
    # Phase 10: Threshold optimisation business menu
    # ========================================================
    section("PHASE 10 — THRESHOLD OPTIMISATION BUSINESS MENU")

    threshold_menu = threshold_optimization_menu(
        y_true=y_test,
        y_score=xgb_calibrated_proba,
        revenue_per_funder=REVENUE_PER_FUNDER,
        cost_per_intervention=COST_PER_INTERVENTION,
    )
    threshold_menu.to_csv(os.path.join(REPORT_DIR, "threshold_optimization_menu.csv"), index=False)

    print(threshold_menu.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    max_net_gain_row = threshold_menu.loc[threshold_menu["net_gain"].idxmax()].to_dict()

    eligible_precision = threshold_menu[threshold_menu["recall"] >= 0.50]
    if len(eligible_precision) > 0:
        precision_recall_row = eligible_precision.loc[eligible_precision["precision"].idxmax()].to_dict()
    else:
        precision_recall_row = None

    optimal_threshold = float(max_net_gain_row["threshold"])

    print(f"\nMax Net Gain threshold: {optimal_threshold:.2f}")
    if precision_recall_row is not None:
        print(
            "Max Precision with Recall >= 0.50 threshold: "
            f"{precision_recall_row['threshold']:.2f}"
        )
    else:
        print("No threshold achieved Recall >= 0.50 in the scanned menu.")

    # ========================================================
    # Phase 11: Explainability
    # ========================================================
    section("PHASE 11 — EXPLAINABILITY")

    odds_ratio_table = logistic_regression_odds_ratios(lr_final)
    odds_ratio_table.to_csv(os.path.join(REPORT_DIR, "logistic_regression_odds_ratios.csv"), index=False)

    top_positive = odds_ratio_table.head(10)
    top_negative = odds_ratio_table.tail(10).sort_values("coefficient")

    print("Top 10 positive Logistic Regression drivers:")
    print(
        top_positive[["feature", "coefficient", "odds_ratio", "interpretation"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print("\nTop 10 negative Logistic Regression drivers:")
    print(
        top_negative[["feature", "coefficient", "odds_ratio", "interpretation"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    shap_sample_n = min(SHAP_SAMPLE_SIZE, len(X_test_xgb))
    X_shap_sample = X_test_xgb.sample(n=shap_sample_n, random_state=RANDOM_STATE)

    shap_summary = explain_tree_model_shap(
        model=xgb_final,
        X_sample=X_shap_sample,
        feature_names=final_features,
        output_dir=PLOT_DIR,
        prefix="xgb_calibrated_base_model_oot2_sample",
        top_n=20,
        dependence_top_k=3,
        make_plots=True,
    )

    shap_importance = shap_summary["feature_importance"]
    shap_importance.to_csv(os.path.join(REPORT_DIR, "xgb_shap_feature_importance.csv"), index=False)

    print("\nTop 10 XGBoost SHAP drivers:")
    print(shap_importance.head(10).to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nSHAP plots:")
    for label, path in shap_summary["plot_paths"].items():
        print(f"  {label}: {path}")

    # Compute SHAP for every OOT2 row for top-3 CRM reasons.
    print(f"Running full OOT2 SHAP pass on {len(X_test_xgb):,} rows...")
    shap_all = explain_tree_model_shap(
        model=xgb_final,
        X_sample=X_test_xgb,
        feature_names=final_features,
        output_dir=PLOT_DIR,
        prefix="xgb_oot2_all",
        make_plots=False,
    )
    top_reasons = get_top_shap_reasons(
        shap_values=shap_all["shap_values"],
        X=X_test_xgb,
        feature_names=final_features,
        top_k=TOP_SHAP_REASONS,
    )

    # ========================================================
    # Phase 12: PSI, Train vs OOT2
    # ========================================================
    section("PHASE 12 — PSI TRAIN VS OOT2")

    psi_report = compute_psi_table(
        expected_df=train_df,
        actual_df=oot2_df,
        feature_cols=final_features,
        bins=10,
    )
    psi_report.to_csv(os.path.join(REPORT_DIR, "psi_train_vs_oot2.csv"), index=False)
    print(psi_report.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    # PSI plot.
    psi_sorted = psi_report.sort_values("psi", ascending=True)
    color_map = {
        "Stable": "#2E7D32",
        "Monitor": "#F9A825",
        "Unstable": "#C62828",
        "Undefined": "#757575",
    }
    plt.figure(figsize=(10, max(6, 0.35 * len(psi_sorted))))
    plt.barh(
        psi_sorted["feature"],
        psi_sorted["psi"],
        color=[color_map.get(status, "#757575") for status in psi_sorted["status"]],
    )
    plt.axvline(0.10, linestyle="--", linewidth=1, color="#F9A825", label="Monitor 0.10")
    plt.axvline(0.20, linestyle="--", linewidth=1, color="#C62828", label="Unstable 0.20")
    plt.xlabel("PSI")
    plt.title("Population Stability Index — Train vs OOT2")
    plt.grid(axis="x", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    psi_plot_path = os.path.join(PLOT_DIR, "psi_train_vs_oot2.png")
    plt.savefig(psi_plot_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved PSI plot: {psi_plot_path}")

    # ========================================================
    # Phase 13: Score output CSV
    # ========================================================
    section("PHASE 13 — SCORE OUTPUT CSV")

    score_df = pd.DataFrame(index=oot2_df.index)
    score_df[TS_COL] = oot2_df[TS_COL].values
    score_df[TARGET] = oot2_df[TARGET].astype(int).values
    score_df["propensity_score_uncalibrated_xgb"] = xgb_uncalibrated_proba
    score_df["propensity_score_calibrated"] = xgb_calibrated_proba
    score_df["propensity_score_lr"] = lr_proba
    score_df["score_rank"] = score_df["propensity_score_calibrated"].rank(
        ascending=False,
        method="first",
    ).astype(int)
    score_df["score_percentile"] = (
        100.0 * (1.0 - (score_df["score_rank"] - 1) / len(score_df))
    ).round(2)
    score_df["sms_threshold"] = optimal_threshold
    score_df["sms_target_flag"] = (
        score_df["propensity_score_calibrated"] >= optimal_threshold
    ).astype(int)
    score_df["top_decile_threshold"] = top_decile_threshold
    score_df["top_decile_flag"] = (
        score_df["propensity_score_calibrated"] >= top_decile_threshold
    ).astype(int)

    for rank_idx in range(TOP_SHAP_REASONS):
        score_df[f"top_shap_{rank_idx + 1}_feature"] = [
            row["top_reasons"][rank_idx]["feature"] for row in top_reasons
        ]
        score_df[f"top_shap_{rank_idx + 1}_value"] = [
            row["top_reasons"][rank_idx]["feature_value"] for row in top_reasons
        ]
        score_df[f"top_shap_{rank_idx + 1}_impact"] = [
            row["top_reasons"][rank_idx]["shap_value"] for row in top_reasons
        ]
        score_df[f"top_shap_{rank_idx + 1}_direction"] = [
            row["top_reasons"][rank_idx]["direction"] for row in top_reasons
        ]

    scored_output_path = "scored_oot2_v3.csv"
    score_df.to_csv(scored_output_path, index=False)

    print(f"Scored OOT2 rows: {len(score_df):,}")
    print(f"Optimal SMS threshold: {optimal_threshold:.2f}")
    print(f"SMS target users: {score_df['sms_target_flag'].sum():,}")
    print(f"Top-decile users: {score_df['top_decile_flag'].sum():,}")
    print(f"Saved scored output: {scored_output_path}")

    # ========================================================
    # Phase 14: Save artifacts and model card
    # ========================================================
    section("PHASE 14 — SAVE ARTIFACTS & MODEL CARD")

    calibrated_model_path = os.path.join(ARTIFACT_DIR, "xgb_calibrated_model.pkl")
    xgb_model_path = os.path.join(ARTIFACT_DIR, "xgb_uncalibrated_model.pkl")
    lr_pipeline_path = os.path.join(ARTIFACT_DIR, "lr_pipeline.pkl")
    lr_preprocessor_path = os.path.join(ARTIFACT_DIR, "lr_preprocessor.pkl")

    save_pickle(xgb_calibrated, calibrated_model_path)
    save_pickle(xgb_final, xgb_model_path)
    save_pickle(lr_final, lr_pipeline_path)
    save_pickle(lr_final.named_steps["preprocessor"], lr_preprocessor_path)

    threshold_menu_records = threshold_menu.to_dict(orient="records")
    model_comparison_records = model_comparison.to_dict(orient="records")
    psi_records = psi_report.to_dict(orient="records")

    model_card = {
        "model_name": "Day-0 Activation Propensity Model V3",
        "created_at": datetime.utcnow().isoformat() + "Z",
        "target": TARGET,
        "target_definition": "1 if user funded within 72 hours of registration, else 0",
        "timestamp_metadata_column": TS_COL,
        "input_files": {
            "main": main_path,
            "oot2": oot2_path,
        },
        "row_counts": {
            "main": int(len(main_df)),
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "unused_main_post_val": int(len(unused_main_test_df)),
            "oot2": int(len(oot2_df)),
        },
        "date_ranges": {
            "train_min": train_df[TS_COL].min(),
            "train_max": train_df[TS_COL].max(),
            "validation_min": val_df[TS_COL].min(),
            "validation_max": val_df[TS_COL].max(),
            "oot2_min": oot2_df[TS_COL].min(),
            "oot2_max": oot2_df[TS_COL].max(),
        },
        "features": {
            "original_ground_truth_features": FEATURE_COLS,
            "final_features": final_features,
            "numeric_features": final_numeric,
            "categorical_features": final_categorical,
            "dropped_for_multicollinearity": sorted(features_to_drop),
        },
        "class_balance": {
            "train_positive_rate": float(y_train.mean()),
            "validation_positive_rate": float(y_val.mean()),
            "oot2_positive_rate": float(y_test.mean()),
            "scale_pos_weight": float(scale_pos_weight),
        },
        "hyperparameters": {
            "lr_best_params": lr_search.best_params_,
            "lr_best_cv_pr_auc": float(lr_search.best_score_),
            "xgb_best_params": xgb_search.best_params_,
            "xgb_best_cv_pr_auc": float(xgb_search.best_score_),
            "calibration_method": "isotonic",
        },
        "oot2_evaluation": {
            "model_comparison": model_comparison_records,
            "threshold_metrics": threshold_metrics.to_dict(orient="records"),
            "top_decile_threshold": top_decile_threshold,
            "calibrated_xgb_ks": ks_xgb_cal,
            "brier_uncalibrated_xgb": float(brier_score_loss(y_test, xgb_uncalibrated_proba)),
            "brier_calibrated_xgb": float(brier_score_loss(y_test, xgb_calibrated_proba)),
        },
        "business_thresholds": {
            "revenue_per_funder": REVENUE_PER_FUNDER,
            "cost_per_intervention": COST_PER_INTERVENTION,
            "threshold_menu": threshold_menu_records,
            "max_net_gain_threshold": max_net_gain_row,
            "max_precision_recall_ge_50_threshold": precision_recall_row,
            "selected_sms_threshold": optimal_threshold,
        },
        "psi_summary": psi_records,
        "walk_forward_cv": {
            "fold_metrics": fold_metrics.to_dict(orient="records"),
            "mean_auc": float(fold_metrics["auc"].mean()),
            "std_auc": float(fold_metrics["auc"].std()),
            "mean_pr_auc": float(fold_metrics["pr_auc"].mean()),
            "std_pr_auc": float(fold_metrics["pr_auc"].std()),
        },
        "explainability": {
            "lr_odds_ratio_report": os.path.join(REPORT_DIR, "logistic_regression_odds_ratios.csv"),
            "xgb_shap_importance_report": os.path.join(REPORT_DIR, "xgb_shap_feature_importance.csv"),
            "shap_plot_paths": shap_summary["plot_paths"],
        },
        "artifacts": {
            "calibrated_xgb_model": calibrated_model_path,
            "uncalibrated_xgb_model": xgb_model_path,
            "lr_pipeline": lr_pipeline_path,
            "lr_preprocessor": lr_preprocessor_path,
            "scored_output": scored_output_path,
        },
    }

    model_card_path = "model_card.json"
    with open(model_card_path, "w", encoding="utf-8") as f:
        json.dump(model_card, f, indent=2, default=json_default)

    print(f"Saved calibrated model: {calibrated_model_path}")
    print(f"Saved uncalibrated XGB model: {xgb_model_path}")
    print(f"Saved LR pipeline: {lr_pipeline_path}")
    print(f"Saved LR preprocessor: {lr_preprocessor_path}")
    print(f"Saved model card: {model_card_path}")

    section("PIPELINE COMPLETE")
    print("Key outputs:")
    for path in [
        scored_output_path,
        model_card_path,
        calibrated_model_path,
        lr_pipeline_path,
        calibration_plot_path,
        pr_curve_path,
        roc_lift_path,
        psi_plot_path,
    ]:
        print(f"  {path}")


if __name__ == "__main__":
    main()
