# ============================================================
# V2 Reusable Modeling Utilities
# Day-0 Activation Propensity Model
#
# Scope:
# - OOT split
# - Chi-square screening
# - ANOVA screening
# - Multicollinearity checks
# - Walk-forward CV
# - PSI
# - Decile lift and KS
#
# No data loading.
# No target creation.
# No feature engineering.
# No old feature names.
# ============================================================

from __future__ import annotations

from typing import Callable, Optional, Sequence, Union, Dict, Any, Tuple

import numpy as np
import pandas as pd

from scipy.stats import chi2_contingency, f_oneway
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


# ============================================================
# Shared helper
# ============================================================

def _validate_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    df_name: str = "df"
) -> None:
    """
    Raise a clear error if required columns are missing.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate.
    columns : sequence of str
        Required column names.
    df_name : str, default='df'
        Friendly name used in the error message.

    Returns
    -------
    None
    """
    missing = [col for col in columns if col not in df.columns]

    if missing:
        raise ValueError(f"{df_name} is missing required columns: {missing}")


# Usage example:
# _validate_columns(ml_df, ["target_funded_72h", "ts_acct_created"])


# ============================================================
# A. Out-of-Time Time-Based Split
# ============================================================

def oot_time_split(
    df: pd.DataFrame,
    timestamp_col: str,
    cutoff_dates: Sequence[Union[str, pd.Timestamp]],
    *,
    sort: bool = True,
    reset_index: bool = False
) -> Dict[str, pd.DataFrame]:
    """
    Create an out-of-time train/validation/test split using a timestamp column.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset containing the timestamp column.
        This function does not assume any feature or target column names.

    timestamp_col : str
        Name of the timestamp column used only for chronological splitting.
        Example: 'ts_acct_created'.

    cutoff_dates : sequence of str or pd.Timestamp
        Supported formats:

        1. Two cutoffs: [train_end, val_end]

           train: timestamp <= train_end
           val  : train_end < timestamp <= val_end
           test : timestamp > val_end

        2. Four cutoffs: [train_end, val_start, val_end, test_start]

           train: timestamp <= train_end
           val  : val_start <= timestamp <= val_end
           test : timestamp >= test_start

        The four-cutoff format is useful when business validation windows are
        already fixed.

    sort : bool, default=True
        If True, sort the DataFrame by timestamp before splitting.

    reset_index : bool, default=False
        If True, reset the index for each returned split.

    Returns
    -------
    dict
        Dictionary with keys:
        - 'train'
        - 'val'
        - 'test'

        Each value is a copy of the corresponding subset.

    Assumptions
    -----------
    - The timestamp is available at Day 0 and is metadata only.
    - The timestamp is not used as a model feature unless explicitly engineered
      outside this function.
    - Rows with missing timestamps are excluded because they cannot be safely
      assigned to a chronological split.
    - No random shuffling is performed.
    """
    _validate_columns(df, [timestamp_col])

    if len(cutoff_dates) not in (2, 4):
        raise ValueError("cutoff_dates must have length 2 or 4.")

    out = df.copy()
    out[timestamp_col] = pd.to_datetime(out[timestamp_col], errors="coerce")
    out = out.dropna(subset=[timestamp_col])

    if sort:
        out = out.sort_values(timestamp_col)

    cutoffs = [pd.Timestamp(cutoff) for cutoff in cutoff_dates]

    if len(cutoffs) == 2:
        train_end, val_end = cutoffs

        train = out[out[timestamp_col] <= train_end].copy()
        val = out[
            (out[timestamp_col] > train_end)
            & (out[timestamp_col] <= val_end)
        ].copy()
        test = out[out[timestamp_col] > val_end].copy()

    else:
        train_end, val_start, val_end, test_start = cutoffs

        train = out[out[timestamp_col] <= train_end].copy()
        val = out[
            (out[timestamp_col] >= val_start)
            & (out[timestamp_col] <= val_end)
        ].copy()
        test = out[out[timestamp_col] >= test_start].copy()

    if reset_index:
        train = train.reset_index(drop=True)
        val = val.reset_index(drop=True)
        test = test.reset_index(drop=True)

    return {
        "train": train,
        "val": val,
        "test": test
    }


# Usage example:
# splits = oot_time_split(
#     df=ml_df,
#     timestamp_col="ts_acct_created",
#     cutoff_dates=["2025-12-31", "2026-02-28"],
#     reset_index=True
# )
#
# train_df = splits["train"]
# val_df = splits["val"]
# test_df = splits["test"]


# ============================================================
# B. Chi-square Feature Screening
# ============================================================

def cramers_v_from_crosstab(
    table: pd.DataFrame,
    *,
    bias_correction: bool = True
) -> float:
    """
    Compute Cramér's V effect size from a contingency table.

    Parameters
    ----------
    table : pd.DataFrame
        Contingency table, usually created with pd.crosstab(x, y).

    bias_correction : bool, default=True
        If True, use the bias-corrected Cramér's V formula.
        This is preferred for finite samples and non-square tables.

    Returns
    -------
    float
        Cramér's V in the range [0, 1].
        Returns np.nan if the statistic is undefined.

    Assumptions
    -----------
    - Input is a valid non-negative contingency table.
    - Cramér's V measures association strength, not direction.
    """
    if table.empty:
        return np.nan

    observed = table.to_numpy()
    n = observed.sum()

    if n == 0:
        return np.nan

    chi2 = chi2_contingency(observed, correction=False)[0]
    phi2 = chi2 / n

    r, k = observed.shape

    if min(r, k) <= 1:
        return np.nan

    if not bias_correction:
        return float(np.sqrt(phi2 / min(k - 1, r - 1)))

    if n <= 1:
        return np.nan

    phi2_corr = max(
        0,
        phi2 - ((k - 1) * (r - 1)) / (n - 1)
    )

    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)

    denominator = min(k_corr - 1, r_corr - 1)

    if denominator <= 0:
        return np.nan

    return float(np.sqrt(phi2_corr / denominator))


# Usage example:
# table = pd.crosstab(
#     train_df["intent_is_salary"],
#     train_df["target_funded_72h"]
# )
# v = cramers_v_from_crosstab(table)


def chi_square_feature_screening(
    train_df: pd.DataFrame,
    target_col: str,
    categorical_features: Sequence[str],
    *,
    min_expected_count_warning: float = 5.0,
    include_missing_as_level: bool = True
) -> pd.DataFrame:
    """
    Run chi-square tests for categorical or binary features against a target.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training data only. Must include the target and categorical/binary
        features. Do not pass validation or test rows into this function.

    target_col : str
        Name of the target column.
        Example: 'target_funded_72h'.

    categorical_features : sequence of str
        Feature names to test. These may be binary flags or categorical columns.

    min_expected_count_warning : float, default=5.0
        Adds a warning flag if the minimum expected cell count is below this
        value. Low expected counts can make chi-square p-values unreliable.

    include_missing_as_level : bool, default=True
        If True, missing values are treated as a '__MISSING__' category.

    Returns
    -------
    pd.DataFrame
        One row per feature with:
        - feature
        - chi2_stat
        - p_value
        - dof
        - cramers_v
        - n_levels
        - n_rows_used
        - min_expected_count
        - low_expected_count_flag
        - note

    Assumptions
    -----------
    - Use training data only to avoid validation/test leakage.
    - Cramér's V is included because p-values can become tiny in large datasets.
    - This function reports statistical association; it does not automatically
      select or drop features.
    """
    _validate_columns(
        train_df,
        [target_col] + list(categorical_features),
        "train_df"
    )

    results = []

    for feature in categorical_features:
        data = train_df[[feature, target_col]].copy()

        if include_missing_as_level:
            data[feature] = (
                data[feature]
                .astype("object")
                .where(data[feature].notna(), "__MISSING__")
            )
            data[target_col] = (
                data[target_col]
                .astype("object")
                .where(data[target_col].notna(), "__MISSING__")
            )
        else:
            data = data.dropna(subset=[feature, target_col])

        table = pd.crosstab(data[feature], data[target_col], dropna=False)

        if table.shape[0] < 2 or table.shape[1] < 2:
            results.append({
                "feature": feature,
                "chi2_stat": np.nan,
                "p_value": np.nan,
                "dof": np.nan,
                "cramers_v": np.nan,
                "n_levels": table.shape[0],
                "n_rows_used": int(table.to_numpy().sum()),
                "min_expected_count": np.nan,
                "low_expected_count_flag": True,
                "note": "Insufficient variation for chi-square test."
            })
            continue

        chi2_stat, p_value, dof, expected = chi2_contingency(
            table,
            correction=False
        )

        cramers_v = cramers_v_from_crosstab(table)
        min_expected = float(np.min(expected))

        results.append({
            "feature": feature,
            "chi2_stat": float(chi2_stat),
            "p_value": float(p_value),
            "dof": int(dof),
            "cramers_v": cramers_v,
            "n_levels": int(table.shape[0]),
            "n_rows_used": int(table.to_numpy().sum()),
            "min_expected_count": min_expected,
            "low_expected_count_flag": bool(
                min_expected < min_expected_count_warning
            ),
            "note": "OK"
        })

    return (
        pd.DataFrame(results)
        .sort_values(
            ["cramers_v", "chi2_stat"],
            ascending=[False, False]
        )
        .reset_index(drop=True)
    )


# Usage example:
# categorical_report = chi_square_feature_screening(
#     train_df=train_df,
#     target_col="target_funded_72h",
#     categorical_features=[
#         "Married_OFW_Flag",
#         "Senior_Saver_Flag",
#         "DOA_Extreme_Flag",
#         "intent_is_salary",
#         "is_ofw"
#     ]
# )


# ============================================================
# C. ANOVA F-test
# ============================================================

def anova_feature_screening(
    train_df: pd.DataFrame,
    target_col: str,
    numeric_features: Sequence[str]
) -> pd.DataFrame:
    """
    Run one-way ANOVA F-tests for numeric features across target classes.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training data only. Must include the target and numeric features.

    target_col : str
        Target column.
        Example: 'target_funded_72h'.

    numeric_features : sequence of str
        Numeric feature names to test.

    Returns
    -------
    pd.DataFrame
        One row per feature with:
        - feature
        - f_stat
        - p_value
        - n_rows_used
        - n_classes_used
        - class_means
        - note

    Assumptions
    -----------
    - Use training data only to avoid leakage.
    - ANOVA tests whether feature means differ across target classes.
    - For heavily skewed features, consider supplementing this with a
      non-parametric test later.
    - This function reports association; it does not automatically select
      features.
    """
    _validate_columns(
        train_df,
        [target_col] + list(numeric_features),
        "train_df"
    )

    results = []

    for feature in numeric_features:
        data = train_df[[feature, target_col]].dropna()

        classes = sorted(data[target_col].unique())

        groups = [
            data.loc[data[target_col] == class_value, feature]
            .astype(float)
            .values
            for class_value in classes
        ]

        groups = [group for group in groups if len(group) > 1]

        if len(groups) < 2 or data[feature].nunique() < 2:
            results.append({
                "feature": feature,
                "f_stat": np.nan,
                "p_value": np.nan,
                "n_rows_used": len(data),
                "n_classes_used": len(groups),
                "class_means": {},
                "note": "Insufficient variation for ANOVA."
            })
            continue

        f_stat, p_value = f_oneway(*groups)

        class_means = (
            data
            .groupby(target_col)[feature]
            .mean()
            .to_dict()
        )

        results.append({
            "feature": feature,
            "f_stat": float(f_stat),
            "p_value": float(p_value),
            "n_rows_used": int(len(data)),
            "n_classes_used": int(len(groups)),
            "class_means": class_means,
            "note": "OK"
        })

    return (
        pd.DataFrame(results)
        .sort_values(
            "f_stat",
            ascending=False,
            na_position="last"
        )
        .reset_index(drop=True)
    )


# Usage example:
# numeric_report = anova_feature_screening(
#     train_df=train_df,
#     target_col="target_funded_72h",
#     numeric_features=[
#         "profile_age",
#         "acct_created_hour",
#         "profile_monthly_txn_score"
#     ]
# )


# ============================================================
# D. Multicollinearity Detection
# ============================================================

def pearson_high_corr_pairs(
    df: pd.DataFrame,
    numeric_features: Sequence[str],
    *,
    threshold: float = 0.85,
    method: str = "pearson"
) -> pd.DataFrame:
    """
    Identify highly correlated numeric feature pairs.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to inspect, usually the training set only.

    numeric_features : sequence of str
        Numeric feature names to include in the correlation matrix.

    threshold : float, default=0.85
        Absolute correlation threshold used to flag feature pairs.

    method : str, default='pearson'
        Correlation method passed to pandas.DataFrame.corr.

    Returns
    -------
    pd.DataFrame
        Columns:
        - feature_1
        - feature_2
        - correlation
        - abs_correlation

        Only pairs with abs(correlation) >= threshold are returned.

    Assumptions
    -----------
    - This is a multicollinearity screening tool, not an automatic drop rule.
    - For Logistic Regression, flagged pairs should be reviewed with VIF,
      coefficient stability, or regularization.
    """
    _validate_columns(df, list(numeric_features), "df")

    corr = df[list(numeric_features)].corr(method=method)
    pairs = []

    for i, feature_1 in enumerate(corr.columns):
        for j, feature_2 in enumerate(corr.columns):
            if j <= i:
                continue

            value = corr.loc[feature_1, feature_2]

            if pd.notna(value) and abs(value) >= threshold:
                pairs.append({
                    "feature_1": feature_1,
                    "feature_2": feature_2,
                    "correlation": float(value),
                    "abs_correlation": float(abs(value))
                })

    if not pairs:
        return pd.DataFrame(
            columns=[
                "feature_1",
                "feature_2",
                "correlation",
                "abs_correlation"
            ]
        )

    return (
        pd.DataFrame(pairs)
        .sort_values("abs_correlation", ascending=False)
        .reset_index(drop=True)
    )


# Usage example:
# high_numeric_corr = pearson_high_corr_pairs(
#     df=train_df,
#     numeric_features=[
#         "profile_age",
#         "acct_created_hour",
#         "profile_monthly_txn_score"
#     ],
#     threshold=0.85
# )


def categorical_cramers_v_pairs(
    df: pd.DataFrame,
    categorical_features: Sequence[str],
    *,
    threshold: float = 0.80,
    include_missing_as_level: bool = True
) -> pd.DataFrame:
    """
    Identify strongly associated categorical or binary feature pairs using
    Cramér's V.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to inspect, usually the training set only.

    categorical_features : sequence of str
        Categorical or binary feature names.

    threshold : float, default=0.80
        Cramér's V threshold used to flag high association.

    include_missing_as_level : bool, default=True
        If True, missing values are treated as '__MISSING__'.

    Returns
    -------
    pd.DataFrame
        Columns:
        - feature_1
        - feature_2
        - cramers_v

        Only pairs with Cramér's V >= threshold are returned.

    Assumptions
    -----------
    - Cramér's V has no direction; it measures association strength only.
    - High association does not always require dropping a feature, especially
      for tree models.
    - High association matters most for Logistic Regression interpretability.
    """
    _validate_columns(df, list(categorical_features), "df")

    pairs = []

    for i, feature_1 in enumerate(categorical_features):
        for j, feature_2 in enumerate(categorical_features):
            if j <= i:
                continue

            data = df[[feature_1, feature_2]].copy()

            if include_missing_as_level:
                data[feature_1] = (
                    data[feature_1]
                    .astype("object")
                    .where(data[feature_1].notna(), "__MISSING__")
                )
                data[feature_2] = (
                    data[feature_2]
                    .astype("object")
                    .where(data[feature_2].notna(), "__MISSING__")
                )
            else:
                data = data.dropna(subset=[feature_1, feature_2])

            table = pd.crosstab(
                data[feature_1],
                data[feature_2],
                dropna=False
            )

            cramers_v = cramers_v_from_crosstab(table)

            if pd.notna(cramers_v) and cramers_v >= threshold:
                pairs.append({
                    "feature_1": feature_1,
                    "feature_2": feature_2,
                    "cramers_v": float(cramers_v)
                })

    if not pairs:
        return pd.DataFrame(
            columns=[
                "feature_1",
                "feature_2",
                "cramers_v"
            ]
        )

    return (
        pd.DataFrame(pairs)
        .sort_values("cramers_v", ascending=False)
        .reset_index(drop=True)
    )


# Usage example:
# high_categorical_assoc = categorical_cramers_v_pairs(
#     df=train_df,
#     categorical_features=[
#         "DOA_Extreme_Flag",
#         "intent_is_salary",
#         "is_missing_occupation",
#         "Married_OFW_Flag",
#         "is_ofw",
#         "is_married"
#     ],
#     threshold=0.80
# )


# ============================================================
# E. Walk-forward Cross-validation
# ============================================================

def walk_forward_cv(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Sequence[str],
    model_factory: Callable[[], Any],
    *,
    timestamp_col: Optional[str] = None,
    n_splits: int = 5,
    feature_selection_func: Optional[
        Callable[[pd.DataFrame, pd.Series, Sequence[str]], Sequence[str]]
    ] = None,
    importance_getter: Optional[
        Callable[[Any, Sequence[str]], Union[pd.Series, Dict[str, float]]]
    ] = None,
    fit_params: Optional[Dict[str, Any]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run leakage-safe walk-forward cross-validation using TimeSeriesSplit.

    Parameters
    ----------
    df : pd.DataFrame
        Full modeling dataset containing target, features, and optionally a
        timestamp column.

    target_col : str
        Target column name.
        Example: 'target_funded_72h'.

    feature_cols : sequence of str
        Candidate feature columns.
        The timestamp column should not be included here.

    model_factory : callable
        Zero-argument function that returns a fresh, unfitted model each fold.

        Example:
            lambda: LogisticRegression(max_iter=1000)

        This prevents model state leakage across folds.

    timestamp_col : str, optional
        If provided, df is sorted by this timestamp before TimeSeriesSplit.
        If None, existing row order is used and assumed chronological.

    n_splits : int, default=5
        Number of TimeSeriesSplit folds.

    feature_selection_func : callable, optional
        Function run inside each fold using training data only:

            selected_features = feature_selection_func(
                X_train,
                y_train,
                candidate_features
            )

        This avoids feature-selection leakage. If None, all feature_cols are used.

    importance_getter : callable, optional
        Function to extract feature importance from a fitted model:

            importance_getter(model, selected_features) -> Series or dict

        If None, this function tries:
        - model.feature_importances_
        - abs(model.coef_)

    fit_params : dict, optional
        Extra keyword arguments passed to model.fit.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]

    fold_metrics_df :
        Per-fold rows with:
        - fold
        - train_rows
        - val_rows
        - n_features
        - auc
        - pr_auc
        - selected_features

    fold_importance_df :
        Long-format table with:
        - fold
        - feature
        - importance

    stability_df :
        Feature importance stability summary with:
        - feature
        - mean_importance
        - std_importance
        - folds_present

    Assumptions
    -----------
    - Rows are sorted chronologically by timestamp_col, or already chronological
      if timestamp_col is None.
    - The model exposes predict_proba.
    - Any feature selection must be fitted only inside each fold using the fold's
      training data.
    - This function does not tune hyperparameters; it evaluates time stability.
    """
    required_cols = [target_col] + list(feature_cols)

    if timestamp_col is not None:
        required_cols.append(timestamp_col)

    _validate_columns(df, required_cols, "df")

    data = df.copy()

    if timestamp_col is not None:
        data[timestamp_col] = pd.to_datetime(
            data[timestamp_col],
            errors="coerce"
        )
        data = (
            data
            .dropna(subset=[timestamp_col])
            .sort_values(timestamp_col)
        )

    X = data[list(feature_cols)].copy()
    y = data[target_col].copy()

    tscv = TimeSeriesSplit(n_splits=n_splits)

    fit_params = fit_params or {}

    fold_metrics = []
    fold_importances = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()
        y_train = y.iloc[train_idx].copy()
        y_val = y.iloc[val_idx].copy()

        if feature_selection_func is not None:
            selected_features = list(
                feature_selection_func(
                    X_train,
                    y_train,
                    list(feature_cols)
                )
            )

            if not selected_features:
                raise ValueError(
                    f"feature_selection_func returned no features in fold {fold}."
                )
        else:
            selected_features = list(feature_cols)

        model = model_factory()

        model.fit(
            X_train[selected_features],
            y_train,
            **fit_params
        )

        if not hasattr(model, "predict_proba"):
            raise AttributeError(
                "Model must expose predict_proba for AUC and PR-AUC scoring."
            )

        proba = model.predict_proba(X_val[selected_features])[:, 1]

        fold_auc = roc_auc_score(y_val, proba)
        fold_pr_auc = average_precision_score(y_val, proba)

        fold_metrics.append({
            "fold": fold,
            "train_rows": int(len(train_idx)),
            "val_rows": int(len(val_idx)),
            "n_features": int(len(selected_features)),
            "auc": float(fold_auc),
            "pr_auc": float(fold_pr_auc),
            "selected_features": selected_features
        })

        if importance_getter is not None:
            importance = importance_getter(model, selected_features)

        elif hasattr(model, "feature_importances_"):
            importance = pd.Series(
                model.feature_importances_,
                index=selected_features
            )

        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_)

            if coef.ndim == 2:
                coef = coef[0]

            importance = pd.Series(
                np.abs(coef),
                index=selected_features
            )

        else:
            importance = None

        if importance is not None:
            if isinstance(importance, dict):
                importance = pd.Series(importance)

            importance = (
                pd.Series(importance)
                .reindex(selected_features)
                .fillna(0.0)
            )

            for feature, value in importance.items():
                fold_importances.append({
                    "fold": fold,
                    "feature": feature,
                    "importance": float(value)
                })

    fold_metrics_df = pd.DataFrame(fold_metrics)
    fold_importance_df = pd.DataFrame(fold_importances)

    if not fold_importance_df.empty:
        stability_df = (
            fold_importance_df
            .groupby("feature")
            .agg(
                mean_importance=("importance", "mean"),
                std_importance=("importance", "std"),
                folds_present=("fold", "nunique")
            )
            .reset_index()
            .sort_values("mean_importance", ascending=False)
        )
    else:
        stability_df = pd.DataFrame(
            columns=[
                "feature",
                "mean_importance",
                "std_importance",
                "folds_present"
            ]
        )

    return fold_metrics_df, fold_importance_df, stability_df


# Usage example:
# from sklearn.linear_model import LogisticRegression
#
# FEATURE_COLS = [
#     "Married_OFW_Flag",
#     "Senior_Saver_Flag",
#     "DOA_Extreme_Flag",
#     "High_Risk_Credit_Seeker",
#     "Young_Hustler",
#     "Employed_With_Purpose_Flag",
#     "Young_Savings_Illusion",
#     "Prime_Transactor",
#     "profile_age",
#     "acct_created_hour",
#     "is_reg_weekend",
#     "profile_monthly_txn_score",
#     "is_female",
#     "is_married",
#     "is_ofw",
#     "is_retired",
#     "is_regular_employed",
#     "is_gig_parttime",
#     "is_missing_occupation",
#     "is_missing_source_of_funds",
#     "intent_is_savings",
#     "intent_is_transactional",
#     "intent_is_business",
#     "intent_is_credit",
#     "intent_is_salary",
#     "intent_is_others",
#     "geo_tier_Peri-Urban",
#     "geo_tier_Provincial"
# ]
#
# fold_metrics, fold_importances, stability = walk_forward_cv(
#     df=ml_df,
#     target_col="target_funded_72h",
#     feature_cols=FEATURE_COLS,
#     timestamp_col="ts_acct_created",
#     model_factory=lambda: LogisticRegression(
#         max_iter=1000,
#         class_weight="balanced"
#     ),
#     n_splits=5
# )


# ============================================================
# F. PSI — Population Stability Index
# ============================================================

def _psi_categorical(
    expected: pd.Series,
    actual: pd.Series,
    *,
    epsilon: float
) -> float:
    """
    Compute PSI for categorical or low-cardinality discrete features.

    Parameters
    ----------
    expected : pd.Series
        Reference distribution.

    actual : pd.Series
        Comparison distribution.

    epsilon : float
        Small floor to avoid division by zero and log(0).

    Returns
    -------
    float
        PSI value.
    """
    expected = (
        expected
        .astype("object")
        .where(expected.notna(), "__MISSING__")
    )

    actual = (
        actual
        .astype("object")
        .where(actual.notna(), "__MISSING__")
    )

    levels = sorted(
        set(expected.unique()).union(set(actual.unique())),
        key=lambda x: str(x)
    )

    expected_pct = (
        expected
        .value_counts(normalize=True)
        .reindex(levels, fill_value=0)
        .clip(lower=epsilon)
    )

    actual_pct = (
        actual
        .value_counts(normalize=True)
        .reindex(levels, fill_value=0)
        .clip(lower=epsilon)
    )

    psi = (
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    ).sum()

    return float(psi)


def _psi_numeric(
    expected: pd.Series,
    actual: pd.Series,
    *,
    bins: int,
    epsilon: float
) -> float:
    """
    Compute PSI for continuous numeric features using expected quantile bins.

    Parameters
    ----------
    expected : pd.Series
        Reference distribution.

    actual : pd.Series
        Comparison distribution.

    bins : int
        Number of quantile bins.

    epsilon : float
        Small floor to avoid division by zero and log(0).

    Returns
    -------
    float
        PSI value.
    """
    expected_clean = pd.to_numeric(
        expected,
        errors="coerce"
    ).dropna()

    actual_clean = pd.to_numeric(
        actual,
        errors="coerce"
    ).dropna()

    if len(expected_clean) == 0 or len(actual_clean) == 0:
        return np.nan

    breakpoints = np.nanpercentile(
        expected_clean,
        np.linspace(0, 100, bins + 1)
    )

    breakpoints = np.unique(breakpoints)

    if len(breakpoints) < 2:
        return np.nan

    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    expected_bins = pd.cut(
        expected_clean,
        bins=breakpoints,
        include_lowest=True
    )

    actual_bins = pd.cut(
        actual_clean,
        bins=breakpoints,
        include_lowest=True
    )

    expected_pct = (
        expected_bins
        .value_counts(sort=False, normalize=True)
        .clip(lower=epsilon)
    )

    actual_pct = (
        actual_bins
        .value_counts(sort=False, normalize=True)
        .clip(lower=epsilon)
    )

    psi = (
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    ).sum()

    return float(psi)


def compute_psi_table(
    expected_df: pd.DataFrame,
    actual_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    bins: int = 10,
    low_cardinality_threshold: int = 10,
    epsilon: float = 1e-4,
    monitor_threshold: float = 0.10,
    unstable_threshold: float = 0.20
) -> pd.DataFrame:
    """
    Compute Population Stability Index for multiple features.

    Parameters
    ----------
    expected_df : pd.DataFrame
        Reference population, usually training data.

    actual_df : pd.DataFrame
        Comparison population, e.g. validation, OOT test, or production month.

    feature_cols : sequence of str
        Features to monitor.

    bins : int, default=10
        Number of quantile bins for continuous numeric features.

    low_cardinality_threshold : int, default=10
        Numeric features with <= this many unique values are treated as
        categorical. This is useful for binary flags and one-hot encoded columns.

    epsilon : float, default=1e-4
        Small floor to avoid division by zero and log(0).

    monitor_threshold : float, default=0.10
        PSI >= this value is flagged as 'Monitor'.

    unstable_threshold : float, default=0.20
        PSI >= this value is flagged as 'Unstable'.

    Returns
    -------
    pd.DataFrame
        Columns:
        - feature
        - psi
        - status
        - method

    Assumptions
    -----------
    - Training distribution is the expected/reference distribution.
    - Common PSI rule of thumb:
        PSI < 0.10       -> Stable
        0.10 <= PSI < .20 -> Monitor
        PSI >= 0.20      -> Unstable
    """
    _validate_columns(expected_df, list(feature_cols), "expected_df")
    _validate_columns(actual_df, list(feature_cols), "actual_df")

    rows = []

    for feature in feature_cols:
        expected = expected_df[feature]
        actual = actual_df[feature]

        expected_is_numeric = pd.api.types.is_numeric_dtype(expected)
        actual_is_numeric = pd.api.types.is_numeric_dtype(actual)

        combined_nunique = pd.concat(
            [expected, actual],
            axis=0
        ).nunique(dropna=True)

        if (
            expected_is_numeric
            and actual_is_numeric
            and combined_nunique > low_cardinality_threshold
        ):
            psi = _psi_numeric(
                expected,
                actual,
                bins=bins,
                epsilon=epsilon
            )
            method = "numeric_quantile_bins"

        else:
            psi = _psi_categorical(
                expected,
                actual,
                epsilon=epsilon
            )
            method = "categorical_levels"

        if pd.isna(psi):
            status = "Undefined"
        elif psi >= unstable_threshold:
            status = "Unstable"
        elif psi >= monitor_threshold:
            status = "Monitor"
        else:
            status = "Stable"

        rows.append({
            "feature": feature,
            "psi": psi,
            "status": status,
            "method": method
        })

    return (
        pd.DataFrame(rows)
        .sort_values("psi", ascending=False, na_position="last")
        .reset_index(drop=True)
    )


# Usage example:
# psi_report = compute_psi_table(
#     expected_df=train_df,
#     actual_df=test_df,
#     feature_cols=FEATURE_COLS,
#     bins=10
# )


# ============================================================
# G. Decile Lift Table and KS Statistic
# ============================================================

def decile_lift_table(
    y_true: Union[pd.Series, np.ndarray, Sequence[int]],
    y_score: Union[pd.Series, np.ndarray, Sequence[float]],
    *,
    n_bins: int = 10,
    positive_label: int = 1
) -> pd.DataFrame:
    """
    Compute a decile lift table from true labels and predicted probabilities.

    Parameters
    ----------
    y_true : array-like
        True binary target labels.

    y_score : array-like
        Predicted probabilities or scores.
        Higher score should mean higher probability of the positive class.

    n_bins : int, default=10
        Number of rank buckets. Use 10 for deciles.

    positive_label : int, default=1
        Label treated as the positive class.

    Returns
    -------
    pd.DataFrame
        Columns:
        - decile
        - count
        - positives
        - funding_rate
        - avg_score
        - baseline_rate
        - lift
        - cumulative_positives
        - cumulative_count
        - cumulative_funding_rate
        - cumulative_capture_rate

        Decile 1 is the highest-score group.

    Assumptions
    -----------
    - This is a ranking evaluation table, not a calibration table.
    - Ties are handled using rank order to avoid duplicate-bin failures.
    - Higher predicted score means higher expected conversion probability.
    """
    scored = pd.DataFrame({
        "y_true": pd.Series(y_true).reset_index(drop=True),
        "score": pd.Series(y_score).reset_index(drop=True)
    }).dropna(subset=["y_true", "score"])

    scored["is_positive"] = (
        scored["y_true"] == positive_label
    ).astype(int)

    baseline_rate = scored["is_positive"].mean()
    total_positives = scored["is_positive"].sum()

    scored = (
        scored
        .sort_values("score", ascending=False)
        .reset_index(drop=True)
    )

    scored["rank"] = np.arange(1, len(scored) + 1)

    scored["decile"] = pd.qcut(
        scored["rank"],
        q=n_bins,
        labels=list(range(1, n_bins + 1))
    ).astype(int)

    table = (
        scored
        .groupby("decile", observed=True)
        .agg(
            count=("is_positive", "size"),
            positives=("is_positive", "sum"),
            funding_rate=("is_positive", "mean"),
            avg_score=("score", "mean")
        )
        .reset_index()
        .sort_values("decile")
    )

    table["baseline_rate"] = baseline_rate

    if baseline_rate > 0:
        table["lift"] = table["funding_rate"] / baseline_rate
    else:
        table["lift"] = np.nan

    table["cumulative_positives"] = table["positives"].cumsum()
    table["cumulative_count"] = table["count"].cumsum()

    table["cumulative_funding_rate"] = (
        table["cumulative_positives"]
        / table["cumulative_count"]
    )

    if total_positives > 0:
        table["cumulative_capture_rate"] = (
            table["cumulative_positives"]
            / total_positives
        )
    else:
        table["cumulative_capture_rate"] = np.nan

    return table


# Usage example:
# lift_table = decile_lift_table(
#     y_true=test_df["target_funded_72h"],
#     y_score=test_pred_proba,
#     n_bins=10
# )


def ks_statistic(
    y_true: Union[pd.Series, np.ndarray, Sequence[int]],
    y_score: Union[pd.Series, np.ndarray, Sequence[float]],
    *,
    positive_label: int = 1
) -> Dict[str, float]:
    """
    Compute the Kolmogorov-Smirnov statistic for binary classification scores.

    Parameters
    ----------
    y_true : array-like
        True binary target labels.

    y_score : array-like
        Predicted probabilities or scores.
        Higher score should mean higher probability of the positive class.

    positive_label : int, default=1
        Label treated as the positive class.

    Returns
    -------
    dict
        Dictionary with:
        - ks_statistic
        - threshold_at_ks
        - tpr_at_ks
        - fpr_at_ks

    Assumptions
    -----------
    - y_score is directionally correct.
    - KS is useful for separation diagnostics in scorecard-style models.
    - Higher KS means stronger separation between positives and negatives.
    """
    y = pd.Series(y_true).reset_index(drop=True)
    s = pd.Series(y_score).reset_index(drop=True)

    valid = y.notna() & s.notna()

    y = (y[valid] == positive_label).astype(int)
    s = s[valid].astype(float)

    fpr, tpr, thresholds = roc_curve(y, s)

    ks_values = tpr - fpr
    best_idx = int(np.argmax(ks_values))

    return {
        "ks_statistic": float(ks_values[best_idx]),
        "threshold_at_ks": float(thresholds[best_idx]),
        "tpr_at_ks": float(tpr[best_idx]),
        "fpr_at_ks": float(fpr[best_idx])
    }


# Usage example:
# ks = ks_statistic(
#     y_true=test_df["target_funded_72h"],
#     y_score=test_pred_proba
# )