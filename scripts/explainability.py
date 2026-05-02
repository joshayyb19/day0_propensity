"""
============================================================
explainability.py
Day-0 Activation Propensity Model — Model Interpretation Tools
============================================================

Standalone explainability utilities for:
- Logistic Regression coefficient / odds-ratio interpretation
- XGBoost SHAP analysis
- Per-user top SHAP drivers for CRM justification

This module is intentionally generic. It does not assume any specific target,
feature engineering logic, or dataset path.
============================================================
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# ============================================================
# Shared helpers
# ============================================================

def _ensure_output_dir(output_dir: str) -> None:
    """Create output directory if it does not already exist."""
    os.makedirs(output_dir, exist_ok=True)


def _simplify_sklearn_feature_name(name: str) -> str:
    """
    Simplify sklearn ColumnTransformer feature names for readability.

    Examples
    --------
    'num__profile_age' -> 'profile_age'
    'cat__intent_is_salary_1' -> 'intent_is_salary_1'
    """
    if "__" in name:
        name = name.split("__", 1)[1]
    return name


def _to_numeric_for_plots(X: pd.DataFrame) -> pd.DataFrame:
    """
    Convert category/object columns into numeric codes for plotting only.

    SHAP contributions are still computed from the model input. This helper is
    used only to make beeswarm/dependence plots robust when X contains pandas
    category dtypes.
    """
    X_plot = X.copy()

    for col in X_plot.columns:
        if str(X_plot[col].dtype) == "category":
            X_plot[col] = X_plot[col].cat.codes.replace(-1, np.nan)
        elif X_plot[col].dtype == "object":
            X_plot[col] = pd.Categorical(X_plot[col]).codes
            X_plot[col] = X_plot[col].replace(-1, np.nan)

    return X_plot.apply(pd.to_numeric, errors="coerce")


def _get_booster_shap_values(model: Any, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Tree SHAP contributions using XGBoost's native pred_contribs.

    Returns
    -------
    shap_values : np.ndarray
        SHAP contribution matrix with shape (n_rows, n_features).

    base_values : np.ndarray
        Bias/base-value vector with shape (n_rows,).
    """
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise ImportError(
            "xgboost is required to compute Tree SHAP values for this model."
        ) from exc

    booster = model.get_booster() if hasattr(model, "get_booster") else model

    dmatrix = xgb.DMatrix(X, enable_categorical=True)
    contribs = booster.predict(dmatrix, pred_contribs=True)

    shap_values = contribs[:, :-1]
    base_values = contribs[:, -1]

    return shap_values, base_values


# ============================================================
# Logistic Regression explainability
# ============================================================

def logistic_regression_odds_ratios(
    lr_pipeline: Any,
    feature_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Extract Logistic Regression coefficients and convert them to odds ratios.

    Parameters
    ----------
    lr_pipeline : fitted sklearn Pipeline or fitted LogisticRegression
        If a Pipeline is passed, it should contain:
        - a fitted preprocessing step, commonly named 'preprocessor'
        - a fitted classifier step, commonly named 'classifier'

        If a raw LogisticRegression model is passed, feature_names must match
        the coefficient vector length.

    feature_names : sequence of str, optional
        Feature names after preprocessing. If None and lr_pipeline contains a
        fitted preprocessor with get_feature_names_out(), names are inferred.

    Returns
    -------
    pd.DataFrame
        Sorted coefficient table with:
        - feature
        - coefficient
        - odds_ratio
        - percent_change_in_odds
        - direction
        - abs_coefficient
        - interpretation

    Assumptions
    -----------
    - Binary classification.
    - Coefficients are on the log-odds scale.
    - odds_ratio = exp(coefficient).
    - odds_ratio > 1 increases odds of the positive class.
    - odds_ratio < 1 decreases odds of the positive class.
    """
    # Pipeline case
    if hasattr(lr_pipeline, "named_steps"):
        classifier = lr_pipeline.named_steps.get("classifier")

        if classifier is None:
            # fallback: take the last pipeline step
            classifier = list(lr_pipeline.named_steps.values())[-1]

        if feature_names is None:
            preprocessor = lr_pipeline.named_steps.get("preprocessor")

            if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
                feature_names = [
                    _simplify_sklearn_feature_name(x)
                    for x in preprocessor.get_feature_names_out()
                ]
            else:
                raise ValueError(
                    "feature_names must be provided when the pipeline does not "
                    "contain a preprocessor with get_feature_names_out()."
                )

    else:
        classifier = lr_pipeline

        if feature_names is None:
            raise ValueError(
                "feature_names must be provided when passing a raw LogisticRegression model."
            )

    if not hasattr(classifier, "coef_"):
        raise AttributeError("The Logistic Regression classifier must be fitted and expose coef_.")

    coef = np.asarray(classifier.coef_)

    if coef.ndim == 2:
        coef = coef[0]

    if len(feature_names) != len(coef):
        raise ValueError(
            f"Length mismatch: {len(feature_names)} feature names vs {len(coef)} coefficients."
        )

    out = pd.DataFrame({
        "feature": list(feature_names),
        "coefficient": coef,
    })

    out["odds_ratio"] = np.exp(out["coefficient"])
    out["percent_change_in_odds"] = (out["odds_ratio"] - 1.0) * 100.0
    out["direction"] = np.where(
        out["coefficient"] >= 0,
        "Increases predicted funding odds",
        "Decreases predicted funding odds",
    )
    out["abs_coefficient"] = out["coefficient"].abs()

    def _interpret(row: pd.Series) -> str:
        if row["coefficient"] >= 0:
            return (
                f"Holding other model inputs constant, this feature is associated with "
                f"{row['percent_change_in_odds']:.1f}% higher odds of 72-hour funding."
            )
        return (
            f"Holding other model inputs constant, this feature is associated with "
            f"{abs(row['percent_change_in_odds']):.1f}% lower odds of 72-hour funding."
        )

    out["interpretation"] = out.apply(_interpret, axis=1)

    return (
        out
        .sort_values("coefficient", ascending=False)
        .reset_index(drop=True)
    )


# Backward-friendly alias requested by some orchestration notes.
lr_odds_ratios = logistic_regression_odds_ratios


# ============================================================
# Tree / XGBoost SHAP explainability
# ============================================================

def explain_tree_model_shap(
    model: Any,
    X_sample: pd.DataFrame,
    feature_names: Optional[Sequence[str]] = None,
    *,
    output_dir: str = "plots",
    prefix: str = "xgb_shap",
    top_n: int = 20,
    dependence_top_k: int = 3,
    make_plots: bool = True,
) -> Dict[str, Any]:
    """
    Compute SHAP values for a fitted tree model and optionally generate plots.

    Parameters
    ----------
    model : fitted XGBoost model or Booster-like object
        Usually an XGBClassifier trained with the final feature matrix.

    X_sample : pd.DataFrame
        Sample of validation or OOT data to explain. Should contain the same
        columns used during model training.

    feature_names : sequence of str, optional
        Feature names in the same order as X_sample. If None, X_sample.columns
        are used.

    output_dir : str, default='plots'
        Directory where SHAP plots are saved.

    prefix : str, default='xgb_shap'
        Filename prefix for generated plots.

    top_n : int, default=20
        Number of features shown in the summary bar plot.

    dependence_top_k : int, default=3
        Number of top features for dependence plots.

    make_plots : bool, default=True
        If True, save summary bar, beeswarm, and dependence plots.

    Returns
    -------
    dict
        Dictionary with:
        - shap_values : np.ndarray, shape (n_rows, n_features)
        - base_values : np.ndarray, shape (n_rows,)
        - feature_importance : pd.DataFrame with mean absolute SHAP values
        - plot_paths : dict of saved plot paths
        - X_plot : numeric plotting copy of X_sample

    Assumptions
    -----------
    - Higher model score means higher positive-class propensity.
    - SHAP values are model-output contributions in the model's native margin
      space for XGBoost pred_contribs.
    - For calibrated models, explain the underlying fitted tree model, not the
      calibration wrapper.
    """
    if not isinstance(X_sample, pd.DataFrame):
        X_sample = pd.DataFrame(X_sample, columns=feature_names)

    if feature_names is None:
        feature_names = list(X_sample.columns)
    else:
        feature_names = list(feature_names)
        X_sample = X_sample[feature_names].copy()

    _ensure_output_dir(output_dir)

    shap_values, base_values = _get_booster_shap_values(model, X_sample)

    if shap_values.shape[1] != len(feature_names):
        raise ValueError(
            f"SHAP matrix has {shap_values.shape[1]} columns, but "
            f"feature_names has {len(feature_names)} entries."
        )

    mean_abs = np.abs(shap_values).mean(axis=0)

    feature_importance = (
        pd.DataFrame({
            "feature": feature_names,
            "mean_abs_shap": mean_abs,
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    X_plot = _to_numeric_for_plots(X_sample)
    plot_paths: Dict[str, str] = {}

    if make_plots:
        # Native matplotlib fallback plots are always generated.
        top_imp = feature_importance.head(top_n).sort_values("mean_abs_shap")

        plt.figure(figsize=(9, max(5, 0.35 * len(top_imp))))
        plt.barh(top_imp["feature"], top_imp["mean_abs_shap"])
        plt.xlabel("Mean |SHAP value|")
        plt.title("XGBoost SHAP Summary — Top Drivers")
        plt.tight_layout()
        bar_path = os.path.join(output_dir, f"{prefix}_summary_bar.png")
        plt.savefig(bar_path, dpi=160, bbox_inches="tight")
        plt.close()
        plot_paths["summary_bar"] = bar_path

        # Use shap package if available for beeswarm and richer summary plots.
        try:
            import shap

            explanation = shap.Explanation(
                values=shap_values,
                base_values=base_values,
                data=X_plot[feature_names].values,
                feature_names=feature_names,
            )

            plt.figure()
            shap.plots.beeswarm(explanation, max_display=top_n, show=False)
            beeswarm_path = os.path.join(output_dir, f"{prefix}_beeswarm.png")
            plt.savefig(beeswarm_path, dpi=160, bbox_inches="tight")
            plt.close()
            plot_paths["beeswarm"] = beeswarm_path

            for feature in feature_importance.head(dependence_top_k)["feature"]:
                plt.figure()
                shap.plots.scatter(
                    explanation[:, feature],
                    color=explanation,
                    show=False,
                )
                dep_path = os.path.join(
                    output_dir,
                    f"{prefix}_dependence_{feature}.png".replace("/", "_")
                )
                plt.savefig(dep_path, dpi=160, bbox_inches="tight")
                plt.close()
                plot_paths[f"dependence_{feature}"] = dep_path

        except Exception as exc:
            warnings.warn(
                f"shap package plotting failed; generated summary bar only. Reason: {exc}"
            )

            # Manual dependence fallback for top features.
            for feature in feature_importance.head(dependence_top_k)["feature"]:
                idx = feature_names.index(feature)
                plt.figure(figsize=(8, 5))
                plt.scatter(
                    X_plot[feature],
                    shap_values[:, idx],
                    s=8,
                    alpha=0.35,
                )
                plt.axhline(0, linestyle="--", linewidth=1)
                plt.xlabel(feature)
                plt.ylabel("SHAP value")
                plt.title(f"SHAP Dependence — {feature}")
                plt.tight_layout()
                dep_path = os.path.join(
                    output_dir,
                    f"{prefix}_dependence_{feature}.png".replace("/", "_")
                )
                plt.savefig(dep_path, dpi=160, bbox_inches="tight")
                plt.close()
                plot_paths[f"dependence_{feature}"] = dep_path

    return {
        "shap_values": shap_values,
        "base_values": base_values,
        "feature_importance": feature_importance,
        "plot_paths": plot_paths,
        "X_plot": X_plot,
    }


# Backward-friendly alias requested by some orchestration notes.
shap_analysis = explain_tree_model_shap


def get_top_shap_reasons(
    shap_values: Union[np.ndarray, pd.DataFrame, Dict[str, Any]],
    X: Optional[pd.DataFrame],
    feature_names: Optional[Sequence[str]] = None,
    *,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """
    Return top-k SHAP reasons per row for CRM justification.

    Parameters
    ----------
    shap_values : np.ndarray, pd.DataFrame, or dict
        SHAP values with shape (n_rows, n_features). If a dict is passed, this
        function expects the key 'shap_values', matching explain_tree_model_shap.

    X : pd.DataFrame or None
        Original feature matrix for the same rows. If provided, feature values
        are included in the reason output.

    feature_names : sequence of str, optional
        Feature names in SHAP column order. Required if shap_values is an array
        and X is None.

    top_k : int, default=3
        Number of strongest absolute SHAP contributors to return per row.

    Returns
    -------
    list of dict
        One dict per row:
        {
            'top_reasons': [
                {
                    'feature': str,
                    'feature_value': value or None,
                    'shap_value': float,
                    'direction': 'pushes_score_up' or 'pushes_score_down'
                }, ...
            ]
        }

    Assumptions
    -----------
    - Positive SHAP value pushes the score toward higher funding propensity.
    - Negative SHAP value pushes the score toward lower funding propensity.
    - Row order of shap_values and X must match exactly.
    """
    if isinstance(shap_values, dict):
        shap_matrix = shap_values["shap_values"]
    elif isinstance(shap_values, pd.DataFrame):
        shap_matrix = shap_values.values
        if feature_names is None:
            feature_names = list(shap_values.columns)
    else:
        shap_matrix = np.asarray(shap_values)

    if feature_names is None:
        if X is not None:
            feature_names = list(X.columns)
        else:
            raise ValueError("feature_names must be provided when X is None.")

    feature_names = list(feature_names)

    if shap_matrix.shape[1] != len(feature_names):
        raise ValueError(
            f"SHAP matrix has {shap_matrix.shape[1]} columns, but "
            f"feature_names has {len(feature_names)} entries."
        )

    if X is not None:
        X_local = X[feature_names].reset_index(drop=True).copy()
        if len(X_local) != shap_matrix.shape[0]:
            raise ValueError("X and shap_values must have the same number of rows.")
    else:
        X_local = None

    reasons: List[Dict[str, Any]] = []

    for row_idx in range(shap_matrix.shape[0]):
        row_values = shap_matrix[row_idx]
        top_indices = np.argsort(np.abs(row_values))[::-1][:top_k]

        top_reasons = []
        for idx in top_indices:
            feature = feature_names[idx]
            shap_value = float(row_values[idx])

            if X_local is not None:
                raw_value = X_local.iloc[row_idx][feature]

                if pd.isna(raw_value):
                    feature_value = None
                elif isinstance(raw_value, (np.integer, np.floating)):
                    feature_value = float(raw_value)
                else:
                    feature_value = str(raw_value)
            else:
                feature_value = None

            top_reasons.append({
                "feature": feature,
                "feature_value": feature_value,
                "shap_value": shap_value,
                "direction": "pushes_score_up" if shap_value >= 0 else "pushes_score_down",
            })

        reasons.append({"top_reasons": top_reasons})

    return reasons
