#!/usr/bin/env python3
"""IT3190 - Step 1 Experiments: Feature Engineering & Class Imbalance Handling.

Standalone experiment script for Task 1 of the Final Report plan:
  1) Feature Engineering: create Semester-1 academic ratio features
     (pass rate, evaluation rate, and extended ratios) with safe zero-division handling.
  2) Class Imbalance Handling: evaluate SMOTE variants (strictly inside CV folds via
     imblearn Pipeline to prevent data leakage) and class_weight tuning to improve
     minority-class Enrolled F1 and overall Macro-F1.
  3) Hold-out Test Comparison: compare Progress Report baseline vs FE vs SMOTE vs
     Class Weight tuning on the exact same stratified 80/20 split (random_state=42).

Outputs are written to `artifacts/step1/` so existing Progress Report artifacts
are not overwritten.

Usage:
    python experiments_step1_fe_imbalance.py
    python experiments_step1_fe_imbalance.py --data data/dataset.csv --output-dir artifacts/step1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import BorderlineSMOTE, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier

from train_student_dropout import (
    CLASS_ORDER,
    RANDOM_STATE,
    TARGET_COL,
    get_feature_sets,
    load_dataset,
    make_preprocessor,
    set_seed,
)

# Best Random Forest hyperparameters from the Progress Report (Semester-1 setting)
BASELINE_RF_PARAMS: Dict[str, Any] = {
    "n_estimators": 700,
    "min_samples_split": 2,
    "min_samples_leaf": 4,
    "max_features": "sqrt",
    "max_depth": None,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

COL_ENROLLED = "Curricular units 1st sem (enrolled)"
COL_EVALUATIONS = "Curricular units 1st sem (evaluations)"
COL_APPROVED = "Curricular units 1st sem (approved)"
COL_WITHOUT_EVAL = "Curricular units 1st sem (without evaluations)"

CORE_FE_COLS = [
    "sem1_pass_rate",
    "sem1_eval_rate",
]

EXTENDED_FE_COLS = [
    "sem1_pass_rate",
    "sem1_eval_rate",
    "sem1_approval_per_eval",
    "sem1_failed_units",
    "sem1_no_eval_rate",
]


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> np.ndarray:
    """Element-wise division returning 0.0 wherever denominator is 0."""
    num = numerator.to_numpy(dtype=float)
    den = denominator.to_numpy(dtype=float)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def add_semester1_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create Semester-1 academic ratio features without touching Semester-2 data."""
    out = df.copy()
    enrolled = out[COL_ENROLLED]
    evaluations = out[COL_EVALUATIONS]
    approved = out[COL_APPROVED]
    without_eval = out[COL_WITHOUT_EVAL]

    # Core ratio features specified in the Progress Report
    out["sem1_pass_rate"] = safe_divide(approved, enrolled)
    out["sem1_eval_rate"] = safe_divide(evaluations, enrolled)

    # Extended Semester-1 academic features for ablation
    out["sem1_approval_per_eval"] = safe_divide(approved, evaluations)
    out["sem1_failed_units"] = np.maximum(enrolled - approved, 0)
    out["sem1_no_eval_rate"] = safe_divide(without_eval, enrolled)
    return out


def make_cv_scorers() -> Dict[str, Any]:
    return {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "macro_f1": "f1_macro",
        "enrolled_f1": make_scorer(
            lambda y_true, y_pred: f1_score(
                y_true == "Enrolled", y_pred == "Enrolled", zero_division=0
            )
        ),
        "enrolled_recall": make_scorer(
            lambda y_true, y_pred: recall_score(
                y_true == "Enrolled", y_pred == "Enrolled", zero_division=0
            )
        ),
        "enrolled_precision": make_scorer(
            lambda y_true, y_pred: precision_score(
                y_true == "Enrolled", y_pred == "Enrolled", zero_division=0
            )
        ),
        "dropout_recall": make_scorer(
            lambda y_true, y_pred: recall_score(
                y_true == "Dropout", y_pred == "Dropout", zero_division=0
            )
        ),
        "dropout_f1": make_scorer(
            lambda y_true, y_pred: f1_score(
                y_true == "Dropout", y_pred == "Dropout", zero_division=0
            )
        ),
    }


def evaluate_holdout(
    model: ImbPipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> Tuple[Dict[str, float], pd.DataFrame]:
    pred = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "macro_precision": float(
            precision_score(y_test, pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_test, pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
    }
    for label in CLASS_ORDER:
        key = label.lower()
        metrics[f"precision_{key}"] = float(
            precision_score(y_test == label, pred == label, zero_division=0)
        )
        metrics[f"recall_{key}"] = float(
            recall_score(y_test == label, pred == label, zero_division=0)
        )
        metrics[f"f1_{key}"] = float(
            f1_score(y_test == label, pred == label, zero_division=0)
        )

    report = pd.DataFrame(
        classification_report(
            y_test,
            pred,
            labels=CLASS_ORDER,
            output_dict=True,
            zero_division=0,
        )
    ).T
    return metrics, report


def run_fe_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_configs: Dict[str, List[str]],
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """Compare Raw vs Core Ratios vs Extended Ratios across classifiers via 5-fold CV."""
    scorers = make_cv_scorers()
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "RandomForest_Tuned": RandomForestClassifier(
            class_weight="balanced", **BASELINE_RF_PARAMS
        ),
    }

    rows = []
    for cfg_name, cols in feature_configs.items():
        for model_name, estimator in models.items():
            pipe = ImbPipeline(
                steps=[
                    ("preprocess", make_preprocessor(cols)),
                    ("model", estimator),
                ]
            )
            scores = cross_validate(
                pipe,
                X_train[cols],
                y_train,
                cv=cv,
                scoring=scorers,
                n_jobs=-1,
                return_train_score=False,
            )
            rows.append(
                {
                    "feature_config": cfg_name,
                    "num_features": len(cols),
                    "model": model_name,
                    "cv_macro_f1_mean": float(scores["test_macro_f1"].mean()),
                    "cv_macro_f1_std": float(scores["test_macro_f1"].std()),
                    "cv_enrolled_f1_mean": float(scores["test_enrolled_f1"].mean()),
                    "cv_enrolled_f1_std": float(scores["test_enrolled_f1"].std()),
                    "cv_dropout_recall_mean": float(
                        scores["test_dropout_recall"].mean()
                    ),
                    "cv_balanced_acc_mean": float(
                        scores["test_balanced_accuracy"].mean()
                    ),
                    "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["model", "cv_macro_f1_mean"], ascending=[True, False]
    )


def build_imbalance_strategies() -> Dict[str, Tuple[Any, Any]]:
    """Return mapping of strategy_name -> (sampler_or_None, class_weight)."""
    return {
        "No_Handling (CW=None)": (None, None),
        "CW_balanced (Baseline)": (None, "balanced"),
        "CW_balanced_subsample": (None, "balanced_subsample"),
        "CW_Enrolled_1.5x": (
            None,
            {"Dropout": 1.0, "Enrolled": 1.5, "Graduate": 1.0},
        ),
        "CW_Enrolled_2.0x": (
            None,
            {"Dropout": 1.0, "Enrolled": 2.0, "Graduate": 1.0},
        ),
        "CW_Enrolled_2.5x": (
            None,
            {"Dropout": 1.0, "Enrolled": 2.5, "Graduate": 1.0},
        ),
        "CW_Enrolled_3.0x": (
            None,
            {"Dropout": 1.0, "Enrolled": 3.0, "Graduate": 1.0},
        ),
        "CW_Drop1.5_Enr2.5": (
            None,
            {"Dropout": 1.5, "Enrolled": 2.5, "Graduate": 1.0},
        ),
        "CW_Drop1.5_Enr3.0": (
            None,
            {"Dropout": 1.5, "Enrolled": 3.0, "Graduate": 1.0},
        ),
        "SMOTE_auto (k=5)": (
            SMOTE(sampling_strategy="auto", k_neighbors=5, random_state=RANDOM_STATE),
            None,
        ),
        "SMOTE_auto (k=3)": (
            SMOTE(sampling_strategy="auto", k_neighbors=3, random_state=RANDOM_STATE),
            None,
        ),
        "SMOTE_Enrolled_only": (
            SMOTE(sampling_strategy="minority", k_neighbors=5, random_state=RANDOM_STATE),
            None,
        ),
        "BorderlineSMOTE (k=5)": (
            BorderlineSMOTE(
                sampling_strategy="auto", k_neighbors=5, random_state=RANDOM_STATE
            ),
            None,
        ),
        "SMOTE_auto + CW_balanced": (
            SMOTE(sampling_strategy="auto", k_neighbors=5, random_state=RANDOM_STATE),
            "balanced",
        ),
    }


def make_imbalance_pipeline(
    cols: List[str], sampler: Any, class_weight: Any
) -> ImbPipeline:
    steps: List[Tuple[str, Any]] = [("preprocess", make_preprocessor(cols))]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(
        ("model", RandomForestClassifier(class_weight=class_weight, **BASELINE_RF_PARAMS))
    )
    return ImbPipeline(steps=steps)


def run_imbalance_experiments(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cols: List[str],
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """Evaluate SMOTE and class_weight strategies via 5-fold CV (leakage-free)."""
    scorers = make_cv_scorers()
    strategies = build_imbalance_strategies()

    rows = []
    for name, (sampler, cw) in strategies.items():
        pipe = make_imbalance_pipeline(cols, sampler, cw)
        scores = cross_validate(
            pipe,
            X_train[cols],
            y_train,
            cv=cv,
            scoring=scorers,
            n_jobs=-1,
            return_train_score=False,
        )
        rows.append(
            {
                "strategy": name,
                "uses_smote": sampler is not None,
                "cv_macro_f1_mean": float(scores["test_macro_f1"].mean()),
                "cv_macro_f1_std": float(scores["test_macro_f1"].std()),
                "cv_enrolled_f1_mean": float(scores["test_enrolled_f1"].mean()),
                "cv_enrolled_f1_std": float(scores["test_enrolled_f1"].std()),
                "cv_enrolled_precision_mean": float(
                    scores["test_enrolled_precision"].mean()
                ),
                "cv_enrolled_recall_mean": float(scores["test_enrolled_recall"].mean()),
                "cv_dropout_recall_mean": float(scores["test_dropout_recall"].mean()),
                "cv_dropout_f1_mean": float(scores["test_dropout_f1"].mean()),
                "cv_balanced_acc_mean": float(scores["test_balanced_accuracy"].mean()),
                "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False)


def save_fe_ablation_plot(fe_df: pd.DataFrame, path: Path) -> None:
    models = ["LogisticRegression", "DecisionTree", "RandomForest_Tuned"]
    configs = ["raw_sem1", "sem1_core_ratios", "sem1_extended_ratios"]
    config_labels = {
        "raw_sem1": "Raw Sem-1 (30)",
        "sem1_core_ratios": "+ Core Ratios (32)",
        "sem1_extended_ratios": "+ Extended Ratios (35)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(models))
    width = 0.25

    for ax, metric, title in [
        (axes[0], "cv_macro_f1_mean", "5-Fold CV Macro-F1"),
        (axes[1], "cv_enrolled_f1_mean", "5-Fold CV Enrolled F1"),
    ]:
        for i, cfg in enumerate(configs):
            vals = [
                fe_df.loc[
                    (fe_df["model"] == m) & (fe_df["feature_config"] == cfg), metric
                ].values[0]
                for m in models
            ]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=config_labels[cfg])
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.006,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_xticks(x, labels=models, rotation=15, ha="right")
        ax.set_ylim(0, 0.85)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.suptitle("Step 1: Feature Engineering Ablation (Semester-1 Setting)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_imbalance_plot(imb_df: pd.DataFrame, path: Path) -> None:
    plot_df = imb_df.sort_values("cv_macro_f1_mean", ascending=True)
    y = np.arange(len(plot_df))
    height = 0.38

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(
        y + height / 2,
        plot_df["cv_macro_f1_mean"],
        height,
        label="CV Macro-F1",
        color="#2b6cb0",
    )
    ax.barh(
        y - height / 2,
        plot_df["cv_enrolled_f1_mean"],
        height,
        label="CV Enrolled F1",
        color="#dd6b20",
    )

    for idx, (_, row) in enumerate(plot_df.iterrows()):
        ax.text(
            row["cv_macro_f1_mean"] + 0.005,
            idx + height / 2,
            f"{row['cv_macro_f1_mean']:.4f}",
            va="center",
            fontsize=8,
        )
        ax.text(
            row["cv_enrolled_f1_mean"] + 0.005,
            idx - height / 2,
            f"{row['cv_enrolled_f1_mean']:.4f}",
            va="center",
            fontsize=8,
        )

    ax.set_yticks(y, labels=plot_df["strategy"])
    ax.set_xlim(0, 0.82)
    ax.set_xlabel("5-Fold CV Score")
    ax.set_title("Step 1: Class Imbalance Strategies (SMOTE vs Class Weight Tuning)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_holdout_plot(holdout_df: pd.DataFrame, path: Path) -> None:
    metrics = ["macro_f1", "f1_enrolled", "recall_enrolled", "recall_dropout", "accuracy"]
    metric_labels = ["Macro-F1", "Enrolled F1", "Enrolled Recall", "Dropout Recall", "Accuracy"]

    x = np.arange(len(metrics))
    n_models = len(holdout_df)
    width = 0.8 / n_models

    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i, (_, row) in enumerate(holdout_df.iterrows()):
        vals = [row[m] for m in metrics]
        offset = (i - (n_models - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=row["experiment"])
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.008,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )

    ax.set_xticks(x, labels=metric_labels)
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("Hold-out Test Score")
    ax.set_title("Step 1: Hold-out Test Comparison (Before vs After FE & Imbalance Handling)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_importance_plot(imp_df: pd.DataFrame, path: Path, top_k: int = 18) -> None:
    top = imp_df.head(top_k).sort_values("importance_mean", ascending=True)
    colors = [
        "#dd6b20" if f in EXTENDED_FE_COLS else "#3182ce" for f in top["feature"]
    ]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color=colors)
    ax.set_xlabel("Decrease in Macro-F1 after permutation")
    ax.set_title(f"Top {top_k} Permutation Importances (Orange = Engineered Features)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    set_seed()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_raw, source = load_dataset(args.data)
    print(f"Loaded dataset from: {source} | shape={df_raw.shape}")

    df_fe = add_semester1_features(df_raw)
    base_feature_sets = get_feature_sets(df_raw)
    raw_sem1_cols = base_feature_sets["semester1"]

    feature_configs = {
        "raw_sem1": raw_sem1_cols,
        "sem1_core_ratios": raw_sem1_cols + CORE_FE_COLS,
        "sem1_extended_ratios": raw_sem1_cols + EXTENDED_FE_COLS,
    }

    X_all = df_fe.drop(columns=[TARGET_COL])
    y_all = df_fe[TARGET_COL]

    # Exact same stratified 80/20 split as train_student_dropout.py
    train_idx, test_idx = train_test_split(
        np.arange(len(df_fe)),
        test_size=args.test_size,
        stratify=y_all,
        random_state=RANDOM_STATE,
    )
    X_train, X_test = X_all.iloc[train_idx].copy(), X_all.iloc[test_idx].copy()
    y_train, y_test = y_all.iloc[train_idx].copy(), y_all.iloc[test_idx].copy()
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=RANDOM_STATE)

    # ------------------------------------------------------------------
    # 1) Feature Engineering Ablation (5-fold CV)
    # ------------------------------------------------------------------
    print("\n=== [1/3] Feature Engineering Ablation (5-fold CV) ===")
    fe_df = run_fe_ablation(X_train, y_train, feature_configs, cv)
    print(fe_df.to_string(index=False))
    fe_df.to_csv(output_dir / "fe_ablation_cv.csv", index=False)
    save_fe_ablation_plot(fe_df, output_dir / "fe_ablation_cv.png")

    rf_fe = fe_df[fe_df["model"] == "RandomForest_Tuned"].sort_values(
        "cv_macro_f1_mean", ascending=False
    )
    best_fe_name = str(rf_fe.iloc[0]["feature_config"])
    # Ensure we test imbalance strategies on the best engineered feature config
    engineered_rf = rf_fe[rf_fe["feature_config"] != "raw_sem1"]
    best_engineered_name = str(engineered_rf.iloc[0]["feature_config"])
    chosen_fe_name = best_fe_name if best_fe_name != "raw_sem1" else best_engineered_name
    chosen_cols = feature_configs[chosen_fe_name]
    print(
        f"\nBest RF feature config on CV: {best_fe_name} "
        f"(using '{chosen_fe_name}' with {len(chosen_cols)} features for imbalance experiments)"
    )

    # ------------------------------------------------------------------
    # 2) Class Imbalance Strategies (SMOTE vs Class Weight, 5-fold CV)
    # ------------------------------------------------------------------
    print(f"\n=== [2/3] Imbalance Strategies on '{chosen_fe_name}' (5-fold CV) ===")
    imb_df = run_imbalance_experiments(X_train, y_train, chosen_cols, cv)
    print(imb_df.to_string(index=False))
    imb_df.to_csv(output_dir / "imbalance_strategies_cv.csv", index=False)
    save_imbalance_plot(imb_df, output_dir / "imbalance_comparison_cv.png")

    best_overall_row = imb_df.iloc[0]
    best_overall_name = str(best_overall_row["strategy"])

    best_smote_df = imb_df[imb_df["uses_smote"]].sort_values(
        "cv_macro_f1_mean", ascending=False
    )
    best_smote_name = str(best_smote_df.iloc[0]["strategy"])

    best_cw_df = imb_df[~imb_df["uses_smote"]].sort_values(
        "cv_macro_f1_mean", ascending=False
    )
    best_cw_name = str(best_cw_df.iloc[0]["strategy"])

    best_enrolled_f1_name = str(
        imb_df.sort_values("cv_enrolled_f1_mean", ascending=False).iloc[0]["strategy"]
    )

    print(f"\nBest CV Macro-F1 strategy : {best_overall_name}")
    print(f"Best CV SMOTE strategy    : {best_smote_name}")
    print(f"Best CV ClassWeight       : {best_cw_name}")
    print(f"Best CV Enrolled-F1       : {best_enrolled_f1_name}")

    # ------------------------------------------------------------------
    # 3) Hold-out Test Evaluation (evaluated once per selected candidate)
    # ------------------------------------------------------------------
    print("\n=== [3/3] Hold-out Test Comparison ===")
    strategies = build_imbalance_strategies()

    holdout_candidates: List[Tuple[str, List[str], Any, Any]] = [
        ("Baseline (Raw Sem1 + CW_balanced)", raw_sem1_cols, None, "balanced"),
        (f"FE only ({chosen_fe_name} + CW_balanced)", chosen_cols, None, "balanced"),
    ]

    added_names = {"CW_balanced (Baseline)"}
    for tag, strat_name in [
        ("FE + Best SMOTE", best_smote_name),
        ("FE + Best CW", best_cw_name),
        ("FE + Best Enrolled-F1", best_enrolled_f1_name),
    ]:
        if strat_name not in added_names:
            sampler, cw = strategies[strat_name]
            holdout_candidates.append((f"{tag}: {strat_name}", chosen_cols, sampler, cw))
            added_names.add(strat_name)

    holdout_rows = []
    fitted_models: Dict[str, Tuple[ImbPipeline, List[str], pd.DataFrame]] = {}
    for exp_label, cols, sampler, cw in holdout_candidates:
        pipe = make_imbalance_pipeline(cols, sampler, cw)
        pipe.fit(X_train[cols], y_train)
        metrics, report = evaluate_holdout(pipe, X_test[cols], y_test)
        holdout_rows.append({"experiment": exp_label, **metrics})
        fitted_models[exp_label] = (pipe, cols, report)

    holdout_df = pd.DataFrame(holdout_rows)
    print(holdout_df.to_string(index=False))
    holdout_df.to_csv(output_dir / "holdout_comparison.csv", index=False)
    save_holdout_plot(holdout_df, output_dir / "holdout_before_after.png")

    # Save classification report & permutation importance for the best CV-selected model
    best_exp_label = None
    for exp_label, _, _, _ in holdout_candidates:
        if best_overall_name in exp_label:
            best_exp_label = exp_label
            break
    if best_exp_label is None:
        best_exp_label = holdout_candidates[1][0]

    best_pipe, best_cols, best_report = fitted_models[best_exp_label]
    best_report.to_csv(output_dir / "best_model_classification_report.csv")

    print(f"\nComputing permutation importance for: {best_exp_label}")
    perm = permutation_importance(
        best_pipe,
        X_test[best_cols],
        y_test,
        scoring="f1_macro",
        n_repeats=args.permutation_repeats,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    imp_df = (
        pd.DataFrame(
            {
                "feature": best_cols,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(output_dir / "fe_permutation_importance.csv", index=False)
    save_importance_plot(imp_df, output_dir / "fe_permutation_importance.png")

    summary = {
        "dataset_source": source,
        "random_state": RANDOM_STATE,
        "cv_folds": args.cv,
        "test_size": args.test_size,
        "best_fe_config_cv": best_fe_name,
        "chosen_fe_config": chosen_fe_name,
        "best_overall_strategy_cv": best_overall_name,
        "best_smote_strategy_cv": best_smote_name,
        "best_cw_strategy_cv": best_cw_name,
        "best_enrolled_f1_strategy_cv": best_enrolled_f1_name,
        "holdout_results": holdout_rows,
        "top_10_features": imp_df.head(10).to_dict(orient="records"),
    }
    with open(output_dir / "step1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nAll Step 1 artifacts saved to: {output_dir.resolve()}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="artifacts/step1")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--permutation-repeats", type=int, default=10)
    return parser


if __name__ == "__main__":
    run(build_arg_parser().parse_args())
