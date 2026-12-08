#!/usr/bin/env python3
"""IT3190 - Task 2: Comprehensive Hyperparameter Tuning & Fair Model Comparison.

Tunes Logistic Regression (C, L1/L2) and Decision Tree (max_depth, min_samples_leaf,
ccp_alpha pruning) under the exact same 5-fold Stratified CV protocol as Random Forest
across both feature settings (Admission-only and Semester-1 early warning).

Supports optional integration with Step 1 engineered Semester-1 ratio features via
`--fe-mode {none,core,extended}` without altering the default raw-feature baseline.

Usage:
    python tune_models_comparison.py --cv 5 --output-dir artifacts
    python tune_models_comparison.py --fe-mode core --cv 5 --output-dir artifacts/step2_fe_core
    python tune_models_comparison.py --fe-mode extended --cv 5 --output-dir artifacts/step2_fe_extended
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.tree import DecisionTreeClassifier

from train_student_dropout import (
    RANDOM_STATE,
    TARGET_COL,
    baseline_models,
    evaluate_model,
    get_feature_sets,
    json_safe_params,
    load_dataset,
    make_pipeline,
    set_seed,
    tune_random_forest,
)


def dropout_recall_func(y_true, y_pred) -> float:
    return float(recall_score(y_true == "Dropout", y_pred == "Dropout", zero_division=0))


CV_SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "macro_f1": "f1_macro",
    "dropout_recall": make_scorer(dropout_recall_func),
}


def evaluate_cv(
    pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_columns: List[str],
    cv_splits: int = 5,
) -> Dict[str, float]:
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        pipeline,
        X_train[feature_columns],
        y_train,
        cv=cv,
        scoring=CV_SCORING,
        n_jobs=-1,
        return_train_score=False,
    )
    return {
        "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
        "cv_accuracy_std": float(scores["test_accuracy"].std()),
        "cv_balanced_accuracy_mean": float(scores["test_balanced_accuracy"].mean()),
        "cv_balanced_accuracy_std": float(scores["test_balanced_accuracy"].std()),
        "cv_macro_f1_mean": float(scores["test_macro_f1"].mean()),
        "cv_macro_f1_std": float(scores["test_macro_f1"].std()),
        "cv_dropout_recall_mean": float(scores["test_dropout_recall"].mean()),
        "cv_dropout_recall_std": float(scores["test_dropout_recall"].std()),
    }


def tune_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_columns: List[str],
    cv_splits: int = 5,
    quick: bool = False,
) -> GridSearchCV:
    estimator = LogisticRegression(
        solver="saga",
        max_iter=5000,
        tol=1e-3,
        random_state=RANDOM_STATE,
    )
    pipeline = make_pipeline(feature_columns, estimator)

    param_grid = {
        "model__C": [0.1, 1.0, 10.0] if quick else [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
        "model__penalty": ["l1", "l2"],
        "model__class_weight": [None, "balanced"],
    }

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        refit=True,
        cv=cv,
        n_jobs=-1,
        verbose=1,
        return_train_score=False,
    )
    search.fit(X_train[feature_columns], y_train)
    return search


def tune_decision_tree(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_columns: List[str],
    n_iter: int = 48,
    cv_splits: int = 5,
) -> RandomizedSearchCV:
    estimator = DecisionTreeClassifier(random_state=RANDOM_STATE)
    pipeline = make_pipeline(feature_columns, estimator)

    param_distributions = {
        "model__criterion": ["gini", "entropy"],
        "model__max_depth": [4, 6, 8, 10, 12, 16, None],
        "model__min_samples_split": [2, 5, 10, 20],
        "model__min_samples_leaf": [1, 2, 4, 8, 12, 20],
        "model__ccp_alpha": [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01],
        "model__class_weight": [None, "balanced"],
    }

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="f1_macro",
        refit=True,
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        return_train_score=False,
    )
    search.fit(X_train[feature_columns], y_train)
    return search


def save_untuned_vs_tuned_plot(
    cv_df: pd.DataFrame,
    path: Path,
    feature_sets: Dict[str, List[str]],
    fe_mode: str = "none",
) -> None:
    models = ["LogisticRegression", "DecisionTree", "RandomForest"]
    settings = ["admission", "semester1"]
    fe_tag = "" if fe_mode == "none" else f", +{fe_mode} FE"
    titles = {
        "admission": f"Admission-only ({len(feature_sets['admission'])} features)",
        "semester1": f"Semester-1 Early Warning ({len(feature_sets['semester1'])} features{fe_tag})",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    x = np.arange(len(models))
    width = 0.34

    for ax, setting in zip(axes, settings):
        sub = cv_df[cv_df["feature_setting"] == setting]
        untuned = sub[sub["stage"] == "untuned"].set_index("model")
        tuned = sub[sub["stage"] == "tuned"].set_index("model")

        u_vals = [untuned.loc[m, "cv_macro_f1_mean"] for m in models]
        u_errs = [untuned.loc[m, "cv_macro_f1_std"] for m in models]
        t_vals = [tuned.loc[m, "cv_macro_f1_mean"] for m in models]
        t_errs = [tuned.loc[m, "cv_macro_f1_std"] for m in models]

        bars1 = ax.bar(x - width / 2, u_vals, width, yerr=u_errs, capsize=4, label="Untuned")
        bars2 = ax.bar(x + width / 2, t_vals, width, yerr=t_errs, capsize=4, label="Tuned")

        if "Dummy" in untuned.index:
            dummy_f1 = untuned.loc["Dummy", "cv_macro_f1_mean"]
            ax.axhline(dummy_f1, linestyle="--", linewidth=1, color="gray", label=f"Dummy ({dummy_f1:.3f})")

        for bar in list(bars1) + list(bars2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)

        ax.set_title(titles[setting])
        ax.set_xticks(x, labels=models, rotation=12)
        ax.set_ylim(0, 0.85)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.5)

    axes[0].set_ylabel("5-Fold CV Macro-F1")
    fig.suptitle("Untuned vs. Tuned Models Comparison (5-Fold Stratified CV)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    set_seed()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_raw, source = load_dataset(args.data)
    print(f"Loaded dataset from: {source} | shape={df_raw.shape}")

    # Build base feature lists BEFORE adding sem1_* columns to avoid leaking into admission
    feature_sets = get_feature_sets(df_raw)
    if args.fe_mode != "none":
        from experiments_step1_fe_imbalance import (
            CORE_FE_COLS,
            EXTENDED_FE_COLS,
            add_semester1_features,
        )

        df = add_semester1_features(df_raw)
        extra_cols = CORE_FE_COLS if args.fe_mode == "core" else EXTENDED_FE_COLS
        feature_sets["semester1"] = feature_sets["semester1"] + list(extra_cols)
        print(f"Applied Step-1 feature engineering ({args.fe_mode}): +{len(extra_cols)} Semester-1 features -> {extra_cols}")
    else:
        df = df_raw

    X_all = df.drop(columns=[TARGET_COL])
    y_all = df[TARGET_COL]

    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=args.test_size,
        stratify=y_all,
        random_state=RANDOM_STATE,
    )
    X_train, X_test = X_all.iloc[train_idx].copy(), X_all.iloc[test_idx].copy()
    y_train, y_test = y_all.iloc[train_idx].copy(), y_all.iloc[test_idx].copy()

    rf_n_iter = min(args.rf_n_iter, 8) if args.quick else args.rf_n_iter
    dt_n_iter = min(args.dt_n_iter, 16) if args.quick else args.dt_n_iter

    cv_rows = []
    test_rows = []
    best_params_summary: Dict[str, Dict[str, dict]] = {"fe_mode": args.fe_mode}

    for setting, features in feature_sets.items():
        print(f"\n================ {setting.upper()} ({len(features)} features | fe_mode={args.fe_mode}) ================")
        best_params_summary[setting] = {}

        # 1) Untuned baselines under the exact same CV protocol
        for name, estimator in baseline_models().items():
            pipe = make_pipeline(features, estimator)
            cv_metrics = evaluate_cv(pipe, X_train, y_train, features, cv_splits=args.cv)
            cv_rows.append(
                {
                    "fe_mode": args.fe_mode,
                    "feature_setting": setting,
                    "num_features": len(features),
                    "model": name,
                    "stage": "untuned",
                    **cv_metrics,
                }
            )

        # 2) Hyperparameter tuning for LR, DT, and RF
        searches = {
            "LogisticRegression": tune_logistic_regression(
                X_train, y_train, features, cv_splits=args.cv, quick=args.quick
            ),
            "DecisionTree": tune_decision_tree(
                X_train, y_train, features, n_iter=dt_n_iter, cv_splits=args.cv
            ),
            "RandomForest": tune_random_forest(
                X_train, y_train, features, n_iter=rf_n_iter, cv_splits=args.cv
            ),
        }

        for name, search in searches.items():
            best_params = json_safe_params(search.best_params_)
            print(f"[{setting}] {name} best CV Macro-F1: {search.best_score_:.4f}")
            print(f"    best_params: {best_params}")

            cv_metrics = evaluate_cv(
                search.best_estimator_, X_train, y_train, features, cv_splits=args.cv
            )
            cv_rows.append(
                {
                    "fe_mode": args.fe_mode,
                    "feature_setting": setting,
                    "num_features": len(features),
                    "model": name,
                    "stage": "tuned",
                    **cv_metrics,
                }
            )

            test_metrics, _, _ = evaluate_model(
                search.best_estimator_, X_test[features], y_test
            )
            test_rows.append(
                {
                    "fe_mode": args.fe_mode,
                    "feature_setting": setting,
                    "num_features": len(features),
                    "model": name,
                    "best_cv_macro_f1": float(search.best_score_),
                    **test_metrics,
                    "best_params": json.dumps(best_params, ensure_ascii=False),
                }
            )
            best_params_summary[setting][name] = {
                "num_features": len(features),
                "best_cv_macro_f1": float(search.best_score_),
                "best_params": best_params,
                "test_metrics": test_metrics,
            }

    cv_df = pd.DataFrame(cv_rows).sort_values(
        ["feature_setting", "stage", "cv_macro_f1_mean"],
        ascending=[True, True, False],
    )
    test_df = pd.DataFrame(test_rows).sort_values(
        ["feature_setting", "macro_f1"],
        ascending=[True, False],
    )

    cv_df.to_csv(output_dir / "model_comparison_tuned_cv.csv", index=False)
    test_df.to_csv(output_dir / "model_comparison_tuned_test.csv", index=False)
    with open(output_dir / "best_hyperparameters_all_models.json", "w", encoding="utf-8") as f:
        json.dump(best_params_summary, f, indent=2, ensure_ascii=False)
    save_untuned_vs_tuned_plot(
        cv_df,
        output_dir / "model_comparison_tuned.png",
        feature_sets=feature_sets,
        fe_mode=args.fe_mode,
    )

    print("\n=== 5-Fold CV Comparison (Untuned vs. Tuned) ===")
    print(cv_df[["feature_setting", "num_features", "stage", "model", "cv_accuracy_mean", "cv_balanced_accuracy_mean", "cv_macro_f1_mean", "cv_dropout_recall_mean"]].to_string(index=False))

    print("\n=== Hold-out Test Comparison (Tuned Models) ===")
    print(test_df[["feature_setting", "num_features", "model", "best_cv_macro_f1", "accuracy", "balanced_accuracy", "macro_f1", "recall_dropout", "f1_dropout", "f1_enrolled"]].to_string(index=False))

    print(f"\nSaved Task 2 artifacts to: {output_dir.resolve()}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=None, help="Optional path to local dataset CSV.")
    parser.add_argument("--output-dir", type=str, default="artifacts")
    parser.add_argument(
        "--fe-mode",
        type=str,
        choices=["none", "core", "extended"],
        default="none",
        help="Optional Step-1 Semester-1 feature engineering: none (30 raw), core (+2 ratios), extended (+5 ratios).",
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--rf-n-iter", type=int, default=24)
    parser.add_argument("--dt-n-iter", type=int, default=48)
    parser.add_argument("--quick", action="store_true", help="Fast smoke run with fewer candidates.")
    return parser


if __name__ == "__main__":
    run(build_arg_parser().parse_args())