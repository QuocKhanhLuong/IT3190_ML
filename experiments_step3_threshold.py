"""Tune Semester-1 alerts on out-of-fold predictions and evaluate the locked rule."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, confusion_matrix,
                             precision_recall_curve, f1_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from app.risk import classify, LABELS
from experiments_step1_fe_imbalance import BASELINE_RF_PARAMS, COL_APPROVED
from train_student_dropout import (
    RANDOM_STATE, TARGET_COL, find_local_dataset, get_feature_sets, load_dataset, make_pipeline,
)


def load_step3_dataset(data):
    """Use the team's CSV reader for both local and official UCI data."""
    if data and not Path(data).is_file():
        raise FileNotFoundError(f"Dataset specified by --data does not exist: {data}")
    if find_local_dataset(data) is not None:
        return load_dataset(data)

    url = "https://archive.ics.uci.edu/static/public/697/data.csv"
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Cannot download UCI 697. Save {url} locally and pass --data PATH.") from exc
    with TemporaryDirectory() as folder:
        csv_path = Path(folder) / "data.csv"
        csv_path.write_bytes(response.content)
        df, _ = load_dataset(str(csv_path))
    if df.shape != (4424, 37):
        raise ValueError(f"Unexpected UCI 697 dataset shape: {df.shape}")
    return df, url


def select_thresholds(y, scores):
    """Search percentage points so the displayed boundaries are exact."""
    positive = np.asarray(y) == "Dropout"
    if not positive.any() or positive.all():
        raise ValueError("Both Dropout and non-Dropout records are required.")
    rows = []
    for pct in range(1, 101):
        threshold = pct / 100
        alerts = scores >= threshold
        tp = int((alerts & positive).sum())
        rows.append(dict(threshold=threshold, precision=tp / max(int(alerts.sum()), 1),
                         recall=tp / positive.sum(), alerts=int(alerts.sum())))
    grid = pd.DataFrame(rows)
    ranked = grid.sort_values(["precision", "recall", "threshold"], ascending=False)
    candidates = ranked[ranked.recall >= .80]
    if candidates.empty:
        raise ValueError("No threshold on the grid achieves 80% recall.")
    high = candidates.iloc[0]
    watch = ranked[(ranked.threshold < high.threshold) & (ranked.recall >= .90)]
    if watch.empty:
        raise ValueError("No distinct monitoring threshold achieves 90% recall.")
    return grid, watch.iloc[0], high


def evaluate(y, pred):
    report = classification_report(y, pred, labels=list(LABELS), output_dict=True, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y == "Dropout", pred == "Dropout", labels=[False, True]).ravel()
    return dict(precision=report["Dropout"]["precision"], recall_dropout=report["Dropout"]["recall"],
                f1_dropout=report["Dropout"]["f1-score"], macro_f1=f1_score(y, pred, average="macro"),
                accuracy=accuracy_score(y, pred), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


def plot_pr(y, scores, low, high, dest):
    precision, recall, _ = precision_recall_curve(y == "Dropout", scores)
    fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
    ax.plot(recall, precision, color="#196b83", lw=2)
    for row, name, color in [(high, "Cảnh báo", "#bc4134"), (low, "Theo dõi", "#d08a0d")]:
        ax.scatter(row.recall, row.precision, color=color, s=65, zorder=3,
                   label=f"{name} ≥ {row.threshold:.0%}  ·  R {row.recall:.1%}  ·  P {row.precision:.1%}")
    ax.set(xlim=(0, 1.02), ylim=(0, 1.03), xlabel="Recall", ylabel="Precision",
           title="Dropout  ·  Dự đoán ngoài mẫu trên 5 phần của tập huấn luyện")
    ax.grid(alpha=.16)
    ax.legend(loc="lower left")
    fig.savefig(dest / "precision_recall.png", dpi=160)
    plt.close(fig)


def audit(y, predictions, X, dest):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    metrics = {}
    for ax, col, label in zip(axes, ["prediction", "adjusted_prediction"], ["Argmax", "Sau điều chỉnh"]):
        pred = predictions[col].to_numpy()
        metrics[col] = evaluate(y, pred)
        cm = confusion_matrix(y, pred, labels=list(LABELS))
        ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d", im_kw={"vmin": 0, "vmax": cm.sum(axis=1).max()})
        ax.set(title=label, xlabel="Dự đoán", ylabel="Thực tế")
        pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(dest / f"matrix_{col}.csv")
    fig.savefig(dest / "confusion_matrices.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(metrics).T.to_csv(dest / "comparison.csv")
    actual = y == "Dropout"
    alert = predictions.alert.to_numpy()
    records = predictions.assign(row_id=X.index, actual=y, approved=X[COL_APPROVED].to_numpy(),
                                 tuition_current=X["Tuition fees up to date"].to_numpy(),
                                 grade=X["Curricular units 1st sem (grade)"].to_numpy())
    records["outcome"] = np.select([actual & alert, actual, alert], ["TP", "FN", "FP"], default="TN")
    records.to_csv(dest / "test_predictions.csv", index=False, encoding="utf-8-sig")
    for code in ["FN", "FP"]:
        records[records.outcome == code].to_csv(dest / f"{code}.csv", index=False, encoding="utf-8-sig")
    records.groupby("outcome").agg(count=("actual", "size"), median_approved=("approved", "median"),
                                   median_grade=("grade", "median"), tuition_current=("tuition_current", "mean"),
                                   median_score=("prob_Dropout", "median")).to_csv(dest / "error_profile.csv")
    return metrics


def run(data, dest):
    df, source = load_step3_dataset(data)
    features = get_feature_sets(df)["semester1"]
    if len(features) != 30 or set(df[TARGET_COL]) != set(LABELS):
        raise ValueError("Expected UCI 697 with 30 Semester-1 features and three target classes.")
    train, test = train_test_split(np.arange(len(df)), test_size=.2, stratify=df[TARGET_COL],
                                   random_state=RANDOM_STATE)
    X, y = df[features].iloc[train], df[TARGET_COL].iloc[train]
    model = make_pipeline(features, RandomForestClassifier(**BASELINE_RF_PARAMS, class_weight="balanced"))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    # cross_val_predict returns probability columns in sorted class order.
    print("Computing 5-fold out-of-fold probabilities...", flush=True)
    oof = cross_val_predict(model, X, y, cv=folds, method="predict_proba")
    scores = oof[:, list(np.unique(y)).index("Dropout")]
    grid, low, high = select_thresholds(y, scores)
    dest.mkdir(parents=True, exist_ok=True)
    grid.to_csv(dest / "thresholds_cv.csv", index=False)
    plot_pr(y, scores, low, high, dest)
    print("Selected thresholds", low.threshold, high.threshold, flush=True)
    model.fit(X, y)
    X_test = df[features].iloc[test]
    preds = classify(model.predict_proba(X_test), model.classes_, low.threshold, high.threshold)
    metrics = audit(df[TARGET_COL].iloc[test].to_numpy(), preds, X_test, dest)
    demo = X_test.head(40).copy()
    demo.insert(0, "student_id", [f"SV{i:03d}" for i in range(1, len(demo) + 1)])
    demo.to_csv(dest / "demo.csv", index=False)
    path = dest / "student_dropout_semester1_rf.joblib"
    joblib.dump(model, path, compress=3)
    metadata = dict(dataset_source=source, dataset_shape=list(df.shape), final_features=features,
                    final_feature_setting="semester1", random_state=RANDOM_STATE, cv_folds=5,
                    train_size=len(train), test_size=len(test), model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    thresholds={"low": low.threshold, "high": high.threshold},
                    oof={"watch": low.to_dict(), "alert": high.to_dict()}, comparison=metrics,
                    test_metrics=metrics["prediction"])
    (dest / "metrics_and_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(pd.DataFrame(metrics).T.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/step3"))
    args = parser.parse_args()
    run(args.data, args.output_dir)
