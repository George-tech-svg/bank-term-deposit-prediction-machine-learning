"""Compare leakage-safe classifiers, evaluate a holdout, and save deployment artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.modeling import (
    RANDOM_STATE,
    create_pipeline,
    prepare_features,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bank-full.csv"
OUTPUT_MODEL_DIR = ROOT / "outputs" / "models"
REPORTS_DIR = ROOT / "outputs" / "reports"
FIGURES_DIR = ROOT / "outputs" / "figure"
DEPLOYMENT_DIR = ROOT / "deployment"


def candidate_models() -> dict:
    """Return comparable classifiers with a fixed, reproducible configuration."""
    return {
        "Logistic Regression (balanced)": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Extra Trees (balanced)": ExtraTreesClassifier(
            n_estimators=250,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoosting (balanced)": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


def choose_f1_threshold(target: pd.Series, probabilities: np.ndarray) -> float:
    """Choose the threshold with highest validation-set F1."""
    precision, recall, thresholds = precision_recall_curve(target, probabilities)
    if len(thresholds) == 0:
        raise ValueError("Cannot choose a decision threshold from an empty validation set")

    f1_scores = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(precision[:-1]),
        where=(precision[:-1] + recall[:-1]) != 0,
    )
    return float(thresholds[int(np.argmax(f1_scores))])


def calculate_metrics(
    target: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(target, predictions, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(target, probabilities)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "accuracy": float(accuracy_score(target, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "decision_threshold": float(threshold),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
    }


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH, sep=";")
    if "y" not in data.columns:
        raise ValueError("The dataset must contain the 'y' target column")

    target = data.pop("y").map({"no": 0, "yes": 1})
    if target.isna().any():
        raise ValueError("Target column 'y' must contain only 'yes' and 'no'")
    features = prepare_features(data)

    train_valid_indices, test_indices = train_test_split(
        np.arange(len(target)),
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    train_indices, validation_indices = train_test_split(
        train_valid_indices,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=target.iloc[train_valid_indices],
    )

    validation_results = {}
    fitted_candidates = {}
    for name, classifier in candidate_models().items():
        pipeline = create_pipeline(classifier)
        pipeline.fit(features.iloc[train_indices], target.iloc[train_indices])
        validation_probabilities = pipeline.predict_proba(
            features.iloc[validation_indices]
        )[:, 1]
        threshold = choose_f1_threshold(
            target.iloc[validation_indices], validation_probabilities
        )
        validation_results[name] = calculate_metrics(
            target.iloc[validation_indices],
            validation_probabilities,
            threshold,
        )
        fitted_candidates[name] = pipeline
        print(
            f"{name}: validation AP="
            f"{validation_results[name]['average_precision']:.4f}, "
            f"F1={validation_results[name]['f1']:.4f}, "
            f"threshold={threshold:.4f}"
        )

    best_name = max(
        validation_results,
        key=lambda name: (
            validation_results[name]["average_precision"],
            validation_results[name]["f1"],
        ),
    )
    decision_threshold = validation_results[best_name]["decision_threshold"]
    best_pipeline = fitted_candidates[best_name]

    # Keep the test split untouched by both model and threshold selection.
    final_training_indices = np.concatenate([train_indices, validation_indices])
    best_pipeline.fit(
        features.iloc[final_training_indices],
        target.iloc[final_training_indices],
    )
    test_probabilities = best_pipeline.predict_proba(features.iloc[test_indices])[:, 1]
    test_metrics = calculate_metrics(
        target.iloc[test_indices],
        test_probabilities,
        decision_threshold,
    )
    test_positive_rate = float(target.iloc[test_indices].mean())

    report = {
        "selected_model": best_name,
        "selection_metric": "validation average precision; F1 used as tie-breaker",
        "threshold_selection": "validation F1",
        "decision_threshold": decision_threshold,
        "excluded_feature": "duration (unavailable before the marketing call)",
        "scikit_learn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "split_sizes": {
            "train": int(len(train_indices)),
            "validation": int(len(validation_indices)),
            "test": int(len(test_indices)),
        },
        "test_positive_class_rate_baseline": test_positive_rate,
        "validation_comparison": validation_results,
        "test_metrics": test_metrics,
    }

    OUTPUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DEPLOYMENT_DIR.mkdir(parents=True, exist_ok=True)
    output_paths = [
        OUTPUT_MODEL_DIR / "best_model.pkl",
        DEPLOYMENT_DIR / "best_model.pkl",
    ]
    for model_path in output_paths:
        joblib.dump(best_pipeline, model_path)

    preprocessor = best_pipeline.named_steps["preprocessor"]
    joblib.dump(preprocessor, OUTPUT_MODEL_DIR / "preprocessor.pkl")
    joblib.dump(preprocessor, DEPLOYMENT_DIR / "preprocessor.pkl")

    report_text = json.dumps(report, indent=2, allow_nan=False)
    (OUTPUT_MODEL_DIR / "model_metrics.json").write_text(
        report_text + "\n", encoding="utf-8"
    )
    (DEPLOYMENT_DIR / "model_metrics.json").write_text(
        report_text + "\n", encoding="utf-8"
    )
    (REPORTS_DIR / "model_performance_report.json").write_text(
        report_text + "\n", encoding="utf-8"
    )
    (REPORTS_DIR / "model_performance_report.txt").write_text(
        "\n".join(
            [
                f"Selected model: {best_name}",
                f"Decision threshold: {decision_threshold:.4f}",
                f"Test average precision: {test_metrics['average_precision']:.4f}",
                f"Test positive-class prevalence baseline: {test_positive_rate:.4f}",
                f"Test ROC AUC: {test_metrics['roc_auc']:.4f}",
                f"Test precision: {test_metrics['precision']:.4f}",
                f"Test recall: {test_metrics['recall']:.4f}",
                f"Test F1: {test_metrics['f1']:.4f}",
                f"Test accuracy: {test_metrics['accuracy']:.4f}",
                f"Test balanced accuracy: {test_metrics['balanced_accuracy']:.4f}",
                f"Confusion matrix: {test_metrics['confusion_matrix']}",
                "Duration was excluded because it is not known before the call.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    model_names = list(validation_results)
    positions = np.arange(len(model_names))
    width = 0.36
    figure, axis = plt.subplots(figsize=(11, 6))
    axis.bar(
        positions - width / 2,
        [validation_results[name]["average_precision"] for name in model_names],
        width,
        label="Average precision",
    )
    axis.bar(
        positions + width / 2,
        [validation_results[name]["f1"] for name in model_names],
        width,
        label="F1 (validation-selected threshold)",
    )
    axis.set_xticks(positions, model_names, rotation=15, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Leakage-safe model comparison on validation data")
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(figure)

    print(f"\nSelected model: {best_name}")
    print(f"Decision threshold: {decision_threshold:.4f}")
    print("Untouched test metrics:")
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
