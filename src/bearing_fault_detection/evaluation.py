from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = PROJECT_ROOT / "params.yaml"

# Exact four-fold bearing-separated design from the established reference
# experiment. Each fold trains on one healthy + one faulty bearing and
# validates on the other healthy + faulty bearing.
DEFAULT_FOLDS = [
    {"fold": 1, "train_bearings": ["K002", "KI04"], "validation_bearings": ["K001", "KA04"]},
    {"fold": 2, "train_bearings": ["K002", "KA04"], "validation_bearings": ["K001", "KI04"]},
    {"fold": 3, "train_bearings": ["K001", "KI04"], "validation_bearings": ["K002", "KA04"]},
    {"fold": 4, "train_bearings": ["K001", "KA04"], "validation_bearings": ["K002", "KI04"]},
]

# Configuration names previously introduced in params.yaml -> actual CSV
# column names in development_features_with_envelope_modular.csv.
FEATURE_ALIASES = {
    "crest_factor": "Crest factor",
    "pearson_kurtosis": "Pearson kurtosis",
    "BPFO_ratio": "BPFO peak/background",
    "BPFI_ratio": "BPFI peak/background",
}

LABEL_MAP = {"healthy": 0, "faulty": 1}


def load_params() -> dict[str, Any]:
    """Load project configuration."""
    with PARAMS_PATH.open("r", encoding="utf-8") as file:
        params = yaml.safe_load(file)
    if not isinstance(params, dict):
        raise ValueError("params.yaml must contain a YAML mapping.")
    return params


def resolve_feature_columns(configured_features: list[str], available: list[str]) -> list[str]:
    """Resolve configured feature keys to the exact feature CSV column names."""
    resolved = []
    for feature in configured_features:
        column = FEATURE_ALIASES.get(feature, feature)
        if column not in available:
            raise ValueError(
                f"Configured model feature {feature!r} resolves to {column!r}, "
                f"which is absent from the feature dataset. Available columns: {available}"
            )
        resolved.append(column)

    if len(resolved) != len(set(resolved)):
        raise ValueError("The configured model feature list contains duplicates.")
    return resolved


def load_dataset(params: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Load and validate the development feature dataset."""
    feature_path = PROJECT_ROOT / params["paths"]["envelope_features"]
    if not feature_path.is_file():
        raise FileNotFoundError(f"Feature dataset not found: {feature_path}")

    frame = pd.read_csv(feature_path)

    required = {"recording_id", "bearing_id", "condition"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Feature dataset is missing required columns: {sorted(missing)}")

    configured_features = params["model"]["features"]
    feature_columns = resolve_feature_columns(configured_features, frame.columns.tolist())

    frame = frame.copy()
    frame["label"] = frame["condition"].map(LABEL_MAP)
    if frame["label"].isna().any():
        unknown = sorted(frame.loc[frame["label"].isna(), "condition"].astype(str).unique())
        raise ValueError(f"Unknown condition labels found: {unknown}")

    # Do not silently include final-test or other partitions.
    if "partition" in frame.columns:
        frame = frame.loc[frame["partition"].eq("development")].copy()

    # The current reference design evaluates the two healthy and two faulty
    # development bearings only.
    expected_bearings = {"K001", "K002", "KA04", "KI04"}
    actual_bearings = set(frame["bearing_id"].astype(str).unique())
    if not expected_bearings.issubset(actual_bearings):
        raise ValueError(
            "The development dataset does not contain all bearings required "
            f"by the reference folds. Expected at least {sorted(expected_bearings)}, "
            f"found {sorted(actual_bearings)}."
        )

    numeric = frame[feature_columns].apply(pd.to_numeric, errors="coerce")
    invalid = ~np.isfinite(numeric.to_numpy(dtype=float))
    if invalid.any():
        bad_count = int(invalid.any(axis=1).sum())
        raise ValueError(
            f"{bad_count} rows contain missing or non-finite model feature values. "
            "Resolve these explicitly before evaluation; rows are not silently dropped."
        )
    frame.loc[:, feature_columns] = numeric
    return frame, feature_columns


def get_folds(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Read fold definitions from params.yaml or use the reference defaults."""
    configured = params.get("evaluation", {}).get("folds")
    folds = configured if configured else DEFAULT_FOLDS

    normalized = []
    for item in folds:
        normalized.append(
            {
                "fold": int(item["fold"]),
                "train_bearings": [str(x) for x in item["train_bearings"]],
                "validation_bearings": [str(x) for x in item["validation_bearings"]],
            }
        )
    return normalized


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probability: np.ndarray,
) -> dict[str, Any]:
    """Calculate binary classification metrics and confusion-matrix counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    try:
        auc = float(roc_auc_score(y_true, y_probability))
    except ValueError:
        auc = float("nan")

    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def validate_fold(frame: pd.DataFrame, fold: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select fold data and enforce bearing-level separation."""
    train_bearings = set(fold["train_bearings"])
    validation_bearings = set(fold["validation_bearings"])

    overlap = train_bearings.intersection(validation_bearings)
    if overlap:
        raise ValueError(f"Fold {fold['fold']} has bearing leakage: {sorted(overlap)}")

    train = frame.loc[frame["bearing_id"].isin(train_bearings)].copy()
    validation = frame.loc[frame["bearing_id"].isin(validation_bearings)].copy()

    if train.empty or validation.empty:
        raise ValueError(f"Fold {fold['fold']} has an empty training or validation set.")

    if set(train["bearing_id"]) != train_bearings:
        raise ValueError(
            f"Fold {fold['fold']} training bearings do not match the configured list."
        )
    if set(validation["bearing_id"]) != validation_bearings:
        raise ValueError(
            f"Fold {fold['fold']} validation bearings do not match the configured list."
        )

    if train["label"].nunique() != 2 or validation["label"].nunique() != 2:
        raise ValueError(
            f"Fold {fold['fold']} must contain both healthy and faulty classes "
            "in training and validation."
        )
    return train, validation


def evaluate(params: dict[str, Any]) -> pd.DataFrame:
    """Run bearing-separated folds and return window/recording metric rows."""
    # Import through the same module used by model.py when run as a script.
    try:
        from .model import fit_model
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from model import fit_model

    frame, feature_columns = load_dataset(params)
    folds = get_folds(params)
    results: list[dict[str, Any]] = []

    for fold in folds:
        train, validation = validate_fold(frame, fold)

        X_train = train[feature_columns]
        y_train = train["label"].astype(int)
        X_validation = validation[feature_columns]
        y_validation = validation["label"].astype(int)

        # A fresh pipeline per fold prevents scaler/model information leaking
        # from validation bearings into training.
        pipeline = fit_model(X_train, y_train, params)

        probabilities = pipeline.predict_proba(X_validation)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        common = {
            "fold": fold["fold"],
            "train_bearings": ",".join(fold["train_bearings"]),
            "validation_bearings": ",".join(fold["validation_bearings"]),
        }

        window_metrics = calculate_metrics(
            y_validation.to_numpy(), predictions, probabilities
        )
        results.append({**common, "evaluation_level": "window", **window_metrics})

        # Recording-level score: mean fault probability across all windows
        # belonging to a recording, then apply the same 0.5 decision threshold.
        recording_frame = validation[
            ["recording_id", "label"]
        ].copy()
        recording_frame["fault_probability"] = probabilities
        recording_predictions = (
            recording_frame.groupby("recording_id", as_index=False)
            .agg(
                label=("label", "first"),
                label_count=("label", "nunique"),
                fault_probability=("fault_probability", "mean"),
            )
        )
        if recording_predictions["label_count"].ne(1).any():
            raise ValueError(
                f"Fold {fold['fold']} contains recordings with inconsistent labels."
            )

        recording_y = recording_predictions["label"].to_numpy(dtype=int)
        recording_probability = recording_predictions["fault_probability"].to_numpy()
        recording_predicted = (recording_probability >= 0.5).astype(int)

        recording_metrics = calculate_metrics(
            recording_y, recording_predicted, recording_probability
        )
        results.append(
            {**common, "evaluation_level": "recording", **recording_metrics}
        )

        logging.info(
            "Fold %s complete | train=%s | validation=%s | "
            "window balanced_accuracy=%.4f | recording balanced_accuracy=%.4f",
            fold["fold"],
            common["train_bearings"],
            common["validation_bearings"],
            window_metrics["balanced_accuracy"],
            recording_metrics["balanced_accuracy"],
        )

    return pd.DataFrame(results)


def main() -> None:
    """Run evaluation and save the fold-level metrics report."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    params = load_params()
    report = evaluate(params)

    output_path = PROJECT_ROOT / params["paths"]["evaluation_report"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False)

    print(f"Evaluation completed. Report saved to: {output_path}")
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()