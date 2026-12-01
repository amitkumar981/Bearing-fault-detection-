from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from src.bearing_fault_detection.data import load_signal
from src.bearing_fault_detection.preprocessing import make_windows
from src.bearing_fault_detection.features import extract_features
from src.bearing_fault_detection.envelope import extract_envelope_features


FEATURE_ALIASES = {
    "crest_factor": "Crest factor",
    "pearson_kurtosis": "Pearson kurtosis",
    "BPFO_ratio": "BPFO peak/background",
    "BPFI_ratio": "BPFI peak/background",
}


def resolve_recording_metadata(
    filename: str,
    project_root: Path,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Resolve RPM and sampling metadata from the existing recording registry.

    A filename must match recording_id or the basename of relative_path.
    Ambiguous or missing matches are rejected; RPM is never guessed.
    """
    registry_path = project_root / params["paths"]["recording_registry"]
    if not registry_path.is_file():
        raise FileNotFoundError(f"Recording registry not found: {registry_path}")

    registry = pd.read_csv(registry_path)
    required = {"recording_id", "relative_path", "speed_setting_rpm", "nominal_fs_hz"}
    missing = required.difference(registry.columns)
    if missing:
        raise ValueError(f"Recording registry is missing metadata columns: {sorted(missing)}")

    uploaded_name = Path(filename).name
    uploaded_stem = Path(uploaded_name).stem
    matches = registry.loc[
        registry["recording_id"].astype(str).eq(uploaded_stem)
        | registry["relative_path"].astype(str).map(lambda value: Path(value).name).eq(uploaded_name)
    ].copy()

    if matches.empty:
        raise ValueError(
            f"No recording metadata found for {uploaded_name!r}. "
            "The MAT file must match a recording_id or relative_path basename "
            "in metadata/recording_registry.csv."
        )

    for field in ["speed_setting_rpm", "nominal_fs_hz"]:
        values = pd.to_numeric(matches[field], errors="coerce").dropna().unique()
        if len(values) != 1:
            raise ValueError(
                f"Metadata for {uploaded_name!r} has missing or conflicting {field} values."
            )
        matches[field] = float(values[0])

    if matches["recording_id"].nunique() != 1:
        raise ValueError(f"Filename {uploaded_name!r} matches multiple recording IDs.")

    row = matches.iloc[0]
    rpm = float(row["speed_setting_rpm"])
    fs = float(row["nominal_fs_hz"])
    expected_fs = float(params["preprocessing"]["fs_hz"])

    if not np.isfinite(rpm) or rpm <= 0:
        raise ValueError(f"Invalid RPM metadata for {uploaded_name!r}: {rpm}")
    if not np.isfinite(fs) or fs != expected_fs:
        raise ValueError(
            f"Sampling-rate mismatch for {uploaded_name!r}: metadata={fs}, "
            f"configured={expected_fs}. No resampling is performed."
        )

    return {
        "recording_id": str(row["recording_id"]),
        "relative_path": str(row["relative_path"]),
        "speed_setting_rpm": rpm,
        "nominal_fs_hz": fs,
        "bearing_id": str(row["bearing_id"]) if "bearing_id" in row else None,
    }


def extract_inference_features(
    signal: np.ndarray,
    rpm: float,
    params: dict[str, Any],
) -> pd.DataFrame:
    """Run the existing preprocessing, feature and envelope algorithms."""
    fs = float(params["preprocessing"]["fs_hz"])
    duration = float(params["preprocessing"]["window_seconds"])

    windows = make_windows(
        signal,
        fs,
        duration,
        bool(params["preprocessing"]["remove_mean"]),
    )
    if windows.shape[0] == 0:
        raise ValueError("Signal does not contain a complete analysis window.")

    base_features = extract_features(windows, fs, params["features"])
    base_features.insert(0, "window_no", np.arange(len(base_features)))

    envelope_features = extract_envelope_features(
        signal,
        fs,
        float(rpm),
        params["envelope"],
        duration,
    )

    combined = base_features.merge(
        envelope_features,
        on="window_no",
        how="inner",
        validate="one_to_one",
    )
    if combined.empty:
        raise ValueError(
            "No windows remain after the configured envelope edge guard. "
            "Provide a longer recording."
        )

    return combined.sort_values("window_no").reset_index(drop=True)


def predict_mat_bytes(
    file_bytes: bytes,
    filename: str,
    project_root: Path,
    params: dict[str, Any],
    model: Any,
    threshold: float,
) -> dict[str, Any]:
    """Process one uploaded Paderborn MAT file and return window/recording scores."""
    if not filename.lower().endswith(".mat"):
        raise ValueError("Only Paderborn MATLAB .mat files are supported.")
    if not file_bytes:
        raise ValueError("Uploaded MAT file is empty.")

    metadata = resolve_recording_metadata(filename, project_root, params)
    channel = params["data"]["channel"]

    # The existing loader uses the MAT variable name derived from path.stem.
    # Retain the uploaded basename so its original loader behavior is unchanged.
    safe_name = Path(filename).name
    with TemporaryDirectory(prefix="bearing_inference_") as temp_dir:
        mat_path = Path(temp_dir) / safe_name
        mat_path.write_bytes(file_bytes)
        signal = load_signal(mat_path, channel)

    feature_frame = extract_inference_features(signal, metadata["speed_setting_rpm"], params)

    configured_features = list(params["model"]["features"])
    model_columns = [FEATURE_ALIASES.get(name, name) for name in configured_features]
    missing = [column for column in model_columns if column not in feature_frame.columns]
    if missing:
        raise ValueError(f"Extracted features are missing model inputs: {missing}")

    X = feature_frame[model_columns].apply(pd.to_numeric, errors="coerce")
    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Extracted model features contain non-finite values.")

    probabilities = model.predict_proba(X)[:, 1]
    window_results = []
    for (_, row), probability in zip(feature_frame.iterrows(), probabilities):
        probability = float(probability)
        predicted_class = int(probability >= threshold)
        window_no = int(row["window_no"])
        window_results.append(
            {
                "window_no": window_no,
                "start_time_s": window_no * float(params["preprocessing"]["window_seconds"]),
                "end_time_s": (window_no + 1) * float(params["preprocessing"]["window_seconds"]),
                "predicted_class": predicted_class,
                "predicted_label": "faulty" if predicted_class else "healthy",
                "fault_probability": probability,
            }
        )

    mean_probability = float(np.mean(probabilities))
    recording_class = int(mean_probability >= threshold)

    return {
        "recording_id": metadata["recording_id"],
        "filename": safe_name,
        "bearing_id": metadata["bearing_id"],
        "speed_setting_rpm": metadata["speed_setting_rpm"],
        "sampling_rate_hz": metadata["nominal_fs_hz"],
        "channel": channel,
        "input_samples": int(signal.size),
        "input_windows": int(signal.size // (float(params["preprocessing"]["fs_hz"]) * float(params["preprocessing"]["window_seconds"]))),
        "scored_windows": int(len(window_results)),
        "windows_excluded_by_envelope_guard": int(
            signal.size // (float(params["preprocessing"]["fs_hz"]) * float(params["preprocessing"]["window_seconds"]))
            - len(window_results)
        ),
        "recording_mean_fault_probability": mean_probability,
        "recording_predicted_class": recording_class,
        "recording_predicted_label": "faulty" if recording_class else "healthy",
        "decision_threshold": float(threshold),
        "aggregation_rule": "mean window fault probability, then apply decision threshold",
        "window_predictions": window_results,
    }