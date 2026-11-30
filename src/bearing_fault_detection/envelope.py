"""Reproduce notebook 06 envelope ratios on original interior windows."""

from pathlib import Path
import logging
import sys
import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, sosfiltfilt, hilbert, welch

logger = logging.getLogger("bearing_fault_detection.envelope")


def vibration_envelope(x, fs, settings):
    """Filter the full recording and calculate its Hilbert envelope."""
    x = np.asarray(x, dtype=float)

    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("Signal must be a finite one-dimensional recording.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling rate must be positive and finite.")
    if not np.isfinite(settings["padding_s"]) or settings["padding_s"] < 0:
        raise ValueError("Padding duration must be nonnegative and finite.")

    sos = butter(
        settings["filter_order"], settings["carrier_hz"],
        btype="bandpass", fs=fs, output="sos"
    )
    filtered = sosfiltfilt(
        sos, x - x.mean(),
        padtype=settings["filter_padtype"],
        padlen=settings["filter_padlen"]
    )
    padding = int(settings["padding_s"] * fs)
    padded = np.pad(filtered, padding, mode=settings["padding_mode"])

    return np.abs(hilbert(padded))[padding:padding + x.size]


def peak_ratio(frequency, power, target, settings):
    """Calculate target peak divided by nearby median PSD background."""
    width = settings["peak_half_width_hz"]
    inner, outer = settings["background_distance_hz"]

    if (
        not np.isfinite([target, width, inner, outer]).all()
        or not (target > 0 and 0 < width < inner < outer)
    ):
        raise ValueError("Check target, peak width and background distances.")

    distance = np.abs(frequency - target)
    peak = power[distance <= width]
    background = power[(distance >= inner) & (distance <= outer)]

    if not peak.size or not background.size:
        raise ValueError("Frequency grid does not resolve the search regions.")

    median = np.median(background)
    if not np.isfinite(median) or median <= 0:
        raise ValueError("PSD background must be positive and finite.")

    ratio = peak.max() / median
    if not np.isfinite(ratio):
        raise ValueError("Envelope ratio is non-finite.")

    return ratio


def extract_envelope_features(x, fs, rpm, settings, window_seconds=1.0):
    """Calculate two envelope ratios while preserving original window IDs."""
    values = [fs, rpm, window_seconds, settings["reference_speed_rpm"]]
    if not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError("Rates, speeds and window duration must be positive and finite.")

    samples = fs * window_seconds
    if not np.isfinite(samples) or samples < 1 or samples != int(samples):
        raise ValueError("Window duration must give a whole number of samples.")
    if not np.isfinite(settings["guard_s"]) or settings["guard_s"] < 0:
        raise ValueError("Edge guard must be nonnegative and finite.")

    envelope = vibration_envelope(x, fs, settings)
    size = int(samples)
    guard = int(settings["guard_s"] * fs)

    numbers = np.arange(envelope.size // size)
    starts = numbers * size
    keep = (starts >= guard) & (starts + size <= envelope.size - guard)

    if not keep.any():
        raise ValueError("No complete original windows remain outside the edge guard.")

    windows = np.array([
        envelope[start:start + size] for start in starts[keep]
    ])
    frequency, power = welch(
        windows, fs=fs, nperseg=size, axis=1, **settings["welch"]
    )

    result = pd.DataFrame({"window_no": numbers[keep]})
    scale = rpm / settings["reference_speed_rpm"]

    for name in ["BPFO", "BPFI"]:
        target = settings["references_hz"][name] * scale
        result[f"{name} peak/background"] = [
            peak_ratio(frequency, p, target, settings) for p in power
        ]

    return result


def build_envelope_features(project, params):
    """Calculate envelope ratios and join them to the original features."""
    from bearing_fault_detection.data import load_signal

    project = Path(project)
    paths, settings = params["paths"], params["envelope"]
    base = pd.read_csv(project / paths["features"])
    keys = ["recording_id", "window_no"]

    if base.empty or base.duplicated(keys).any():
        raise ValueError("Base features must have unique, nonempty window IDs.")

    eligible = (
        base["partition"].eq("development")
        & base["eligible_for_analysis"].eq(True)
    )
    if not eligible.all():
        raise ValueError("Only eligible development recordings may be processed.")

    fs = params["preprocessing"]["fs_hz"]
    duration = params["preprocessing"]["window_seconds"]

    if (
        not base["nominal_fs_hz"].eq(fs).all()
        or not base["window_samples"].eq(fs * duration).all()
    ):
        raise ValueError("Base window sampling rate/length differs from configuration.")

    fields = ["relative_path", "bearing_id", "condition", "speed_setting_rpm"]
    if base.groupby("recording_id")[fields].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Recording metadata is inconsistent across base windows.")

    if any(name in base for name in ["BPFO peak/background", "BPFI peak/background"]):
        raise ValueError("Use the base feature table without envelope columns.")

    records = base.drop_duplicates("recording_id")
    tables = []

    for _, record in records.iterrows():
        path = project / paths["raw_data"] / record["relative_path"]
        x = load_signal(path, params["data"]["channel"])

        ratios = extract_envelope_features(
            x, fs, float(record["speed_setting_rpm"]), settings, duration
        )
        ratios.insert(0, "recording_id", record["recording_id"])
        tables.append(ratios)

        logger.info(
            "Prepared %s | retained window numbers=%s",
            record["recording_id"], ratios["window_no"].tolist()
        )

    ratios = pd.concat(tables, ignore_index=True)
    combined = ratios.merge(
        base, on=keys, how="left", validate="one_to_one", indicator=True
    )

    if not combined["_merge"].eq("both").all():
        raise ValueError("Envelope window IDs do not match the base feature table.")

    combined = combined.drop(columns="_merge")
    output = project / paths["envelope_features"]
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False)

    logger.info(
        "Saved 2 envelope features for %d retained windows from %d recordings | file=%s",
        len(combined), combined["recording_id"].nunique(), output
    )
    return combined


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(project), str(project / "src")]

    from logging_config import setup_logging

    setup_logging(project)

    try:
        with (project / "params.yaml").open(encoding="utf-8") as file:
            params = yaml.safe_load(file)

        build_envelope_features(project, params)

    except Exception:
        logger.exception("Envelope extraction failed.")
        raise