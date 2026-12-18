"""Offline signal processing and 9-class Decision Tree trainer for tyre pressure diagnostics.

Segments 12-channel tri-axial vibration data (4x MPU-9250 sensors sampled at 10 Hz)
into fixed 64-sample windows (6.4 s), extracts time-domain and FFT frequency-domain
features, trains a normalized interpretable Decision Tree classifier across Classes 0-8,
and exports evaluation metrics, decision rules, plots, and a serialized model artifact.

Reference:
    Mat Zain, M. S., & Junoh, A. K. (2026). IoT-Driven Vibration Sensing and
    Decision-Tree Analytics for Multi-Class Tyre Pressure Diagnostics.
    Advanced and Sustainable Technologies (ASET), 5(1), 244-261.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

# Acquisition and signal-processing constants matching the ASET (2026) study
SAMPLING_RATE_HZ: float = 10.0
WINDOW_SIZE: int = 64
GRAVITY_MS2: float = 9.80665

SENSOR_CHANNELS: list[str] = [
    "S1X", "S1Y", "S1Z",  # Sensor 1: Front-Left (FL)
    "S2X", "S2Y", "S2Z",  # Sensor 2: Front-Right (FR)
    "S3X", "S3Y", "S3Z",  # Sensor 3: Rear-Left (RL)
    "S4X", "S4Y", "S4Z",  # Sensor 4: Rear-Right (RR)
]

# Nine-class tyre pressure scheme (Table 3, ASET 2026)
CLASS_DESCRIPTIONS: dict[int, str] = {
    0: "Ideal (FL:230 FR:230 RL:220 RR:220 kPa)",
    1: "FL Moderate Under-Inflated (200-220 kPa)",
    2: "FL Severe Under-Inflated (180-190 kPa)",
    3: "FR Moderate Under-Inflated (200-220 kPa)",
    4: "FR Severe Under-Inflated (180-190 kPa)",
    5: "RL Moderate Under-Inflated (200-210 kPa)",
    6: "RL Severe Under-Inflated (170-190 kPa)",
    7: "RR Moderate Under-Inflated (200-210 kPa)",
    8: "RR Severe Under-Inflated (170-190 kPa)",
}

# Mapping from class label -> (affected_sensor_index_1_based or None, severity_level)
_CLASS_SENSOR_SEVERITY: dict[int, tuple[int | None, int]] = {
    0: (None, 0),
    1: (1, 1),
    2: (1, 2),
    3: (2, 1),
    4: (2, 2),
    5: (3, 1),
    6: (3, 2),
    7: (4, 1),
    8: (4, 2),
}


def generate_synthetic_dataset(
    windows_per_class: int = 40,
    window_size: int = WINDOW_SIZE,
    fs: float = SAMPLING_RATE_HZ,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a physics-inspired synthetic vibration dataset for offline demo testing.

    Simulates nominal low-amplitude, low-frequency oscillations for Class 0 and
    progressively larger amplitudes, higher variability, and broader spectral peaks
    on the corresponding wheel sensor for under-inflated Classes 1-8.

    Note:
        This synthetic dataset is intended strictly for testing code execution and
        reproducibility when the real vehicle MariaDB export is not present.
    """
    rng = np.random.default_rng(seed)
    records: list[pd.DataFrame] = []
    t = np.arange(window_size) / fs

    for cls_id, (affected_sensor, severity) in _CLASS_SENSOR_SEVERITY.items():
        data: dict[str, np.ndarray] = {}

        for sensor_idx in range(1, 5):
            # Nominal wheel-well vibration parameters (in m/s^2)
            base_amp = 0.65
            noise_std = 0.35
            extra_freq = 0.0
            extra_amp = 0.0
            mean_shift = 0.0

            if affected_sensor == sensor_idx:
                if severity == 1:  # Moderate under-inflation
                    base_amp = 1.05
                    noise_std = 0.58
                    extra_freq = 2.4
                    extra_amp = 0.45
                    mean_shift = 0.06
                elif severity == 2:  # Severe under-inflation
                    base_amp = 1.55
                    noise_std = 0.85
                    extra_freq = 3.6
                    extra_amp = 0.85
                    mean_shift = 0.14
            elif affected_sensor is not None:
                # Subtle structural coupling transmitted across the chassis
                base_amp += 0.08 * severity
                noise_std += 0.05 * severity

            for axis_idx, axis in enumerate(("X", "Y", "Z")):
                col_name = f"S{sensor_idx}{axis}"
                axis_scale = 1.0 if axis == "Z" else (0.9 if axis == "X" else 0.8)
                chunks: list[np.ndarray] = []

                for _ in range(windows_per_class):
                    phase = rng.uniform(0, 2 * np.pi)
                    f_base = 0.6 + 0.15 * axis_idx + rng.normal(0, 0.03)
                    sig = (
                        mean_shift * axis_scale
                        + (base_amp * axis_scale) * np.sin(2 * np.pi * f_base * t + phase)
                        + rng.normal(0, noise_std * axis_scale, size=window_size)
                    )
                    if extra_amp > 0.0:
                        f_fault = extra_freq + 0.2 * axis_idx + rng.normal(0, 0.05)
                        sig += (extra_amp * axis_scale) * np.sin(2 * np.pi * f_fault * t + phase / 2)
                    chunks.append(sig)

                data[col_name] = np.concatenate(chunks)

        df_cls = pd.DataFrame(data)
        df_cls["class"] = cls_id
        records.append(df_cls)

    return pd.concat(records, ignore_index=True)


def load_vibration_csv(
    csv_path: Path,
    label_col: str = "class",
    units: str = "ms2",
) -> pd.DataFrame:
    """Load vibration CSV exported from MariaDB and validate required columns."""
    df = pd.read_csv(csv_path)
    missing = [c for c in SENSOR_CHANNELS + [label_col] if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}. "
            f"Expected sensor columns {SENSOR_CHANNELS} and label column '{label_col}'."
        )

    df = df[SENSOR_CHANNELS + [label_col]].dropna().copy()
    for col in SENSOR_CHANNELS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(np.float64)
    df[label_col] = df[label_col].astype(int)

    if units == "g":
        df[SENSOR_CHANNELS] = df[SENSOR_CHANNELS] * GRAVITY_MS2

    if label_col != "class":
        df = df.rename(columns={label_col: "class"})

    return df


def extract_window_features(
    window: np.ndarray,
    channels: list[str] = SENSOR_CHANNELS,
    fs: float = SAMPLING_RATE_HZ,
) -> dict[str, float]:
    """Extract time-domain and FFT frequency-domain features from one (N, 12) window.

    For each of the 12 accelerometer channels, computes:
        Time-domain:
            - mean: Mean acceleration (m/s^2)
            - std: Standard deviation (m/s^2)
            - rms: Root mean square amplitude (m/s^2)
            - p2p: Peak-to-peak range (m/s^2)
        Frequency-domain (single-sided FFT after DC removal):
            - fft_peak_mag: Maximum AC spectral magnitude
            - fft_dom_freq: Dominant frequency (Hz) corresponding to peak magnitude
            - fft_mean_mag: Mean AC spectral magnitude across bins
            - fft_energy: Normalized spectral energy (sum of squared AC magnitudes)
            - fft_bandwidth: Spectral spread / standard deviation around spectral centroid (Hz)
    """
    n_samples = window.shape[0]
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    ac_freqs = freqs[1:]  # Exclude 0 Hz DC bin when locating dynamic vibration peaks

    features: dict[str, float] = {}

    for idx, ch in enumerate(channels):
        sig = window[:, idx]
        mean_val = float(np.mean(sig))
        std_val = float(np.std(sig, ddof=0))
        rms_val = float(np.sqrt(np.mean(sig ** 2)))
        p2p_val = float(np.ptp(sig))

        # Single-sided FFT on zero-mean signal to focus on dynamic oscillations
        centered = sig - mean_val
        mags = np.abs(np.fft.rfft(centered)) / n_samples
        ac_mags = mags[1:]

        peak_idx = int(np.argmax(ac_mags))
        peak_mag = float(ac_mags[peak_idx])
        dom_freq = float(ac_freqs[peak_idx])
        mean_mag = float(np.mean(ac_mags))
        spectral_energy = float(np.sum(ac_mags ** 2))

        mag_sum = float(np.sum(ac_mags))
        if mag_sum > 1e-12:
            centroid = float(np.sum(ac_freqs * ac_mags) / mag_sum)
            bandwidth = float(np.sqrt(np.sum(((ac_freqs - centroid) ** 2) * ac_mags) / mag_sum))
        else:
            bandwidth = 0.0

        features[f"{ch}_mean"] = mean_val
        features[f"{ch}_std"] = std_val
        features[f"{ch}_rms"] = rms_val
        features[f"{ch}_p2p"] = p2p_val
        features[f"{ch}_fft_peak_mag"] = peak_mag
        features[f"{ch}_fft_dom_freq"] = dom_freq
        features[f"{ch}_fft_mean_mag"] = mean_mag
        features[f"{ch}_fft_energy"] = spectral_energy
        features[f"{ch}_fft_bandwidth"] = bandwidth

    return features


def build_feature_table(
    df: pd.DataFrame,
    window_size: int = WINDOW_SIZE,
    stride: int = WINDOW_SIZE,
    fs: float = SAMPLING_RATE_HZ,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Segment signals into fixed-length windows per class without mixing labels."""
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}.")

    feature_rows: list[dict[str, float]] = []
    labels: list[int] = []

    # Group contiguous segments of identical class labels to prevent cross-class windows
    segment_ids = (df["class"] != df["class"].shift()).cumsum()

    for _, seg in df.groupby(segment_ids, sort=False):
        cls_label = int(seg["class"].iloc[0])
        values = seg[SENSOR_CHANNELS].to_numpy(dtype=np.float64)
        n_rows = values.shape[0]

        if n_rows < window_size:
            continue

        for start in range(0, n_rows - window_size + 1, stride):
            window = values[start : start + window_size]
            feature_rows.append(extract_window_features(window, SENSOR_CHANNELS, fs=fs))
            labels.append(cls_label)

    if not feature_rows:
        raise ValueError(
            f"No complete windows of size {window_size} could be formed from the dataset."
        )

    return pd.DataFrame(feature_rows), np.asarray(labels, dtype=int)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[int],
    output_path: Path,
) -> None:
    """Save a clean confusion matrix figure."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[f"C{c}" for c in classes])
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title("Decision Tree Confusion Matrix (Tyre Pressure Classes 0-8)")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    output_path: Path,
    top_k: int = 15,
) -> None:
    """Save a horizontal bar plot of the top-k most informative vibration features."""
    order = np.argsort(importances)[::-1][:top_k]
    top_names = [feature_names[i] for i in order][::-1]
    top_vals = importances[order][::-1]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top_names, top_vals, color="#2b6cb0")
    ax.set_xlabel("Gini Importance")
    ax.set_title(f"Top {min(top_k, len(top_names))} Decision Tree Features")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a 9-class Decision Tree tyre pressure classifier."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to labeled vibration CSV (columns: S1X..S4Z and class).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with a physics-inspired synthetic dataset for reproducibility testing.",
    )
    parser.add_argument(
        "--label-col",
        type=str,
        default="class",
        help="Name of the class label column in the input CSV (default: class).",
    )
    parser.add_argument(
        "--units",
        choices=["ms2", "g"],
        default="ms2",
        help="Units of acceleration in the input CSV ('g' converts to m/s^2).",
    )
    parser.add_argument(
        "--fs",
        type=float,
        default=SAMPLING_RATE_HZ,
        help="Sampling frequency in Hz (default: 10.0).",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=WINDOW_SIZE,
        help="Samples per analysis window (default: 64 -> 6.4 s at 10 Hz).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=WINDOW_SIZE,
        help="Step size between consecutive windows (default: 64, non-overlapping).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Optional maximum Decision Tree depth for compact rule interpretability.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Hold-out test fraction (default: 0.2).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of stratified cross-validation folds (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for saving plots and decision rules (default: results).",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("models/decision_tree_model.joblib"),
        help="Path to save the trained scikit-learn pipeline.",
    )
    parser.add_argument(
        "--export-demo-csv",
        type=Path,
        default=None,
        help="Optional path to save the generated synthetic demo CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.data is None and not args.demo:
        raise SystemExit("Provide --data <path/to/vibration.csv> or pass --demo.")

    if args.demo:
        print("[INFO] Running in --demo mode using synthetic 9-class vibration data.")
        raw_df = generate_synthetic_dataset(
            windows_per_class=40,
            window_size=args.window_size,
            fs=args.fs,
            seed=args.seed,
        )
        if args.export_demo_csv is not None:
            args.export_demo_csv.parent.mkdir(parents=True, exist_ok=True)
            raw_df.to_csv(args.export_demo_csv, index=False)
            print(f"[INFO] Exported synthetic demo CSV to {args.export_demo_csv}")
    else:
        raw_df = load_vibration_csv(args.data, label_col=args.label_col, units=args.units)

    X, y = build_feature_table(
        raw_df,
        window_size=args.window_size,
        stride=args.stride,
        fs=args.fs,
    )
    classes = sorted(np.unique(y).tolist())
    print(
        f"Extracted {len(X)} windows ({X.shape[1]} features) across {len(classes)} classes "
        f"(N={args.window_size}, fs={args.fs:.1f} Hz, T={args.window_size / args.fs:.2f} s)."
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                DecisionTreeClassifier(
                    criterion="gini",
                    max_depth=args.max_depth,
                    random_state=args.seed,
                ),
            ),
        ]
    )

    # Stratified k-fold cross-validation on training split
    _, class_counts = np.unique(y_train, return_counts=True)
    min_class_count = int(class_counts.min())
    n_splits = min(args.cv_folds, min_class_count)
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
        print(
            f"{n_splits}-Fold Stratified CV Accuracy: "
            f"{cv_scores.mean() * 100:.2f}% +/- {cv_scores.std() * 100:.2f}%"
        )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    print(f"\nHold-Out Test Accuracy: {test_acc * 100:.2f}%\n")
    target_names = [f"Class {c}" for c in classes]
    print(classification_report(y_test, y_pred, labels=classes, target_names=target_names, digits=4))

    # Save interpretable decision rules
    tree_clf: DecisionTreeClassifier = pipeline.named_steps["classifier"]
    rules_text = export_text(tree_clf, feature_names=list(X.columns), decimals=3)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rules_path = args.output_dir / "decision_tree_rules.txt"
    rules_path.write_text(rules_text, encoding="utf-8")

    # Save evaluation plots
    cm_path = args.output_dir / "confusion_matrix.png"
    fi_path = args.output_dir / "feature_importance.png"
    plot_confusion_matrix(y_test, y_pred, classes=classes, output_path=cm_path)
    plot_feature_importance(
        list(X.columns),
        tree_clf.feature_importances_,
        output_path=fi_path,
    )

    # Save serialized model artifact with metadata for dashboard deployment
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "feature_names": list(X.columns),
        "sensor_channels": SENSOR_CHANNELS,
        "sampling_rate_hz": args.fs,
        "window_size": args.window_size,
        "class_descriptions": CLASS_DESCRIPTIONS,
    }
    joblib.dump(artifact, args.model_out)

    print(f"Saved trained model artifact : {args.model_out}")
    print(f"Saved decision tree rules    : {rules_path}")
    print(f"Saved confusion matrix plot  : {cm_path}")
    print(f"Saved feature importance plot: {fi_path}")


if __name__ == "__main__":
    main()
