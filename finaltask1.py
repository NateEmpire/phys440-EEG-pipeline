#!/usr/bin/env python3
"""
EEG ADHD Classification and Synthetic EEG Generation Pipeline.

Reads multi-channel EEG recordings from a CSV file, segments each
subject's recording into fixed-length windows, extracts time-domain and
spectral features, trains a hybrid 1D-CNN + dense feature classifier
(ADHDClassifier), evaluates on held-out test subjects, and trains a
Variational Autoencoder (EEGVAE) on ADHD training windows to generate
synthetic EEG signals.

Expected CSV Columns:
    EEG channel columns (e.g., Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2,
    F7, F8, T7, T8, P7, P8, Fz, Cz, Pz), "Class", and "ID".

Class Labels:
    Control = 0
    ADHD    = 1

Primary Outputs (saved under "<output>/<seed>/"):
    - adhd_classifier.pt
    - adhd_vae.pt
    - synthetic_adhd_eeg.npy
    - features.csv
    - feature_scaler.npz
    - test_predictions.csv
    - metrics_log.json / metrics_log.txt
    - experiment_config.json / experiment_config.txt
    - eeg_comparison.png
"""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from scipy.signal import find_peaks, welch

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# ------------------------------------------------------------------------------
# System and Dataset Configuration
# ------------------------------------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DEFAULT_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4",
    "P3", "P4", "O1", "O2", "F7", "F8",
    "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz",
]

LABEL_MAP = {
    "CONTROL": 0,
    "ADHD": 1,
}

print("PyTorch device:", DEVICE)


# ------------------------------------------------------------------------------
# Data Loading and Preprocessing
# ------------------------------------------------------------------------------

def load_csv_windows(filename, sampling_rate, window_seconds, channels):
    """
    Load EEG recordings from a CSV and segment them into fixed-length windows.

    Rows within each subject are preserved in their original order, and windows
    never cross subject boundaries. Trailing samples that do not fill a complete
    window are discarded.

    Args:
        filename (str or Path): Path to the input CSV file containing EEG channel
            columns along with "Class" and "ID".
        sampling_rate (float): Sampling frequency of the EEG recording in Hz.
        window_seconds (float): Duration of each non-overlapping window in seconds.
        channels (list[str]): Ordered list of EEG channel column names to extract.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]:
            - eeg (np.ndarray): Windowed EEG array of shape "(windows, channels, time_points)"
              with dtype "float32".
            - labels (np.ndarray): Binary class label array of shape "(windows,)" with dtype "int64"
              ("0" for CONTROL, "1" for ADHD).
            - subject_ids (np.ndarray): String array of shape "(windows,)" identifying the
              source subject ID for each window.
    """
    print("\nReading CSV:", filename)
    print("Selected channels:", channels)

    required_columns = channels + ["Class", "ID"]

    df = pd.read_csv(filename, usecols=lambda column: column in required_columns,)

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing CSV columns: {missing_columns}")

    text_labels = (df["Class"].astype(str).str.strip().str.upper())
    unknown_labels = sorted(set(text_labels.unique()) - set(LABEL_MAP))

    if unknown_labels:
        raise ValueError(f"Unexpected Class values: {unknown_labels}. " "Expected ADHD and Control.")

    df["label"] = text_labels.map(LABEL_MAP)

    if df["ID"].isna().any():
        raise ValueError("Some rows have a missing subject ID.")

    for channel in channels:
        df[channel] = pd.to_numeric(df[channel], errors="coerce")

    if df[channels].isna().any().any():
        raise ValueError("Some EEG values are missing or not valid/numeric")

    if not np.isfinite(df[channels].to_numpy(dtype=np.float32)).all():
        raise ValueError("EEG contains infinite or invalid values.")

    if sampling_rate <= 0 or window_seconds <= 0:
        raise ValueError("Sampling rate and window duration must be positive.")

    samples_per_window = int(round(sampling_rate * window_seconds))
    if samples_per_window < 64:
        raise ValueError("Window contains fewer than 64 samples." "Increase duration or chec sampling rate.")

    windows = []
    labels = []
    subject_ids = []

    subject_labels = {}

    for subject_id, group in df.groupby("ID", sort=False):
        subject_label_values = group["label"].unique()

        if len(subject_label_values) != 1:
            raise ValueError(f"Subject {subject_id} has inconsistent labels.")

        subject_label = int(subject_label_values[0])
        subject_labels[subject_id] = subject_label

        signal = group[channels].to_numpy(dtype=np.float32)

        number_samples = len(signal)

        number_windows = (number_samples // samples_per_window)

        if number_windows == 0:
            print(
                f"Warning: skipping subject {subject_id}; "
                "recording is shorter than one window (check window-seconds?)."
            )
            continue

        usable_samples = (number_windows * samples_per_window)

        signal = signal[:usable_samples]

        # Reshape to (windows, samples, channels), then transpose to (windows, channels, samples)
        signal = signal.reshape(number_windows, samples_per_window, len(channels))
        signal = np.transpose(signal, (0, 2, 1))

        for window in signal:
            windows.append(window)
            labels.append(subject_label)
            subject_ids.append(str(subject_id))

    if not windows:
        raise ValueError("No complete EEG windows were created.")

    eeg = np.stack(windows).astype(np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    subject_ids = np.asarray(subject_ids, dtype=str)

    print("\nDATA SUMMARY")
    print("------------")
    print("Subjects in CSV:", df["ID"].nunique())
    print("EEG channels:", len(channels))
    print("Sampling rate:", sampling_rate, "Hz")
    print("Window duration:", window_seconds, "seconds")
    print("Samples per window:", samples_per_window)
    print("EEG array shape:", eeg.shape)
    print("Control windows:", np.sum(labels == 0))
    print("ADHD windows:", np.sum(labels == 1))

    for subject_id in np.unique(subject_ids):
        subject_window_labels = np.unique(labels[subject_ids == subject_id])
        if len(subject_window_labels) != 1:
            raise ValueError(f"Inconsistent window labels for {subject_id}")

    return eeg, labels, subject_ids


def normalize_eeg(eeg):
    """
    Apply per-window, per-channel Z-score normalization along the time axis.

    Computes "z(t) = (x(t) - mean(x)) / max(std(x), 1e-8)" so neural network
    branches focus on waveform shape rather than absolute voltage scale.
    Does not mutate the input array.

    Args:
        eeg (np.ndarray): Raw EEG array of shape "(windows, channels, time_points)".

    Returns:
        np.ndarray: Z-score normalized EEG array of the same shape with dtype "float32".
    """
    means = eeg.mean(axis=2, keepdims=True)
    stds = eeg.std(axis=2, keepdims=True)

    stds = np.maximum(stds, 1e-8)

    return ((eeg - means) / stds).astype(np.float32)


# ------------------------------------------------------------------------------
# Feature Engineering
# ------------------------------------------------------------------------------

FEATURE_NAMES = [
    "mean",
    "std",
    "rms",
    "minimum",
    "maximum",
    "range",
    "median",
    "mean_absolute_slope",
    "slope_std",
    "maximum_positive_slope",
    "maximum_negative_slope",
    "zero_crossing_rate",
    "peak_count_per_second",
    "mean_peak_prominence",
    "mean_peak_distance_seconds",
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    "gamma_power",
    "delta_relative_power",
    "theta_relative_power",
    "alpha_relative_power",
    "beta_relative_power",
    "gamma_relative_power",
    "dominant_frequency",
    "spectral_entropy",
]


def extract_features(eeg, sampling_rate):
    """
    Extract 27 time-domain and spectral features per channel for each EEG window.

    Uses unnormalized EEG amplitudes to compute amplitude statistics, discrete
    first-difference slopes, zero-crossing rate, peak descriptors, Welch PSD
    absolute and relative band powers (Delta, Theta, Alpha, Beta, Gamma),
    dominant frequency, and normalized Shannon spectral entropy.

    Args:
        eeg (np.ndarray): Unnormalized EEG array of shape "(windows, channels, samples)".
        sampling_rate (float): Sampling frequency of the EEG signal in Hz.

    Returns:
        np.ndarray: Feature matrix of shape "(windows, channels * 27)" with dtype "float32".
    """
    nyquist = sampling_rate / 2

    bands = [
        ("delta", 0.5, 4.0),
        ("theta", 4.0, 8.0),
        ("alpha", 8.0, 13.0),
        ("beta", 13.0, 30.0),
        ("gamma", 30.0, min(80.0, nyquist)),
    ]

    all_rows = []

    for window in eeg:

        row = []

        for x in window:

            # Amplitude statistics
            mean = np.mean(x)
            std = np.std(x)
            rms = np.sqrt(np.mean(x ** 2))

            minimum = np.min(x)
            maximum = np.max(x)
            signal_range = maximum - minimum
            median = np.median(x)

            # First-difference slopes (amplitude per sample)
            slopes = np.diff(x)

            mean_abs_slope = np.mean(np.abs(slopes))
            slope_std = np.std(slopes)
            max_positive_slope = np.max(slopes)
            max_negative_slope = np.min(slopes)

            # Zero-crossing rate
            zero_crossings = np.sum(np.diff(np.signbit(x)))

            zero_crossing_rate = (zero_crossings / max(len(x) - 1, 1))

            # Peak detection
            peaks, properties = find_peaks(
                x, prominence=max(0.5 * std, 1e-12),
                distance=max(1, int(0.02 * sampling_rate),
                ),
            )

            duration_seconds = len(x) / sampling_rate
            peak_count_per_second = (len(peaks) / duration_seconds)

            if len(peaks) > 0:
                mean_peak_prominence = np.mean(properties["prominences"])
            else:
                mean_peak_prominence = 0.0

            if len(peaks) > 1:
                mean_peak_distance_seconds = (np.mean(np.diff(peaks)) / sampling_rate)
            else:
                mean_peak_distance_seconds = 0.0

            # Welch power spectral density and band power integration
            frequencies, psd = welch(x, fs=sampling_rate, nperseg=min(len(x), max(32, int(sampling_rate * 2))))

            band_powers = []

            for name, low, high in bands:

                mask = ((frequencies >= low) & (frequencies < high))

                if high > low and np.sum(mask) >= 2:
                    power = np.trapezoid(psd[mask], frequencies[mask])
                else:
                    power = 0.0

                band_powers.append(float(power))

            band_powers = np.asarray(band_powers, dtype=np.float64)
            total_power = np.sum(band_powers) + 1e-12
            relative_powers = band_powers / total_power

            # Dominant frequency and normalized Shannon spectral entropy
            valid = ((frequencies >= 0.5) & (frequencies <= min(80.0, nyquist)))

            f = frequencies[valid]
            p = psd[valid]

            if len(p) > 0 and np.sum(p) > 0:
                dominant_frequency = float(f[np.argmax(p)])
                probability = p / np.sum(p)
                spectral_entropy = -np.sum(probability * np.log(probability + 1e-12))
                spectral_entropy /= np.log(max(len(probability), 2))
            else:
                dominant_frequency = 0.0
                spectral_entropy = 0.0

            channel_features = [
                mean,
                std,
                rms,
                minimum,
                maximum,
                signal_range,
                median,
                mean_abs_slope,
                slope_std,
                max_positive_slope,
                max_negative_slope,
                zero_crossing_rate,
                peak_count_per_second,
                mean_peak_prominence,
                mean_peak_distance_seconds,
                *band_powers.tolist(),
                *relative_powers.tolist(),
                dominant_frequency,
                spectral_entropy,
            ]

            row.extend(channel_features)

        all_rows.append(row)

    return np.asarray(all_rows, dtype=np.float32)


# ------------------------------------------------------------------------------
# Subject-Level Data Splitting
# ------------------------------------------------------------------------------

def split_by_subject(labels, subject_ids, seed):
    """
    Partition window indices into disjoint train, validation, and test sets by subject.

    Targets an approximate 60% / 20% / 20% split (train / validation / test)
    using `GroupShuffleSplit` so no subject appears in more than one split,
    and ensures each split contains both classes.

    Args:
        labels (np.ndarray): Binary class labels of shape "(windows,)".
        subject_ids (np.ndarray): Subject identifiers of shape "(windows,)".
        seed (int): Random seed used for reproducible subject-level splitting.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]:
            - train_idx (np.ndarray): Window indices for the training set.
            - val_idx (np.ndarray): Window indices for the validation set.
            - test_idx (np.ndarray): Window indices for the held-out test set.
    """
    subject_table = {}

    for subject, label in zip(subject_ids, labels):

        if subject in subject_table:
            if subject_table[subject] != int(label):
                raise ValueError(f"Subject {subject} has multiple labels.")
        else:
            subject_table[subject] = int(label)

    if len(subject_table) < 10:
        raise ValueError("Very few independent subjects are available.")

    test_splitter = GroupShuffleSplit(n_splits=300, test_size=0.20, random_state=seed)
    selected = None
    dummy_x = np.zeros(len(labels))

    for trainval_idx, test_idx in test_splitter.split(dummy_x, labels, groups=subject_ids):
        if (len(np.unique(labels[trainval_idx])) == 2 and len(np.unique(labels[test_idx])) == 2):
            selected = (trainval_idx, test_idx)
            break

    if selected is None:
        raise ValueError("Unable to create a test group containing both classes")

    trainval_idx, test_idx = selected

    validation_splitter = GroupShuffleSplit(
        n_splits=300,
        test_size=0.25,
        random_state=seed + 1,
    )

    selected = None

    for train_idx_local, val_idx_local in (
        validation_splitter.split(
            dummy_x[trainval_idx],
            labels[trainval_idx],
            groups=subject_ids[trainval_idx],
        )
    ):

        train_idx = trainval_idx[train_idx_local]
        val_idx = trainval_idx[val_idx_local]

        if (
            len(np.unique(labels[train_idx])) == 2
            and len(np.unique(labels[val_idx])) == 2
        ):
            selected = (train_idx, val_idx, test_idx)
            break

    if selected is None:
        raise ValueError("Unable to create proper groups with both classes, check number in each")

    train_idx, val_idx, test_idx = selected

    train_subjects = set(subject_ids[train_idx])
    val_subjects = set(subject_ids[val_idx])
    test_subjects = set(subject_ids[test_idx])

    assert train_subjects.isdisjoint(val_subjects)
    assert train_subjects.isdisjoint(test_subjects)
    assert val_subjects.isdisjoint(test_subjects)

    print("\nSUBJECT SPLIT")
    print("-------------")

    for name, indices in [
        ("Training", train_idx),
        ("Validation", val_idx),
        ("Test", test_idx),
    ]:

        print(
            f"{name}: {len(indices)} windows, "
            f"{len(np.unique(subject_ids[indices]))} subjects, "
            f"{np.sum(labels[indices] == 0)} control windows, "
            f"{np.sum(labels[indices] == 1)} ADHD windows"
        )

    return train_idx, val_idx, test_idx


# ------------------------------------------------------------------------------
# PyTorch Dataset
# ------------------------------------------------------------------------------

class EEGDataset(Dataset):
    """
    PyTorch Dataset wrapping normalized EEG windows, engineered features, and labels.
    """

    def __init__(self, eeg, features, labels):
        """
        Convert numpy arrays to `float32` PyTorch tensors.

        Args:
            eeg (np.ndarray): Normalized EEG windows of shape "(windows, channels, time_points)".
            features (np.ndarray): Scaled feature matrix of shape "(windows, num_features)".
            labels (np.ndarray): Binary class labels of shape "(windows,)".
        """
        self.eeg = torch.tensor(eeg, dtype=torch.float32)
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        """
        Return the total number of windows in the dataset.

        Returns:
            int: Number of samples.
        """
        return len(self.labels)

    def __getitem__(self, index):
        """
        Retrieve a single window's EEG tensor, feature vector, and label.

        Args:
            index (int): Sample index.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                "(eeg_window, feature_vector, label)".
        """
        return (self.eeg[index], self.features[index], self.labels[index])


# ------------------------------------------------------------------------------
# Classification Models (1D CNN and Hybrid Classifier)
# ------------------------------------------------------------------------------

class EEGCNN(nn.Module):
    """
    Three-stage 1D Convolutional Neural Network encoder for multi-channel EEG windows.

    Extracts hierarchical temporal-spatial representations using "Conv1d",
    "BatchNorm1d", "ReLU", and "MaxPool1d", followed by global average pooling.
    """

    def __init__(self, channels):
        """
        Initialize the 1D CNN layers.

        Args:
            channels (int): Number of input EEG channels.
        """
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv1d(
                channels, 32,
                kernel_size=7, padding=3,
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=7, padding=3,),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=7, padding=3,),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, eeg):
        """
        Encode a batch of EEG windows into 128-dimensional embeddings.

        Args:
            eeg (torch.Tensor): Input tensor of shape "(batch, channels, time_points)".

        Returns:
            torch.Tensor: Embedding tensor of shape "(batch, 128)".
        """
o
        x = self.network(eeg)
        return x.squeeze(-1)


class ADHDClassifier(nn.Module):
    """
    Hybrid ADHD classifier fusing raw EEG CNN embeddings with engineered features.

    Concatenates the 128-dimensional output from "EEGCNN" with a 64-dimensional
    representation from a dense feature network into a 192-dimensional vector,
    then outputs a single raw classification logit per window.
    """

    def __init__(self, channels, number_features):
        """
        Initialize the CNN branch, tabular feature branch, and fusion head.

        Args:
            channels (int): Number of input EEG channels.
            number_features (int): Length of the flattened engineered feature vector per window.
        """
        super().__init__()

        self.cnn = EEGCNN(channels)

        self.feature_network = nn.Sequential(
            nn.Linear(number_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(192, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, eeg, features):
        """
        Perform a forward pass producing raw binary classification logits.

        Args:
            eeg (torch.Tensor): Normalized EEG tensor of shape "(batch, channels, time_points)".
            features (torch.Tensor): Scaled feature tensor of shape "(batch, number_features)".

        Returns:
            torch.Tensor: Raw logits of shape "(batch,)".
        """
        raw_representation = self.cnn(eeg)
        feature_representation = (self.feature_network(features))
        combined = torch.cat([raw_representation, feature_representation], dim=1)

        return self.classifier(combined).squeeze(1)


# ------------------------------------------------------------------------------
# Training and Evaluation Routines
# ------------------------------------------------------------------------------

def run_epoch(
    model,
    loader,
    loss_function,
    optimizer=None,
):
    """
    Execute one full pass (epoch) over a DataLoader for training or validation.

    Updates model parameters when "optimizer" is provided; otherwise evaluates
    without gradient computation.

    Args:
        model (nn.Module): PyTorch classifier model.
        loader (DataLoader): DataLoader giving "(eeg, features, labels)" batches.
        loss_function (callable): Loss criterion ("nn.BCEWithLogitsLoss()").
        optimizer (torch.optim.Optimizer, optional): Optimizer for parameter updates.
            If "None", runs in evaluation mode with gradients disabled.

    Returns:
        float: Mean sample-weighted loss across the epoch.
    """
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_examples = 0

    for eeg, features, labels in loader:

        eeg = eeg.to(DEVICE)
        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            logits = model(eeg, features)

            loss = loss_function(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = len(labels)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


def train_classifier(model, train_loader, validation_loader, epochs):
    """
    Train "ADHDClassifier" with binary cross-entropy loss and validation checkpointing.

    Uses "BCEWithLogitsLoss" and "AdamW" ("lr=1e-3", "weight_decay=1e-4"), restoring
    the model state achieving the lowest validation loss.

    Args:
        model (nn.Module): Model instance moved to `DEVICE`.
        train_loader (DataLoader): DataLoader for training windows.
        validation_loader (DataLoader): DataLoader for validation windows.
        epochs (int): Maximum number of training epochs.

    Returns:
        tuple[nn.Module, int, float]:
            - model (nn.Module): Model restored to the best validation checkpoint.
            - best_epoch (int): 1-indexed epoch number with lowest validation loss.
            - best_validation_loss (float): Lowest validation loss observed.
    """
    loss_function = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_validation_loss = float("inf")
    best_state = None
    best_epoch = 0

    for epoch in range(epochs):

        train_loss = run_epoch(model, train_loader, loss_function, optimizer)

        validation_loss = run_epoch(model, validation_loader, loss_function)

        print(
            f"Classifier epoch {epoch + 1:03d} | "
            f"train={train_loss:.5f} | "
            f"validation={validation_loss:.5f}"
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_epoch, best_validation_loss


def evaluate_classifier(model, loader, output_directory, channels, best_epoch, best_val_loss, seed):
    """
    Evaluate the trained classifier on held-out test subjects and export metrics.

    Converts logits to probabilities via sigmoid, thresholds at 0.50, computes
    classification metrics and the confusion matrix, and writes
    "metrics_log.json", "metrics_log.txt", and "test_predictions.csv".

    Args:
        model (nn.Module): Trained classifier model.
        loader (DataLoader): DataLoader for held-out test windows.
        output_directory (Path): Directory where logs and predictions are saved.
        channels (list[str]): List of EEG channel names used by the model.
        best_epoch (int): Epoch number of the restored best checkpoint.
        best_val_loss (float): Validation loss of the restored best checkpoint.
        seed (int): Random seed used for the experiment.

    Returns:
        None
    """
    model.eval()

    all_probabilities = []
    all_labels = []

    with torch.no_grad():

        for eeg, features, labels in loader:

            logits = model(eeg.to(DEVICE), features.to(DEVICE),)
            probabilities = torch.sigmoid(logits)
            all_probabilities.extend(probabilities.cpu().numpy())
            all_labels.extend(labels.numpy())

    probabilities = np.asarray(all_probabilities)
    labels = np.asarray(all_labels, dtype=int)
    predictions = (probabilities >= 0.5).astype(int)

    acc = float(accuracy_score(labels, predictions))
    bal_acc = float(balanced_accuracy_score(labels, predictions))
    prec = float(precision_score(labels, predictions, zero_division=0))
    rec = float(recall_score(labels, predictions, zero_division=0))
    f1 = float(f1_score(labels, predictions, zero_division=0))

    if len(np.unique(labels)) == 2:
        roc_auc = float(roc_auc_score(labels, probabilities))
    else:
        roc_auc = None

    cm = confusion_matrix(labels, predictions, labels=[0, 1])

    print("METRIC RESULTS")
    print("Accuracy:", acc)
    print("Balanced accuracy:", bal_acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1:", f1)
    print("ROC-AUC", roc_auc if roc_auc is not None else "only one class")
    print("\nConfusion matrix (true rows, predicted columns):")
    print(cm)

    metrics_summary = {
        "seed": seed,
        "channels": channels,
        "num_channels": len(channels),
        "best_epoch": best_epoch,
        "best_validation_loss": float(best_val_loss),
        "test_windows": int(len(labels)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "Precision": prec,
        "Recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "TN": int(cm[0, 0]),
            "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]),
            "TP": int(cm[1, 1]),
        },
    }
    with open(output_directory / "metrics_log.json", "w") as jf:
        json.dump(metrics_summary, jf, indent=4)

    with open(output_directory / "metrics_log.txt", "w") as tf:
        tf.write("METRICS_SUMMARY")
        tf.write("=" * 30 + "\n")
        tf.write(f"Seed: {seed}\n")
        tf.write(f"Channels: ({len(channels)}: {'.'.join(channels)}\n")
        tf.write(f"Best epoch: {best_epoch}\n")
        tf.write(f"Best Val Loss: {best_val_loss:.6f}\n")
        tf.write(f"Test windows: {len(labels)}\n")
        tf.write("=" * 30 + "\n")
        tf.write(f"Accuracy: {acc:.6f}\n")
        tf.write(f"Balanced Accuracy: {bal_acc:.6f}\n")
        tf.write(f"Precision: {prec:.6f}\n")
        tf.write(f"Recall: {rec:.6f}\n")
        tf.write(f"F1 Score: {f1:.6f}\n")
        tf.write(f"ROC-AUC: {roc_auc:.6f}\n" if roc_auc is not None else "ROC-AUC")
        tf.write("=" * 30 + "\n")
        tf.write("Confusion Matrix (rows=True[0,1], columns=prediction[0,1]:\n")
        tf.write(f" TN={cm[0,0]} FP={cm[0,1]}\n")
        tf.write(f" FN={cm[1,0]} TP={cm[1,1]}\n")

    with open(output_directory / "test_predictions.csv", "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["true_label", "predicted_label", "ADHD_score",])

        for truth, prediction, score in zip(labels, predictions, probabilities):
            writer.writerow([int(truth), int(prediction), float(score)])


# ------------------------------------------------------------------------------
# Variational Autoencoder (Synthetic EEG Generation)
# ------------------------------------------------------------------------------

class EEGVAE(nn.Module):
    """
    1D Convolutional Variational Autoencoder for generating synthetic ADHD EEG windows.

    Compresses multi-channel EEG time series into a Gaussian latent distribution
    (mean and log variance), samples latent vectors via reparameterization, and
    reconstructs waveforms using transposed 1D convolutions.
    """

    def __init__(
        self,
        channels,
        time_points,
        latent_size=32,
    ):
        """
        Initialize the VAE encoder, latent projections, and decoder.

        Args:
            channels (int): Number of input/output EEG channels.
            time_points (int): Number of time samples per window.
            latent_size (int, optional): Dimensionality of the latent space. Defaults to 32.
        """
        super().__init__()

        self.channels = channels
        self.time_points = time_points
        self.latent_size = latent_size

        self.encoder = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),

            nn.Conv1d(32, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),

            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, channels, time_points)
            encoded = self.encoder(dummy)

        self.encoded_shape = tuple(encoded.shape[1:])
        flattened_size = encoded[0].numel()

        self.mean_layer = nn.Linear(flattened_size, latent_size)

        self.log_variance_layer = nn.Linear(flattened_size, latent_size)

        self.decoder_input = nn.Linear(latent_size, flattened_size)

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=7, stride=2, padding=3, output_padding=1),
            nn.ReLU(),

            nn.ConvTranspose1d(64, 32, kernel_size=7, stride=2, padding=3, output_padding=1),
            nn.ReLU(),

            nn.ConvTranspose1d(32, channels, kernel_size=7, stride=2, padding=3, output_padding=1),
        )

    def encode(self, x):
        """
        Encode an EEG batch into latent Gaussian mean and log-variance vectors.

        Args:
            x (torch.Tensor): Input EEG tensor of shape `(batch, channels, time_points)`.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                `(mean, log_variance)` each of shape `(batch, latent_size)`.
        """
        x = self.encoder(x).flatten(start_dim=1)

        mean = self.mean_layer(x)
        log_variance = self.log_variance_layer(x)

        return mean, log_variance

    def reparameterize(self, mean, log_variance):
        """
        Sample a latent vector using the reparameterization trick.

        Args:
            mean (torch.Tensor): Latent mean tensor of shape `(batch, latent_size)`.
            log_variance (torch.Tensor): Latent log-variance tensor of shape `(batch, latent_size)`.

        Returns:
            torch.Tensor: Sampled latent vectors of shape `(batch, latent_size)`.
        """
        standard_deviation = torch.exp(0.5 * log_variance)

        random_noise = torch.randn_like(standard_deviation)

        return mean + standard_deviation * random_noise

    def decode(self, z):
        """
        Decode latent vectors back into reconstructed EEG waveforms.

        Args:
            z (torch.Tensor): Latent vector batch of shape `(batch, latent_size)`.

        Returns:
            torch.Tensor: Reconstructed EEG tensor of shape `(batch, channels, time_points)`.
        """
        x = self.decoder_input(z)

        x = x.reshape(-1, *self.encoded_shape)

        x = self.decoder(x)

        return x[:, :, :self.time_points]

    def forward(self, x):
        """
        Run a full encode-reparameterize-decode pass through the VAE.

        Args:
            x (torch.Tensor): Input EEG tensor of shape `(batch, channels, time_points)`.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                `(reconstructed, mean, log_variance)`.
        """
        mean, log_variance = self.encode(x)

        z = self.reparameterize(mean, log_variance)

        reconstructed = self.decode(z)

        return reconstructed, mean, log_variance


def vae_loss(original, reconstructed, mean, log_variance):
    """
    Compute the beta-VAE objective combining MSE reconstruction loss and KL divergence.

    Computes `total_loss = reconstruction_loss + beta * kl_divergence` with `beta = 0.001`.

    Args:
        original (torch.Tensor): Input EEG batch of shape `(batch, channels, time_points)`.
        reconstructed (torch.Tensor): Reconstructed EEG batch of the same shape.
        mean (torch.Tensor): Latent mean tensor of shape `(batch, latent_size)`.
        log_variance (torch.Tensor): Latent log-variance tensor of shape `(batch, latent_size)`.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            `(total_loss, reconstruction_loss, kl_divergence)`.
    """
    reconstruction_loss = nn.functional.mse_loss(reconstructed, original, reduction="mean")

    kl_divergence = -0.5 * torch.mean(1 + log_variance - mean.pow(2) - log_variance.exp())

    beta = 0.001

    total_loss = (reconstruction_loss + beta * kl_divergence)

    return total_loss, reconstruction_loss, kl_divergence


def train_vae(adhd_eeg, epochs, batch_size, latent_size):
    """
    Train "EEGVAE" exclusively on normalized ADHD training windows.

    Args:
        adhd_eeg (np.ndarray): Normalized ADHD EEG windows of shape "(windows, channels, samples)".
        epochs (int): Number of training epochs.
        batch_size (int): Mini-batch size for the DataLoader.
        latent_size (int): Dimensionality of the VAE latent space.

    Returns:
        EEGVAE: Trained VAE model on "DEVICE".
    """
    if len(adhd_eeg) < 2:
        raise ValueError("Too few ADHD training windows to train the VAE.")

    dataset = torch.utils.data.TensorDataset(torch.tensor(adhd_eeg, dtype=torch.float32))

    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True)

    model = EEGVAE(channels=adhd_eeg.shape[1], time_points=adhd_eeg.shape[2], latent_size=latent_size,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    for epoch in range(epochs):

        model.train()
        total_loss = 0.0

        for (batch,) in loader:

            batch = batch.to(DEVICE)

            optimizer.zero_grad()

            reconstructed, mean, log_variance = model(batch)
            loss, _, _ = vae_loss(batch, reconstructed, mean, log_variance)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"VAE epoch {epoch + 1:03d} | " f"loss={total_loss / len(loader):.5f}")

    return model


def generate_synthetic_eeg(model, number_generated):
    """
    Sample standard normal latent vectors and decode them into synthetic EEG windows.

    Args:
        model (EEGVAE): Trained VAE model.
        number_generated (int): Number of synthetic EEG windows to generate.

    Returns:
        np.ndarray: Generated EEG array of shape "(number_generated, channels, time_points)"
            with dtype "float32".
    """
    model.eval()

    with torch.no_grad():

        latent_vectors = torch.randn(number_generated, model.latent_size, device=DEVICE)

        generated = model.decode(latent_vectors)

    return generated.cpu().numpy().astype(np.float32)


# ------------------------------------------------------------------------------
# Output Saving and Visualization
# ------------------------------------------------------------------------------

def save_feature_table(features, labels, subject_ids, filename, channels):
    """
    Export extracted per-window features, labels, and subject IDs to a CSV file.

    Args:
        features (np.ndarray): Feature matrix of shape "(windows, channels * 27)".
        labels (np.ndarray): Binary class labels of shape "(windows,)".
        subject_ids (np.ndarray): Subject identifiers of shape "(windows,)".
        filename (str or Path): Destination CSV file path.
        channels (list[str]): Ordered list of EEG channel names.

    Returns:
        None
    """
    names = [
        f"channel_{channel}_{feature}"
        for channel in channels
        for feature in FEATURE_NAMES
    ]

    with open(filename, "w", newline="") as file:

        writer = csv.writer(file)
        writer.writerow(["subject_id", "label", *names,])

        for subject, label, row in zip(subject_ids, labels, features):
            writer.writerow([subject, int(label), *row.tolist()])


def plot_eeg_comparison(real_eeg, synthetic_eeg, sampling_rate, first_channel_name, filename):
    """
    Plot and save a waveform comparison between one real and one synthetic EEG window.

    Displays the first channel (`index 0`) of the first window from both arrays
    in normalized amplitude units.

    Args:
        real_eeg (np.ndarray): Normalized real ADHD training EEG of shape "(windows, channels, samples)".
        synthetic_eeg (np.ndarray): Synthetic EEG from the VAE of shape "(windows, channels, samples)".
        sampling_rate (float): Sampling frequency in Hz for constructing the time axis.
        first_channel_name (str): Name of the first EEG channel.
        filename (str or Path): Output image file path (e.g., PNG).

    Returns:
        None
    """
    real = real_eeg[0, 0]
    synthetic = synthetic_eeg[0, 0]

    time_real = np.arange(len(real)) / sampling_rate
    time_synthetic = np.arange(len(synthetic)) / sampling_rate

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))

    axes[0].plot(time_real, real)
    axes[0].set_title("Real ADHD training EEG (normalized)")
    axes[0].set_ylabel("Normalized amplitude")

    axes[1].plot(time_synthetic, synthetic)
    axes[1].set_title("Synthetic EEG generated by the VAE")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Normalized amplitude")

    fig.tight_layout()
    fig.savefig(filename, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------------------
# Main Pipeline
# ------------------------------------------------------------------------------

def main():
    """
    Parse CLI arguments and execute the full EEG classification and VAE generation pipeline.

    Steps:
        1. Parse and validate command-line arguments and save experiment config.
        2. Load and window raw CSV recordings ("load_csv_windows").
        3. Split indices by subject into train/val/test ("split_by_subject").
        4. Z-score normalize waveforms ("normalize_eeg").
        5. Extract and save engineered features ("extract_features", "save_feature_table").
        6. Fit "StandardScaler" on training features only and build PyTorch DataLoaders.
        7. Train "ADHDClassifier" and evaluate once on held-out test subjects.
        8. Train "EEGVAE" on ADHD training windows, generate synthetic EEG, and save plots.

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Classify EEG and generate synthetic EEG.")

    parser.add_argument("--csv", default="adhdata.csv", help="Input CSV file",)

    parser.add_argument("--sampling-rate", type=float, required=True, help="Actual EEG sampling rate in Hz")

    parser.add_argument("--window-seconds", type=float, default=10.0, help="Duration of each EEG window")

    parser.add_argument("--epochs", type=int, default=30)

    parser.add_argument("--vae-epochs", type=int, default=50)

    parser.add_argument("--batch-size", type=int, default=16)

    parser.add_argument("--number-generated", type=int, default=100)

    parser.add_argument("--latent-size", type=int, default=32)

    parser.add_argument("--seed", type=int, required=True)

    parser.add_argument("--output", default="results")

    parser.add_argument("--channels", nargs="+", default=DEFAULT_CHANNELS, help="Space separated list of EEG channels to include ex: --channels Fp1 Fp2 F3...")

    args = parser.parse_args()

    channels = list(dict.fromkeys(args.channels))
    if not channels:
        raise ValueError("At least one EEG channel must be provied")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive.")

    if args.epochs < 1 or args.vae_epochs < 1:
        raise ValueError("Epoch counts must be positive.")

    if args.batch_size < 1 or args.number_generated < 1:
        raise ValueError("Batch size and generated count must be positive.")

    output_directory = Path(args.output) / str(args.seed)
    output_directory.mkdir(parents=True, exist_ok=True)

    configs_data = vars(args).copy()
    configs_data["channels"] = channels
    with open(output_directory / "experiment_config.json", "w") as jf:
        json.dump(configs_data, jf, indent=4)

    args_file_path = output_directory / "experiment_config.txt"
    with open(args_file_path, "w") as f:
        f.write(f"Seed: {args.seed}\n")
        f.write("-" * 30 + "\n")
        for arg, value in sorted(vars(args).items()):
            f.write(f"{arg}: {value}\n")
    print(f"Saved experiment configuration to {args_file_path}")

    # Load CSV and segment into windows
    eeg_original, labels, subject_ids = load_csv_windows(
        args.csv,
        args.sampling_rate,
        args.window_seconds,
        channels,
    )

    # Split by subject before fitting any scaler or model
    train_idx, val_idx, test_idx = split_by_subject(labels, subject_ids, args.seed)

    # Raw-waveform Z-score normalization
    eeg = normalize_eeg(eeg_original)

    # Extract and save engineered features
    print("\nExtracting EEG features...")

    features = extract_features(eeg_original, args.sampling_rate)

    save_feature_table(
        features,
        labels,
        subject_ids,
        output_directory / "features.csv",
        channels,
    )

    # Fit feature scaler on training data only
    scaler = StandardScaler()

    train_features = scaler.fit_transform(features[train_idx]).astype(np.float32)

    val_features = scaler.transform(features[val_idx]).astype(np.float32)

    test_features = scaler.transform(features[test_idx]).astype(np.float32)

    np.savez(
        output_directory / "feature_scaler.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
    )

    # Build PyTorch datasets and DataLoaders
    train_dataset = EEGDataset(eeg[train_idx], train_features, labels[train_idx])
    val_dataset = EEGDataset(eeg[val_idx], val_features, labels[val_idx])
    test_dataset = EEGDataset(eeg[test_idx], test_features, labels[test_idx])

    train_loader = DataLoader(train_dataset, batch_size=min(args.batch_size, len(train_dataset)), shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Train combined CNN + feature classifier
    model = ADHDClassifier(
        channels=eeg.shape[1],
        number_features=train_features.shape[1],
    ).to(DEVICE)

    print("\nTraining ADHD classifier...")
    model, best_epoch, best_val_loss = train_classifier(model, train_loader, val_loader, args.epochs)

    torch.save(model.state_dict(), output_directory / "adhd_classifier.pt")

    # Evaluate once on held-out test subjects
    evaluate_classifier(
        model,
        test_loader,
        output_directory,
        channels,
        best_epoch,
        best_val_loss,
        args.seed,
    )

    # Select ADHD windows belonging to training subjects for the VAE
    adhd_train_idx = train_idx[labels[train_idx] == 1]
    adhd_train_eeg = eeg[adhd_train_idx]

    print("\nADHD training windows for generator:", len(adhd_train_eeg))
    print("Independent ADHD training subjects:", len(np.unique(subject_ids[adhd_train_idx])))

    # Train VAE and generate synthetic signals
    print("\nTraining EEG VAE...")
    vae = train_vae(adhd_train_eeg, args.vae_epochs, args.batch_size, args.latent_size)
    torch.save(vae.state_dict(), output_directory / "adhd_vae.pt")

    print("\nGenerating synthetic EEG...")
    synthetic_eeg = generate_synthetic_eeg(vae, args.number_generated)

    np.save(output_directory / "synthetic_adhd_eeg.npy", synthetic_eeg)

    # Plot real vs. synthetic waveform comparison
    plot_eeg_comparison(
        adhd_train_eeg,
        synthetic_eeg,
        args.sampling_rate,
        channels[0],
        output_directory / "eeg_comparison.png",
    )

    print("\nPIPELINE COMPLETE")
    print("-----------------")
    print("Results directory:", output_directory.resolve())
    print("Classifier: adhd_classifier.pt")
    print("Metrics log: metrics_log.txt / metrics_log.json")
    print("Generator: adhd_vae.pt")
    print("Synthetic EEG: synthetic_adhd_eeg.npy")
    print("Features: features.csv")
    print("Predictions: test_predictions.csv")
    print("Plot: eeg_comparison.png")


if __name__ == "__main__":
    main()

