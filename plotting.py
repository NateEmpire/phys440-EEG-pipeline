#!/usr/bin/env python3
"""Plot diagnostic visualizations for generated synthetic EEG data (e.g., replicate 85)."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

DEFAULT_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4",
    "P3", "P4", "O1", "O2", "F7", "F8",
    "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz",
]

BANDS = [
    ("Delta", 0.5, 4.0, "#dceeff"),
    ("Theta", 4.0, 8.0, "#e2f5ea"),
    ("Alpha", 8.0, 13.0, "#fff4d6"),
    ("Beta", 13.0, 30.0, "#fde4ec"),
    ("Gamma", 30.0, 80.0, "#ede7f6"),
]


def load_replicate_data(replicate_dir: Path, fallback_fs: float):
    npy_path = replicate_dir / "synthetic_adhd_eeg.npy"
    if not npy_path.exists():
        raise FileNotFoundError(f"Could not find {npy_path}")

    synthetic_eeg = np.load(npy_path)
    if synthetic_eeg.ndim != 3:
        raise ValueError(
            f"Expected 3D array (windows, channels, samples), got shape {synthetic_eeg.shape}"
        )

    sampling_rate = fallback_fs
    channels = DEFAULT_CHANNELS

    config_path = replicate_dir / "experiment_config.json"
    if config_path.exists():
        with open(config_path, "r") as f:
            cfg = json.load(f)
        if "sampling_rate" in cfg and cfg["sampling_rate"]:
            sampling_rate = float(cfg["sampling_rate"])
        if "channels" in cfg and isinstance(cfg["channels"], list) and cfg["channels"]:
            channels = cfg["channels"]

    num_channels = synthetic_eeg.shape[1]
    if len(channels) != num_channels:
        channels = [f"Ch{i}" for i in range(num_channels)]

    return synthetic_eeg, sampling_rate, channels


def plot_waveforms(eeg: np.ndarray, fs: float, channels: list[str], out_path: Path, window_idx: int = 0):
    window_idx = min(max(window_idx, 0), len(eeg) - 1)
    n_show = min(6, eeg.shape[1])
    t = np.arange(eeg.shape[2]) / fs

    fig, axes = plt.subplots(n_show, 1, figsize=(11, 1.7 * n_show), sharex=True)
    if n_show == 1:
        axes = [axes]

    for i in range(n_show):
        axes[i].plot(t, eeg[window_idx, i], linewidth=0.9, color="#1f77b4")
        axes[i].set_ylabel(channels[i], rotation=0, labelpad=28, va="center")
        axes[i].grid(alpha=0.25)

    axes[0].set_title(f"Synthetic ADHD EEG — Window {window_idx} (First {n_show} Channels)")
    axes[-1].set_xlabel("Time (seconds)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_psd(eeg: np.ndarray, fs: float, out_path: Path):
    n_samples = eeg.shape[2]
    nperseg = min(n_samples, max(32, int(fs * 2)))

    # Average across windows and channels
    psd_list = []
    freqs = None
    for win in eeg:
        f, p = welch(win, fs=fs, nperseg=nperseg, axis=-1)
        freqs = f
        psd_list.append(p.mean(axis=0))

    mean_psd = np.mean(psd_list, axis=0)
    std_psd = np.std(psd_list, axis=0)

    nyquist = fs / 2.0
    mask = (freqs >= 0.5) & (freqs <= min(80.0, nyquist))
    f_plot = freqs[mask]
    p_mean = np.maximum(mean_psd[mask], 1e-12)
    p_low = np.maximum(mean_psd[mask] - std_psd[mask], 1e-12)
    p_high = np.maximum(mean_psd[mask] + std_psd[mask], 1e-12)

    fig, ax = plt.subplots(figsize=(10, 5))
    for label, f_lo, f_hi, color in BANDS:
        hi_clamped = min(f_hi, nyquist, float(f_plot.max()))
        lo_clamped = max(f_lo, float(f_plot.min()))
        if hi_clamped > lo_clamped:
            ax.axvspan(lo_clamped, hi_clamped, color=color, alpha=0.65, label=f"{label} ({f_lo}-{f_hi} Hz)")

    ax.plot(f_plot, p_mean, color="#111827", linewidth=1.6, label="Mean PSD")
    ax.fill_between(f_plot, p_low, p_high, color="#6b7280", alpha=0.25, label="±1 SD across windows")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power Spectral Density (log scale)")
    ax.set_title(f"Mean Power Spectrum Across {len(eeg)} Synthetic Windows")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_channel_spread(eeg: np.ndarray, channels: list[str], out_path: Path):
    # Per-window standard deviation for each channel -> shape (windows, channels)
    win_stds = eeg.std(axis=2)

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.boxplot(win_stds, tick_labels=channels, showfliers=False)
    ax.set_xlabel("EEG Channel")
    ax.set_ylabel("Within-Window Std Dev")
    ax.set_title(f"Synthetic EEG Amplitude Variability by Channel ({len(eeg)} Windows)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot generated synthetic EEG from a replicate folder.")
    parser.add_argument(
        "--replicate-dir",
        type=Path,
        default=Path("results/85"),
        help="Path to replicate folder (default: results/85)",
    )
    parser.add_argument(
        "--sampling-rate",
        type=float,
        default=256.0,
        help="Fallback sampling rate in Hz if not in experiment_config.json",
    )
    parser.add_argument(
        "--window-idx",
        type=int,
        default=0,
        help="Synthetic window index to plot in time-series view",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output folder for plots (default: <replicate-dir>/plots)",
    )
    args = parser.parse_args()

    out_dir = args.out_dir if args.out_dir is not None else args.replicate_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    eeg, fs, channels = load_replicate_data(args.replicate_dir, args.sampling_rate)
    print(f"Loaded {eeg.shape} from {args.replicate_dir / 'synthetic_adhd_eeg.npy'} (fs={fs} Hz)")

    plot_waveforms(eeg, fs, channels, out_dir / "synthetic_waveforms.png", args.window_idx)
    plot_psd(eeg, fs, out_dir / "synthetic_psd.png")
    plot_channel_spread(eeg, channels, out_dir / "synthetic_channel_stats.png")

    print(f"Saved plots to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
