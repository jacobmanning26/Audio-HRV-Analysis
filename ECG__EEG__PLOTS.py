#!/usr/bin/env python
# coding: utf-8

import os
import re
import glob
import datetime
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import signal
from scipy.signal import butter, filtfilt, iirnotch, welch, find_peaks
from scipy.interpolate import interp1d

# Use np.trapezoid or scipy.integrate.trapezoid for trapezoidal integration
try:
    from scipy.integrate import trapezoid
except ImportError:
    try:
        trapezoid = np.trapezoid
    except AttributeError:
        trapezoid = np.trapz

# ==============================================================================
# CLI COMMAND PARSING & ARGUMENTS
# ==============================================================================

parser = argparse.ArgumentParser(description="Attys Biosignal Batch Processing")
parser.add_argument(
    "command",
    choices=["export", "analyse"],
    help="Choose whether to export graphs or analyse recordings"
)
parser.add_argument(
    "--dir", "-d",
    default="/home/jacob-manning/attys_data/Attys Recordings",
    help="Path to single participant folder OR main folder containing participant subfolders"
)
parser.add_argument(
    "--subject", "-s",
    default=None,
    help="Override participant name (optional)"
)

args = parser.parse_args()
export_graphs = (args.command == "export")
input_path = args.dir
output_folder = "/home/jacob-manning/attys_data/exported graphs"
t_start = 20
t_end = 40
fs = 250  # Sampling rate in Hz

STATE_NAMES = [
    ("1_eyes_open",   ["open", "eyes_open", "eyesopen"]),
    ("2_eyes_closed", ["close", "closed", "eyes_closed", "eyesclosed"]),
    ("3_20min_state", ["20min", "20_min", "20-min", "twenty", "mid", "biofeedback"]),
    ("4_ending_state", ["end", "ending", "post", "final"])
]

# ==============================================================================
# DETECT PARTICIPANT FOLDERS
# ==============================================================================

if os.path.exists(input_path):
    subfolders = [
        os.path.join(input_path, d) for d in os.listdir(input_path)
        if os.path.isdir(os.path.join(input_path, d)) and not d.startswith('.')
    ]
    if subfolders:
        participant_folders = sorted(subfolders)
    else:
        participant_folders = [input_path]
else:
    print(f"Error: Path '{input_path}' does not exist.")
    exit(1)

print(f"==================================================")
print(f" Found {len(participant_folders)} participant folder(s) to process")
print(f"==================================================")

# ==============================================================================
# SIGNAL PROCESSING & HRV HELPERS
# ==============================================================================

def filter_eeg(data, fs=250):
    """Applies a 50 Hz Notch filter + 0.5-30 Hz Bandpass filter to EEG data."""
    b_notch, a_notch = iirnotch(w0=50.0, Q=30.0, fs=fs)
    data_notch = filtfilt(b_notch, a_notch, data)
    b_band, a_band = butter(N=2, Wn=[0.5, 30.0], btype='bandpass', fs=fs)
    data_filtered = filtfilt(b_band, a_band, data_notch)
    return data_filtered


def compute_hrv_analysis(ecg_mv, time, fs=250):
    """
    Detects R-peaks, calculates RR intervals, cleans physiological artifacts,
    and computes Time-Domain, Non-Linear (Poincaré), and Frequency-Domain HRV metrics.
    """
    # 1. Bandpass filter 5-15 Hz for QRS complex isolation
    b, a = butter(N=2, Wn=[5.0, 15.0], btype='bandpass', fs=fs)
    ecg_filt = filtfilt(b, a, ecg_mv)

    # 2. Derivative + Squaring + Moving Average Integration (Pan-Tompkins approach)
    ecg_diff = np.diff(ecg_filt, prepend=ecg_filt[0])
    ecg_sq = ecg_diff ** 2
    win_len = int(0.12 * fs)
    integrated = np.convolve(ecg_sq, np.ones(win_len) / win_len, mode='same')

    # 3. Detect candidate R-peaks
    min_dist = int(0.35 * fs)  # Min ~350ms (~170 BPM max)
    height_thresh = np.percentile(integrated, 60)
    initial_peaks, _ = find_peaks(integrated, distance=min_dist, height=height_thresh)

    # 4. Refine peaks to exact local maximum in ecg_mv
    refined_peaks = []
    search_win = int(0.08 * fs)
    ecg_arr = ecg_mv.values if hasattr(ecg_mv, 'values') else ecg_mv
    for p in initial_peaks:
        start_idx = max(0, p - search_win)
        end_idx = min(len(ecg_arr), p + search_win)
        actual_peak = start_idx + np.argmax(ecg_arr[start_idx:end_idx])
        if len(refined_peaks) == 0 or (actual_peak - refined_peaks[-1]) >= min_dist:
            refined_peaks.append(actual_peak)

    refined_peaks = np.array(refined_peaks)
    if len(refined_peaks) < 3:
        return None

    time_arr = time.values if hasattr(time, 'values') else time
    r_times = time_arr[refined_peaks]
    rr_ms = np.diff(r_times) * 1000.0
    rr_t = (r_times[1:] + r_times[:-1]) / 2.0

    # Clean physiological RR intervals (300ms - 1500ms)
    valid_mask = (rr_ms >= 300.0) & (rr_ms <= 1500.0)
    rr_ms_clean = rr_ms[valid_mask]
    rr_t_clean = rr_t[valid_mask]

    if len(rr_ms_clean) < 3:
        return None

    hr_clean = 60000.0 / rr_ms_clean

    # Time-domain metrics
    mean_hr = float(np.mean(hr_clean))
    min_hr = float(np.min(hr_clean))
    max_hr = float(np.max(hr_clean))
    mean_rr = float(np.mean(rr_ms_clean))
    sdnn = float(np.std(rr_ms_clean, ddof=1)) if len(rr_ms_clean) > 1 else 0.0

    diffs = np.diff(rr_ms_clean)
    rmssd = float(np.sqrt(np.mean(diffs**2))) if len(diffs) > 0 else 0.0
    pnn50 = float(np.sum(np.abs(diffs) > 50) / len(diffs) * 100.0) if len(diffs) > 0 else 0.0
    pnn20 = float(np.sum(np.abs(diffs) > 20) / len(diffs) * 100.0) if len(diffs) > 0 else 0.0

    # Non-linear (Poincaré) metrics
    sd1 = float(np.sqrt(0.5 * np.var(diffs, ddof=1))) if len(diffs) > 1 else 0.0
    var_rr = np.var(rr_ms_clean, ddof=1) if len(rr_ms_clean) > 1 else 0.0
    var_diff = np.var(diffs, ddof=1) if len(diffs) > 1 else 0.0
    sd2_val = 2.0 * var_rr - 0.5 * var_diff
    sd2 = float(np.sqrt(max(0.0, sd2_val)))
    sd_ratio = sd1 / sd2 if sd2 > 0 else 0.0

    # Frequency-domain metrics (if recording duration >= 30s)
    lf_power, hf_power, lf_hf_ratio = None, None, None
    if (rr_t_clean[-1] - rr_t_clean[0]) >= 30.0 and len(rr_t_clean) >= 15:
        try:
            fs_rr = 4.0
            t_interp = np.arange(rr_t_clean[0], rr_t_clean[-1], 1.0 / fs_rr)
            f_interp = interp1d(rr_t_clean, rr_ms_clean, kind='cubic', fill_value='extrapolate')
            rr_interp = f_interp(t_interp)

            nperseg = min(len(rr_interp), 256)
            freqs, psd_rr = welch(rr_interp - np.mean(rr_interp), fs=fs_rr, nperseg=nperseg)

            lf_mask = (freqs >= 0.04) & (freqs < 0.15)
            hf_mask = (freqs >= 0.15) & (freqs <= 0.40)

            if np.any(lf_mask) and np.any(hf_mask):
                lf_power = float(trapezoid(psd_rr[lf_mask], freqs[lf_mask]))
                hf_power = float(trapezoid(psd_rr[hf_mask], freqs[hf_mask]))
                lf_hf_ratio = lf_power / hf_power if hf_power > 0 else 0.0
        except Exception:
            pass

    return {
        "peaks": refined_peaks,
        "r_times": r_times,
        "rr_ms": rr_ms_clean,
        "rr_t": rr_t_clean,
        "hr": hr_clean,
        "mean_hr": mean_hr,
        "min_hr": min_hr,
        "max_hr": max_hr,
        "mean_rr": mean_rr,
        "sdnn": sdnn,
        "rmssd": rmssd,
        "pnn50": pnn50,
        "pnn20": pnn20,
        "sd1": sd1,
        "sd2": sd2,
        "sd_ratio": sd_ratio,
        "lf_power": lf_power,
        "hf_power": hf_power,
        "lf_hf_ratio": lf_hf_ratio
    }


def plot_hrv_figure(hrv_res, ecg_mv, time, subject_name, state_name, t_start=20, t_end=40):
    """
    Generates a 4-subplot Graphical HRV analysis figure.
    """
    if hrv_res is None:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    state_title = state_name.replace("_", " ").title()
    fig.suptitle(f"{subject_name} - {state_title} (Heart Rate Variability & Cardiac Analysis)", fontsize=15, fontweight='bold')

    time_arr = time.values if hasattr(time, 'values') else time
    ecg_arr = ecg_mv.values if hasattr(ecg_mv, 'values') else ecg_mv

    # Subplot 1: R-Peak Detection on ECG Snippet
    ax1 = axes[0, 0]
    snippet_mask = (time_arr >= t_start) & (time_arr <= t_end)
    ax1.plot(time_arr[snippet_mask], ecg_arr[snippet_mask], color='crimson', linewidth=1.2, label='ECG Signal')

    refined_peaks = hrv_res["peaks"]
    peaks_in_snippet = [p for p in refined_peaks if t_start <= time_arr[p] <= t_end]
    ax1.scatter(time_arr[peaks_in_snippet], ecg_arr[peaks_in_snippet], color='blue', s=45, zorder=5, label=f'R-Peaks (Total N={len(refined_peaks)})')

    ax1.set_title(f'R-Peak Detection ({t_start}s to {t_end}s Snippet)', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Voltage (mV)')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper right')

    # Subplot 2: Heart Rate Tachogram
    ax2 = axes[0, 1]
    rr_t = hrv_res["rr_t"]
    hr = hrv_res["hr"]
    ax2.plot(rr_t, hr, color='teal', marker='o', markersize=3, linestyle='-', linewidth=1, alpha=0.65, label='Instantaneous HR')
    ax2.axhline(hrv_res["mean_hr"], color='darkred', linestyle='--', linewidth=1.8, label=f'Mean HR: {hrv_res["mean_hr"]:.1f} BPM')

    if len(hr) >= 5:
        roll_hr = pd.Series(hr).rolling(window=5, center=True, min_periods=1).mean()
        ax2.plot(rr_t, roll_hr, color='darkorange', linewidth=2, label='5-Beat Moving Avg')

    ax2.set_title('Heart Rate Tachogram (Full Recording)', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Heart Rate (BPM)')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='upper right')

    # Subplot 3: Poincaré Plot (RR_i vs RR_i+1)
    ax3 = axes[1, 0]
    rr_ms = hrv_res["rr_ms"]
    rr_i = rr_ms[:-1]
    rr_i1 = rr_ms[1:]

    ax3.scatter(rr_i, rr_i1, color='purple', alpha=0.65, edgecolors='k', linewidths=0.5, label=f'RR Pairs (N={len(rr_i)})')

    min_rr = max(300, min(np.min(rr_i), np.min(rr_i1)) - 40)
    max_rr = min(1500, max(np.max(rr_i), np.max(rr_i1)) + 40)
    ax3.plot([min_rr, max_rr], [min_rr, max_rr], color='black', linestyle='--', linewidth=1.5, label='Line of Identity (y=x)')

    ellipse_center = (hrv_res["mean_rr"], hrv_res["mean_rr"])
    ellipse = Ellipse(xy=ellipse_center, width=2*hrv_res["sd2"], height=2*hrv_res["sd1"], angle=45,
                      edgecolor='darkviolet', facecolor='violet', alpha=0.25, linewidth=2, label='Poincaré Ellipse')
    ax3.add_patch(ellipse)

    ax3.set_xlim(min_rr, max_rr)
    ax3.set_ylim(min_rr, max_rr)
    ax3.set_title('Poincaré Plot ($RR_i$ vs $RR_{i+1}$)', fontsize=11, fontweight='bold')
    ax3.set_xlabel('$RR_i$ (ms)')
    ax3.set_ylabel('$RR_{i+1}$ (ms)')
    ax3.grid(True, linestyle='--', alpha=0.6)
    ax3.legend(loc='upper left')

    # Subplot 4: RR Histogram & HRV Summary Card
    ax4 = axes[1, 1]
    n_bins = max(10, int(len(rr_ms) / 4))
    ax4.hist(rr_ms, bins=n_bins, color='steelblue', edgecolor='black', alpha=0.7, label='RR Distribution')
    ax4.axvline(hrv_res["mean_rr"], color='crimson', linestyle='--', linewidth=2, label=f'Mean RR ({hrv_res["mean_rr"]:.1f} ms)')

    ax4.set_title('R-R Interval Distribution & HRV Metrics', fontsize=11, fontweight='bold')
    ax4.set_xlabel('RR Interval (ms)')
    ax4.set_ylabel('Count')
    ax4.grid(True, linestyle='--', alpha=0.6)

    # Inset metrics box
    freq_str = ""
    if hrv_res["lf_hf_ratio"] is not None:
        freq_str = f"\nLF/HF Ratio: {hrv_res['lf_hf_ratio']:.2f}"

    metrics_text = (
        f"Mean HR: {hrv_res['mean_hr']:.1f} BPM ({hrv_res['min_hr']:.0f}-{hrv_res['max_hr']:.0f})\n"
        f"Mean RR: {hrv_res['mean_rr']:.1f} ms\n"
        f"SDNN: {hrv_res['sdnn']:.1f} ms\n"
        f"RMSSD: {hrv_res['rmssd']:.1f} ms\n"
        f"pNN50: {hrv_res['pnn50']:.1f} % (pNN20: {hrv_res['pnn20']:.1f}%)\n"
        f"SD1: {hrv_res['sd1']:.1f} ms | SD2: {hrv_res['sd2']:.1f} ms\n"
        f"SD1/SD2 Ratio: {hrv_res['sd_ratio']:.2f}" + freq_str
    )

    ax4.text(
        0.95, 0.95, metrics_text, transform=ax4.transAxes,
        fontsize=9, verticalalignment='top', horizontalalignment='right',
        fontfamily='monospace', bbox=dict(boxstyle='round,pad=0.5', facecolor='linen', edgecolor='gray', alpha=0.9)
    )
    ax4.legend(loc='upper left')

    plt.tight_layout()
    return fig

# ==============================================================================
# PROCESSING LOOP ACROSS PARTICIPANTS & STATES
# ==============================================================================

for p_folder in participant_folders:
    if args.subject and len(participant_folders) == 1:
        subject_name = args.subject
    else:
        folder_name = os.path.basename(os.path.normpath(p_folder))
        subject_name = folder_name.split()[0] if folder_name else "Participant"

    # Find TSV files, sorted chronologically
    all_tsv_files = sorted(glob.glob(os.path.join(p_folder, "*.tsv")))
    valid_tsv_files = [f for f in all_tsv_files if os.path.getsize(f) > 50000]

    if not valid_tsv_files:
        print(f"\nSkipping '{p_folder}' (no valid TSV files found).")
        continue

    # Pair files using Keyword Matching first; fall back to Chronological Order
    datasets = {}
    used_files = set()

    # 1. Keyword-based matching (strip out attysecg timestamp prefix before matching)
    for state_key, keywords in STATE_NAMES:
        for f in valid_tsv_files:
            fname_clean = re.sub(r'attysecg-\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}', '', os.path.basename(f)).lower()
            if any(kw in fname_clean for kw in keywords) and f not in used_files:
                datasets[state_key] = f
                used_files.add(f)
                break

    # 2. Chronological fallback if keywords didn't match all 4 files
    if len(datasets) < min(4, len(valid_tsv_files)):
        remaining_files = [f for f in valid_tsv_files if f not in used_files]
        for idx, (state_key, _) in enumerate(STATE_NAMES):
            if state_key not in datasets and remaining_files:
                datasets[state_key] = remaining_files.pop(0)

    print(f"\n--------------------------------------------------")
    print(f" Participant: {subject_name} ({p_folder})")
    print(f" Paired {len(datasets)} state recording(s):")
    for st, pth in datasets.items():
        print(f"   [{st}] -> {os.path.basename(pth)}")
    print(f"--------------------------------------------------")

    for state_name, file_path in datasets.items():
        # 1. Load dataset
        df = pd.read_csv(file_path, sep='\t', header=None)

        time = df[0]
        eeg_raw = df[2]  # Channel 2
        ecg_raw = df[3]  # Channel 1

        # 2. Filter signals
        eeg_filtered = filter_eeg(eeg_raw) * 1e6  # Convert V to uV
        ecg_mv = ecg_raw * 1e3                   # Convert V to mV

        # 3. Slice time snippet
        plot_mask = (time >= t_start) & (time <= t_end)
        time_plot = time[plot_mask]
        ecg_plot = ecg_mv[plot_mask]
        eeg_plot = eeg_filtered[plot_mask]

        # ----------------------------------------------------------------------
        # Figure 1: ECG & EEG Time Snippet
        # ----------------------------------------------------------------------
        fig_ecg_eeg = plt.figure(figsize=(14, 8))

        plt.subplot(2, 1, 1)
        plt.plot(time_plot, ecg_plot, color='crimson', linewidth=1.2, label='ECG (Channel 1)')
        plt.ylabel('Voltage (mV)')
        plt.title(f'{subject_name} - {state_name.replace("_", " ").title()} ({t_start}s to {t_end}s)')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(loc='upper right')

        plt.subplot(2, 1, 2)
        plt.plot(time_plot, eeg_plot, color='royalblue', linewidth=1.0, label='EEG (Channel 2 - Filtered)')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Amplitude (µV)')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(loc='upper right')

        plt.tight_layout()

        if not export_graphs:
            plt.show()

        # ----------------------------------------------------------------------
        # Figure 2: Welch Power Spectral Density (PSD)
        # ----------------------------------------------------------------------
        freqs, psd = welch(eeg_filtered, fs=fs, nperseg=fs*2)

        fig_psd = plt.figure(figsize=(10, 5))
        plt.plot(freqs, psd, color='darkviolet', linewidth=2)
        plt.xlim(0, 35)
        plt.xlabel('Frequency (Hz)')
        plt.ylabel(r'Power ($\mu V^2 / Hz$)')
        plt.title(f'{subject_name} - {state_name.replace("_", " ").title()} EEG Power Spectral Density (PSD)')
        plt.grid(True, linestyle='--', alpha=0.6)

        # Highlight EEG Bands
        plt.axvspan(0.5, 4, color='lightblue', alpha=0.3, label='Delta (0.5-4 Hz)')
        plt.axvspan(4, 8, color='green', alpha=0.2, label='Theta (4-8 Hz)')
        plt.axvspan(8, 12, color='gold', alpha=0.3, label='Alpha (8-12 Hz)')
        plt.axvspan(12, 30, color='orange', alpha=0.2, label='Beta (12-30 Hz)')

        plt.legend(loc='upper right')

        if not export_graphs:
            plt.show()

        # ----------------------------------------------------------------------
        # Figure 3: Heart Rate Variability (HRV) & Cardiac Analysis
        # ----------------------------------------------------------------------
        hrv_metrics = compute_hrv_analysis(ecg_mv, time, fs=fs)
        fig_hrv = plot_hrv_figure(hrv_metrics, ecg_mv, time, subject_name, state_name, t_start=t_start, t_end=t_end)

        if hrv_metrics is not None:
            print(f"   [HRV Metrics - {state_name}] HR: {hrv_metrics['mean_hr']:.1f} BPM | SDNN: {hrv_metrics['sdnn']:.1f} ms | RMSSD: {hrv_metrics['rmssd']:.1f} ms | pNN50: {hrv_metrics['pnn50']:.1f}%")

        if fig_hrv is not None and not export_graphs:
            plt.show()

        # ----------------------------------------------------------------------
        # Export Graphs to State-Condition Folders
        # ----------------------------------------------------------------------
        if export_graphs:
            state_folder = os.path.join(output_folder, state_name)
            os.makedirs(state_folder, exist_ok=True)

            fig_ecg_eeg.savefig(
                os.path.join(state_folder, f"{subject_name}_ECG_EEG.png"),
                dpi=300,
                bbox_inches="tight"
            )

            fig_psd.savefig(
                os.path.join(state_folder, f"{subject_name}_PSD.png"),
                dpi=300,
                bbox_inches="tight"
            )

            if fig_hrv is not None:
                fig_hrv.savefig(
                    os.path.join(state_folder, f"{subject_name}_HRV.png"),
                    dpi=300,
                    bbox_inches="tight"
                )
                print(f" Saved: {state_folder}/{subject_name}_ECG_EEG.png, {subject_name}_PSD.png & {subject_name}_HRV.png")
            else:
                print(f" Saved: {state_folder}/{subject_name}_ECG_EEG.png & {subject_name}_PSD.png")

        # Close figures to avoid memory leaks
        plt.close(fig_ecg_eeg)
        plt.close(fig_psd)
        if fig_hrv is not None:
            plt.close(fig_hrv)

print("\nProcessing complete for all participants!")
