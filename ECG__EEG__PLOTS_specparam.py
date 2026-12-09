#!/usr/bin/env python
# coding: utf-8

import os
import glob
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import butter, filtfilt, iirnotch, welch

# Check for Specparam / FOOOF for background brain noise removal
try:
    from specparam import SpectralModel
    HAS_SPECPARAM = True
    SPECPARAM_STATUS = "[INFO] specparam loaded: Background 1/f brain noise removal ENABLED."
except ImportError:
    try:
        from fooof import FOOOF as SpectralModel
        HAS_SPECPARAM = True
        SPECPARAM_STATUS = "[INFO] fooof loaded: Background 1/f brain noise removal ENABLED."
    except ImportError:
        HAS_SPECPARAM = False
        SPECPARAM_STATUS = "[INFO] specparam not found: Using standard PSD plotting."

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
hpcutoff = 0.5

STATE_NAMES = [
    ("1_eyes_open",   ["open"]),
    ("2_eyes_closed", ["close", "closed"]),
    ("3_20min_state", ["20", "twenty", "mid"]),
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
print(f" {SPECPARAM_STATUS}")
print(f" Found {len(participant_folders)} participant folder(s) to process")
print(f"==================================================")

# ==============================================================================
# SIGNAL PROCESSING & NOISE REMOVAL HELPERS (FROM CALC_ALPHA)
# ==============================================================================

def filter_eeg(data, fs=250):
    """
    Applies 50 Hz Notch + 0.5-30 Hz Bandpass filter, and trims
    initial filter startup transients (from calc_alpha.py).
    """
    # 50 Hz Notch filter
    b_notch, a_notch = iirnotch(w0=50.0, Q=30.0, fs=fs)
    data_notch = filtfilt(b_notch, a_notch, data)

    # 0.5 - 30 Hz Bandpass filter
    b_band, a_band = butter(N=2, Wn=[0.5, 30.0], btype='bandpass', fs=fs)
    data_filtered = filtfilt(b_band, a_band, data_notch)

    # Trim initial filter startup transients (removes first ~4 seconds of noise)
    trim_samples = int(2 * fs / hpcutoff)
    if len(data_filtered) > trim_samples:
        return data_filtered[trim_samples:]
    return data_filtered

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

    for state_key, keywords in STATE_NAMES:
        for f in valid_tsv_files:
            fname_lower = os.path.basename(f).lower()
            if any(kw in fname_lower for kw in keywords) and f not in used_files:
                datasets[state_key] = f
                used_files.add(f)
                break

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

        # 2. Filter EEG signals & remove startup transient noise
        eeg_filtered = filter_eeg(eeg_raw, fs=fs) * 1e6  # Convert V to uV
        ecg_mv = ecg_raw * 1e3                            # Convert V to mV

        # Adjust time array length if trimmed
        time_eeg = time[:len(eeg_filtered)]

        # 3. Slice snippet window
        plot_mask = (time_eeg >= t_start) & (time_eeg <= t_end)
        time_plot = time_eeg[plot_mask]
        ecg_plot = ecg_mv[:len(time_eeg)][plot_mask]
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
        # Figure 2: Power Spectral Density (PSD) + Background Noise Removal
        # ----------------------------------------------------------------------
        nperseg_val = min(len(eeg_filtered), fs * 2)
        freqs, psd = welch(eeg_filtered, fs=fs, nperseg=nperseg_val)

        fig_psd = plt.figure(figsize=(12, 6))

        # Check if Specparam is available for 1/f background noise removal
        if HAS_SPECPARAM:
            try:
                fm = SpectralModel(verbose=False)
                fm.fit(freqs, psd, freq_range=[1, 30])

                # Extract fitted background aperiodic noise curve across specparam versions
                if hasattr(fm, 'results') and hasattr(fm.results, 'model'):
                    ap_fit = 10 ** fm.results.model.get_component('aperiodic')
                elif hasattr(fm, '_ap_fit'):
                    ap_fit = 10 ** fm._ap_fit
                else:
                    ap_fit = 10 ** fm.get_model('aperiodic')

                flattened_spectrum = psd[(freqs >= 1) & (freqs <= 30)] - ap_fit
                freqs_range = freqs[(freqs >= 1) & (freqs <= 30)]

                # Plot Raw PSD vs Background 1/f Noise Fit
                plt.subplot(1, 2, 1)
                plt.plot(freqs, psd, color='gray', alpha=0.6, label='Raw Power Spectrum')
                plt.plot(freqs_range, ap_fit, color='red', linestyle='--', linewidth=2, label='Aperiodic (1/f) Noise Fit')
                plt.xlim(0, 35)
                plt.xlabel('Frequency (Hz)')
                plt.ylabel(r'Power ($\mu V^2 / Hz$)')
                plt.title('Raw Spectrum & 1/f Noise Baseline')
                plt.grid(True, linestyle='--', alpha=0.6)
                plt.legend(loc='upper right')

                # Plot Background-Subtracted Oscillation Spectrum
                plt.subplot(1, 2, 2)
                plt.plot(freqs_range, np.maximum(flattened_spectrum, 0), color='darkviolet', linewidth=2, label='Alpha & Oscillations (Noise Removed)')
                plt.xlim(0, 35)
                plt.xlabel('Frequency (Hz)')
                plt.ylabel(r'Isolated Power ($\mu V^2 / Hz$)')
                plt.title('Corrected Spectrum (Background Noise Removed)')
                plt.grid(True, linestyle='--', alpha=0.6)

            except Exception:
                plt.plot(freqs, psd, color='darkviolet', linewidth=2, label='EEG PSD')
                plt.xlim(0, 35)
                plt.xlabel('Frequency (Hz)')
                plt.ylabel(r'Power ($\mu V^2 / Hz$)')
                plt.title(f'{subject_name} - {state_name.replace("_", " ").title()} EEG PSD')
                plt.grid(True, linestyle='--', alpha=0.6)
        else:
            plt.plot(freqs, psd, color='darkviolet', linewidth=2, label='EEG PSD')
            plt.xlim(0, 35)
            plt.xlabel('Frequency (Hz)')
            plt.ylabel(r'Power ($\mu V^2 / Hz$)')
            plt.title(f'{subject_name} - {state_name.replace("_", " ").title()} EEG PSD')
            plt.grid(True, linestyle='--', alpha=0.6)

        # Highlight standard EEG bands
        plt.axvspan(0.5, 4, color='lightblue', alpha=0.3, label='Delta (0.5-4 Hz)')
        plt.axvspan(4, 8, color='green', alpha=0.2, label='Theta (4-8 Hz)')
        plt.axvspan(8, 12, color='gold', alpha=0.3, label='Alpha (8-12 Hz)')
        plt.axvspan(12, 30, color='orange', alpha=0.2, label='Beta (12-30 Hz)')
        plt.legend(loc='upper right')

        plt.tight_layout()

        if not export_graphs:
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
            print(f" Saved: {state_folder}/{subject_name}_ECG_EEG.png & {subject_name}_PSD.png")

        # Close figures
        plt.close(fig_ecg_eeg)
        plt.close(fig_psd)

print("\nProcessing complete for all participants!")
