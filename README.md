# Audio-HRV-Analysis

Python scripts for analyzing EEG and ECG biosignal data collected from HRV audio biofeedback recordings using **Attys** hardware.

---

## Script Comparison

This repository contains two main execution scripts tailored for different stages of biosignal processing:

| Feature | [ECG__EEG__PLOTS.py](file:///home/jacob-manning/attys_data/Python/ECG__EEG__PLOTS.py) | [ECG__EEG__PLOTS_specparam.py](file:///home/jacob-manning/attys_data/Python/ECG__EEG__PLOTS_specparam.py) |
| :--- | :--- | :--- |
| **Analysis Type** | Standard Time-Domain & Frequency Analysis | Advanced Spectral Modeling & Noise Removal |
| **Spectral Method** | Standard Welch Power Spectral Density (PSD) | `specparam` (FOOOF) $1/f$ Background Noise Fitting |
| **PSD Output Graphs** | Single plot showing full 0–35 Hz frequency spectrum | Dual-panel plot: Raw Spectrum + Noise Baseline (Left) vs. Noise-Subtracted Alpha Peak (Right) |
| **Filter Transient Cleanup** | Standard window snippet slicing | Trims initial digital filter startup noise (~4s) |
| **Batch Folder Processing** | Yes (Automated 4-state batching) | Yes (Automated 4-state batching) |

---

## Overview

Both scripts automatically discover participant subfolders and pair the 4 recordings per person (`1_eyes_open`, `2_eyes_closed`, `3_20min_state`, `4_ending_state`) using keyword matching or timestamp order.

* **[ECG__EEG__PLOTS.py](file:///home/jacob-manning/attys_data/Python/ECG__EEG__PLOTS.py)**: Best for standard visual inspection of time-domain ECG/EEG waveforms and classic power spectral density graphs.
* **[ECG__EEG__PLOTS_specparam.py](file:///home/jacob-manning/attys_data/Python/ECG__EEG__PLOTS_specparam.py)**: Best for advanced neuroscientific analysis. It fits the aperiodic $1/f$ "pink noise" decay curve of background brain activity and subtracts it, allowing true oscillatory Alpha peaks to stand out clearly above baseline.

---

## Directory Layout

Organize raw recordings inside `Attys Recordings/`:

```text
Attys Recordings/
├── Subject_1/
│   ├── attysecg-2026-04-11-14-33-04.tsv   (1_eyes_open)
│   ├── attysecg-2026-04-11-14-34-22.tsv   (2_eyes_closed)
│   ├── attysecg-2026-04-11-14-35-28.tsv   (3_20min_state)
│   └── attysecg-2026-04-11-14-57-45.tsv   (4_ending_state)
├── Subject_2/
│   └── ...
```

---

## Output Structure

Exported graph images are organized by state condition:

```text
exported graphs/
├── 1_eyes_open/
│   ├── Subject_1_ECG_EEG.png
│   └── Subject_1_PSD.png
├── 2_eyes_closed/
│   ├── Subject_1_ECG_EEG.png
│   └── Subject_1_PSD.png
├── 3_20min_state/
│   ├── Subject_1_ECG_EEG.png
│   └── Subject_1_PSD.png
└── 4_ending_state/
    ├── Subject_1_ECG_EEG.png
    └── Subject_1_PSD.png
```

---

## Usage

### 1. Standard Analysis ([ECG__EEG__PLOTS.py](file:///home/jacob-manning/attys_data/Python/ECG__EEG__PLOTS.py))

```bash
# Process all participant folders:
python ECG__EEG__PLOTS.py export

# Process a specific participant folder:
python ECG__EEG__PLOTS.py export --dir "/home/jacob-manning/attys_data/Attys Recordings/Subject_1"
```

### 2. Advanced Specparam Analysis ([ECG__EEG__PLOTS_specparam.py](file:///home/jacob-manning/attys_data/Python/ECG__EEG__PLOTS_specparam.py))

```bash
# Process all participant folders with 1/f noise removal:
python ECG__EEG__PLOTS_specparam.py export

# Process a specific participant folder with 1/f noise removal:
python ECG__EEG__PLOTS_specparam.py export --dir "/home/jacob-manning/attys_data/Attys Recordings/Subject_1"
```
