# Audio-HRV-Analysis

Python scripts for analyzing EEG and ECG biosignal data collected from HRV audio biofeedback recordings using **Attys** hardware.

## Overview

[ECG__EEG__PLOTS.py](file:///home/jacob-manning/attys_data/Python/ECG__EEG__PLOTS.py) automatically processes participant recording subfolders, pairs the 4 recordings per person in chronological order (`1_eyes_open`, `2_eyes_closed`, `3_20min_state`, `4_ending_state`), filters signals, and exports the resulting 8 graphs per participant into **state-condition subfolders**.

---

## Recommended Directory Layout

Save each participant's 4 recordings into their own subfolder inside `Attys Recordings`:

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

When executing `python ECG__EEG__PLOTS.py export`, graphs are organized by state condition:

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

### 1. Process ALL Participants at Once (Default)

Point `--dir` to the parent folder containing all participant subfolders:

```bash
python ECG__EEG__PLOTS.py export
# or
python ECG__EEG__PLOTS.py export --dir "/home/jacob-manning/attys_data/Attys Recordings"
```

### 2. Process a Single Participant Folder Only

Point `--dir` directly to one participant's folder:

```bash
python ECG__EEG__PLOTS.py export --dir "/home/jacob-manning/attys_data/Attys Recordings/Oliver Tests 05.11"
```
