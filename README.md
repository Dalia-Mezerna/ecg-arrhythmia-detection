# ECG Signal Processing & Arrhythmia Classification

From raw ECG to automatic arrhythmia detection: filtering, R-peak detection,
feature extraction and machine learning classification on the MIT-BIH dataset.

> Educational project, not intended for clinical use.

## Roadmap

- [x] Data loading and exploration (MIT-BIH)
- [x] Filtering (band-pass, notch)
- [ ] R-peak detection (Pan-Tompkins)
- [ ] Beat segmentation + feature extraction
- [ ] Class imbalance handling
- [ ] ML classification (Random Forest, 1D CNN)
- [ ] Evaluation (sensitivity, specificity, patient-wise split)
- [ ] Streamlit demo

## Dataset

[MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/) (PhysioNet):
48 half-hour recordings, 2 leads (MLII and V5 for record 100), sampled at 360 Hz,
with beat-by-beat annotations made by cardiologists.

## Project structure

```
ecg-arrhythmia-detection/
├── notebooks/
│   ├── 01_exploration.ipynb
│   └── 02_filtering.ipynb
├── src/
│   └── filters.py
├── figures/
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/Dalia-Mezerna/ecg-arrhythmia-detection.git
cd ecg-arrhythmia-detection
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The data is downloaded automatically from PhysioNet (internet connection required).

## 1. Data exploration

A raw ECG segment (record 100) with the R peaks annotated by cardiologists.
The baseline wander and the high-frequency noise are visible.

![Raw ECG](figures/raw_ecg.png)

The dataset is strongly imbalanced: normal beats (N) dominate, while
abnormal classes are much rarer (log scale). This will be handled during
the classification stage.

![Class distribution](figures/class_distribution.png)

An abnormal beat (ventricular, V) is wider and has a different shape from
a normal beat (N).

![Normal vs abnormal beat](figures/normal_vs_abnormal.png)

## 2. Preprocessing

Raw ECG contains baseline wander (respiration, movement), high-frequency
noise (muscle activity) and power-line interference (60 Hz in