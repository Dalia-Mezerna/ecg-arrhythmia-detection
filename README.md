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
noise (muscle activity) and power-line interference (60 Hz in this dataset).

The filtering pipeline (`src/filters.py`):

- 4th-order Butterworth band-pass filter, 0.5-40 Hz
- 60 Hz notch filter
- zero-phase filtering (`sosfiltfilt`) to avoid distorting the QRS shape

![Raw vs filtered ECG](figures/before_after_filter.png)

The baseline is flat after filtering, and P, QRS and T waves keep their shape.
The R peaks appear higher because the baseline is brought back to 0 mV.

The spectrum confirms the result: the 60 Hz interference is removed, the
useful ECG content (below ~25 Hz) is preserved, and high-frequency noise
is strongly attenuated.

![Spectrum before/after](figures/spectrum_before_after.png)

Note: the 60 Hz notch is partly redundant, since the band-pass already
attenuates this frequency. It is kept for robustness.

### Custom FFT filter vs Butterworth

A hand-written FFT band-pass filter (rectangular mask, 0.5-40 Hz) was compared
to the Butterworth filter. R peaks are identical, but the FFT filter keeps more
25-40 Hz content (sharp cutoff) and shows edge artifacts, since the FFT assumes
a periodic signal. Butterworth is therefore used in the pipeline.

![scipy vs FFT](figures/scipy_vs_fft.png)

## References

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database.
  IEEE Eng in Med and Biol 20(3):45-50 (2001).
- Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet.
  Circulation 101(23):e215-e220 (2000).