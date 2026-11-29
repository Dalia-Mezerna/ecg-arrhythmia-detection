# ECG Signal Processing & Arrhythmia Classification

From raw ECG to automatic arrhythmia detection: filtering, R-peak detection,
feature extraction and machine learning classification on the MIT-BIH dataset.

> Educational project, not intended for clinical use.

## Roadmap

- [x] Data loading and exploration (MIT-BIH)
- [x] Filtering (band-pass, notch)
- [x] R-peak detection (Pan-Tompkins)
- [x] Beat segmentation + feature extraction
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

### R-peak detection (Pan-Tompkins)

Custom implementation (`src/detection.py`): 5-15 Hz band-pass, derivative,
squaring, 150 ms moving-window integration, adaptive thresholding and peak
refinement. A detection is correct if within 75 ms of a reference annotation.

![R-peak detection](figures/r_peak_detection.png)

Evaluated on 10 MIT-BIH records (all beats pooled): sensitivity 98.1 %,
positive predictivity 99.1 %.

| Record | Se | PPV |
|---|---|---|
| 100 | 100.0 % | 100.0 % |
| ... | ... | ... |
| 203 | 91.5 % | 99.5 % |
| 207 | 98.0 % | 93.6 % |

Limitation: evaluated on a subset of 10 records, not the full database.

### Comparison with `wfdb.processing.xqrs_detect`

Same filtered signal, 6 difficult records (100, 105, 203, 207, 208, 210),
75 ms tolerance, all beats pooled.

| Detector | Sensitivity | PPV |
|---|---|---|
| Custom Pan-Tompkins | 97.1 % | 98.7 % |
| `xqrs_detect` | 95.8 % | 95.5 % |

The pooled gap is mostly driven by record 208, where `xqrs_detect` fails.
Without it, `xqrs_detect` has higher sensitivity and the custom detector
higher PPV. Weakest point of the custom detector: record 203 (252 missed
beats, mostly normal beats). Limitations: 6 records, `xqrs_detect` run with
default parameters.

## 3. Beat segmentation

Beats are extracted around the detected R peaks (216 samples, ±0.3 s) and labeled
with the nearest reference annotation (75 ms tolerance), grouped into the 5 AAMI
classes. Paced records (102, 104, 107, 217) are excluded. Result: 98,204 beats
from 44 records.

| Class | Beats | Share |
|---|---|---|
| N | 88,070 | 89.7 % |
| V | 6,655 | 6.8 % |
| S | 2,685 | 2.7 % |
| F | 785 | 0.8 % |
| Q | 9 | 0.01 % |

The Q class is too small to be learned and will be excluded from training.

![Beats by class](figures/beats_by_class.png)

## 4. Feature extraction

18 features per beat, in three families:

- **Rhythm (RR)**: previous/next RR interval, ratio, local mean, prematurity,
  SDNN, RMSSD (10-beat window, computed per record)
- **Morphology**: R amplitude, peak-to-peak, QRS width, QRS area, skewness, kurtosis
- **Spectral**: relative power in 4 bands (0.5-5, 5-15, 15-30, 30-40 Hz) and
  spectral centroid (Hann-windowed FFT)

![Features by class](figures/features_by_class.png)

Limitations: RR intervals are computed between consecutive retained beats;
`rr_next` uses the following beat (offline analysis only)

Prematurity separates S and V beats (median ≈ 0.7) from N and F (≈ 1.0),
and QRS width separates V (≈ 64 ms at half amplitude) from the other classes.
F beats are close to N on these features and are expected to be the hardest class.

## References

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database.
  IEEE Eng in Med and Biol 20(3):45-50 (2001).
- Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet.
  Circulation 101(23):e215-e220 (2000).