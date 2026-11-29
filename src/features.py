import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis


def rr_features(positions, records, fs, k=10):
    """Features de rythme, calculées à l'intérieur de chaque enregistrement."""
    names = ['rr_prev', 'rr_next', 'rr_ratio', 'rr_local_mean',
             'rr_prematurity', 'sdnn', 'rmssd']
    out = {n: np.zeros(len(positions)) for n in names}

    for rec in np.unique(records):
        idx = np.where(records == rec)[0]
        rr = np.diff(positions[idx].astype(float)) / fs      # en secondes
        med = np.median(rr)

        prev = pd.Series(np.r_[med, rr])      # RR avant chaque battement (1er : médiane)
        nxt = pd.Series(np.r_[rr, med])       # RR après chaque battement (dernier : médiane)
        local = prev.shift(1).rolling(k, min_periods=1).mean().fillna(med)
        d = prev.diff()

        out['rr_prev'][idx] = prev.values
        out['rr_next'][idx] = nxt.values
        out['rr_ratio'][idx] = (prev / nxt).values
        out['rr_local_mean'][idx] = local.values
        out['rr_prematurity'][idx] = (prev / local).values
        out['sdnn'][idx] = prev.rolling(k, min_periods=2).std().fillna(0).values
        out['rmssd'][idx] = np.sqrt((d ** 2).rolling(k, min_periods=1).mean()).fillna(0).values
    return out


def morphology_features(X, fs):
    """Forme du battement. Le pic R est au centre de la fenêtre."""
    c = X.shape[1] // 2
    A = X - np.median(X, axis=1, keepdims=True)       # on enlève le niveau de base
    a = np.abs(A)

    pk = a[:, c - 8:c + 9].max(axis=1)                # amplitude du pic (±22 ms)
    w = int(round(0.15 * fs))
    h = int(round(0.10 * fs))
    return {
        'r_amp': A[:, c],                                              # signée (QRS inversé possible)
        'ptp': X.max(axis=1) - X.min(axis=1),
        'qrs_width_ms': (a[:, c - w:c + w] > 0.5 * pk[:, None]).sum(axis=1) / fs * 1000,
        'qrs_area': a[:, c - h:c + h].sum(axis=1) / fs,
        'skew': skew(X, axis=1),
        'kurt': kurtosis(X, axis=1),
    }


def spectral_features(X, fs, bands=((0.5, 5), (5, 15), (15, 30), (30, 40))):
    """Énergie relative par bande, par FFT fenêtrée (Hann) de chaque battement."""
    n = X.shape[1]
    Xw = (X - X.mean(axis=1, keepdims=True)) * np.hanning(n)
    P = np.abs(np.fft.rfft(Xw, axis=1)) ** 2
    f = np.fft.rfftfreq(n, d=1 / fs)

    total = P[:, (f >= 0.5) & (f <= 40)].sum(axis=1) + 1e-12
    out = {}
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        out[f'pow_{lo}_{hi}'.replace('.', 'p')] = P[:, m].sum(axis=1) / total
    out['spec_centroid'] = (P * f).sum(axis=1) / (P.sum(axis=1) + 1e-12)
    return out


def build_features(X, positions, records, fs=360):
    feats = {}
    feats.update(rr_features(positions, records, fs))
    feats.update(morphology_features(X, fs))
    feats.update(spectral_features(X, fs))
    return pd.DataFrame(feats)