import numpy as np

AAMI = {
    'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',
    'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',
    'V': 'V', 'E': 'V',
    'F': 'F',
    '/': 'Q', 'f': 'Q', 'Q': 'Q',
}


def label_peaks(peaks, ann_samples, ann_symbols, fs, tol_ms=75):
    """Associe à chaque pic détecté l'annotation la plus proche (a moins de tol_ms).
    Les pics sans annotation proche (fausses détections) sont ecartees."""
    tol = int(round(tol_ms / 1000 * fs))
    kept, symbols = [], []
    for p in peaks:
        j = np.argmin(np.abs(ann_samples - p))
        if abs(ann_samples[j] - p) <= tol:
            kept.append(p)
            symbols.append(ann_symbols[j])
    return np.array(kept), np.array(symbols)


def extract_beats(signal, peaks, fs, before=0.3, after=0.3):
    """Fenetre autour de chaque pic. Retourne (X, indices des pics conservees)."""
    nb, na = int(round(before * fs)), int(round(after * fs))
    X, idx = [], []
    for k, p in enumerate(peaks):
        if p - nb >= 0 and p + na <= len(signal):      # on écarte les bords
            X.append(signal[p - nb:p + na])
            idx.append(k)
    return np.array(X), np.array(idx)