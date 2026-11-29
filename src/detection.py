import numpy as np
from scipy.signal import find_peaks
from .filters import bandpass


def detect_r_peaks(signal, fs):
    
    
    x = bandpass(signal, fs, low=5.0, high=15.0, order=2)

    
    kernel = np.array([-1, -2, 0, 2, 1]) * fs / 8
    d = np.convolve(x, kernel, mode='same')

    
    sq = d ** 2

    
    win = int(0.150 * fs)
    mwi = np.convolve(sq, np.ones(win) / win, mode='same')

    
    cand, _ = find_peaks(mwi, distance=int(0.200 * fs))

    init = int(2 * fs)                       
    spki = 0.25 * np.max(mwi[:init])        
    npki = 0.5 * np.mean(mwi[:init])         

    kept = []
    for p in cand:
        threshold = npki + 0.25 * (spki - npki)
        if mwi[p] > threshold:
            kept.append(p)
            spki = 0.125 * mwi[p] + 0.875 * spki
        else:
            npki = 0.125 * mwi[p] + 0.875 * npki

    
    half = int(0.075 * fs)
    peaks = []
    for p in kept:
        lo, hi = max(0, p - half), min(len(signal), p + half + 1)
        peaks.append(lo + np.argmax(np.abs(signal[lo:hi])))

    return np.unique(peaks)


def evaluate_detection(detected, reference, fs, tol_ms=75):
    """Compare les pics détectés aux annotations. Un pic est un vrai positif
    s'il est à moins de `tol_ms` d'une annotation non déjà utilisée."""
    tol = int(tol_ms / 1000 * fs)
    detected, reference = np.sort(detected), np.sort(reference)
    used = np.zeros(len(detected), dtype=bool)
    tp = 0

    for r in reference:
        i = np.searchsorted(detected, r)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(detected) and not used[j] and abs(detected[j] - r) <= tol:
                if best is None or abs(detected[j] - r) < abs(detected[best] - r):
                    best = j
        if best is not None:
            used[best] = True
            tp += 1

    fn = len(reference) - tp
    fp = len(detected) - tp
    se = tp / (tp + fn) if (tp + fn) else 0.0       # sensibility
    ppv = tp / (tp + fp) if (tp + fp) else 0.0      # positive precision
    f1 = 2 * se * ppv / (se + ppv) if (se + ppv) else 0.0
    return {'TP': tp, 'FP': fp, 'FN': fn, 'sensitivity': se, 'ppv': ppv, 'f1': f1}