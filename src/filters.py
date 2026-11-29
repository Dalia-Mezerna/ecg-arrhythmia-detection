import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt


def bandpass(signal, fs, low=0.5, high=40.0, order=4):
    """Filtre passe-bande Butterworth, phase nulle (aller-retour)."""
    sos = butter(order, [low, high], btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, signal)


def notch(signal, fs, freq=60.0, q=30.0):
    """Filtre coupe-bande pour supprimer l'interférence secteur."""
    b, a = iirnotch(freq, q, fs=fs)
    return filtfilt(b, a, signal)


def preprocess(signal, fs):
    """Pipeline complet : passe-bande puis notch."""
    return notch(bandpass(signal, fs), fs)

#FFT version from scratch

def fft_bandpass(signal, fs, low=0.5, high=40.0):
    """Filtre passe-bande 'maison' par FFT (masque rectangulaire)."""
    spectrum = np.fft.rfft(signal)                       # FFT o the real signal
    freqs = np.fft.rfftfreq(len(signal), d=1/fs)         # each case frequency

    mask = (freqs >= low) & (freqs <= high)              #true in the usefull band
    spectrum[~mask] = 0                                  # cancel the rest

    return np.fft.irfft(spectrum, n=len(signal))         