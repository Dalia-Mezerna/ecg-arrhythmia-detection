import numpy as np
import wfdb


def load_record(rec, data_dir):
    """Return (signal, fs, positions des annotations, symboles)."""
    record = wfdb.rdrecord(str(data_dir / rec))
    ann = wfdb.rdann(str(data_dir / rec), 'atr')
    # some records have inversed order of derivations :we take MLII
    ch = record.sig_name.index('MLII') if 'MLII' in record.sig_name else 0
    return record.p_signal[:, ch], record.fs, ann.sample, np.array(ann.symbol)