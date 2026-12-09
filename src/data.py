"""
data.py — Splits por folds oficiales, estandarización sin fuga, augmentation y Dataset.

Puntos clave para la comparabilidad estadística:
  * Se usan SIEMPRE los 5 folds oficiales de ESC-50 (nunca split aleatorio): evita la
    fuga de grabaciones (tomas A/B/C de un mismo audio) señalada en 001_exploracion.
  * La estandarización del log-Mel se ajusta SOLO con los clips de entrenamiento de
    cada fold (media/desv por banda Mel) y se aplica a train y test -> sin fuga.
  * La augmentation (time-shift + SpecAugment) se aplica SOLO en entrenamiento.

Las funciones numpy (splits, normalizador, augmentation) no requieren torch.
El Dataset de PyTorch se define si torch está disponible.
"""
from __future__ import annotations
import numpy as np

# ----------------------------------------------------------------------------
# Splits de validación cruzada con los folds oficiales
# ----------------------------------------------------------------------------
def cv_splits(folds: np.ndarray):
    """Devuelve lista de dicts {test_fold, train_idx, test_idx} para los 5 folds.

    Para el fold k: test = clips con fold==k, train = el resto (los otros 4 folds).
    Cada clip aparece en test exactamente una vez a lo largo de los 5 splits.
    """
    folds = np.asarray(folds)
    out = []
    for k in sorted(np.unique(folds)):
        test_idx = np.where(folds == k)[0]
        train_idx = np.where(folds != k)[0]
        out.append({"test_fold": int(k),
                    "train_idx": train_idx, "test_idx": test_idx})
    return out


# ----------------------------------------------------------------------------
# Estandarización por banda Mel (ajustada en train)
# ----------------------------------------------------------------------------
class MelStandardizer:
    """z = (x - mean) / std, con media/desv por banda Mel calculadas en train."""
    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, X):                       # X: (N, 128, T)
        self.mean = X.mean(axis=(0, 2), keepdims=True).astype(np.float32)  # (1,128,1)
        self.std  = X.std(axis=(0, 2), keepdims=True).astype(np.float32) + 1e-6
        return self

    def transform(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ----------------------------------------------------------------------------
# Augmentation (numpy, solo train). Opera sobre un espectrograma (128, T).
# ----------------------------------------------------------------------------
def aug_time_shift(S, rng, max_frac=0.5):
    """Desplazamiento circular en el tiempo. 'Casi obligatorio' según la exploración:
    los eventos están pegados al inicio y así el modelo no aprende 'energía al inicio'."""
    T = S.shape[1]
    shift = rng.integers(-int(T * max_frac), int(T * max_frac) + 1)
    return np.roll(S, shift, axis=1)

def aug_spec_augment(S, rng, n_time=2, n_freq=2, max_time=40, max_freq=16, fill=None):
    """SpecAugment: enmascara bandas de tiempo y de frecuencia (Park et al., 2019)."""
    S = S.copy()
    fill = S.min() if fill is None else fill
    T, F = S.shape[1], S.shape[0]
    for _ in range(n_time):
        w = int(rng.integers(0, max_time + 1))
        if w and w < T:
            t0 = int(rng.integers(0, T - w)); S[:, t0:t0 + w] = fill
    for _ in range(n_freq):
        w = int(rng.integers(0, max_freq + 1))
        if w and w < F:
            f0 = int(rng.integers(0, F - w)); S[f0:f0 + w, :] = fill
    return S

def aug_gaussian_noise(S, rng, sigma=0.05):
    return S + rng.normal(0.0, sigma, size=S.shape).astype(np.float32)

def apply_augment(S, rng, cfg: dict):
    """cfg: {'time_shift':True,'spec_augment':True,'noise':False, ...}."""
    if cfg.get("time_shift", True):
        S = aug_time_shift(S, rng, cfg.get("time_shift_frac", 0.5))
    if cfg.get("spec_augment", True):
        S = aug_spec_augment(S, rng,
                             n_time=cfg.get("n_time", 2), n_freq=cfg.get("n_freq", 2),
                             max_time=cfg.get("max_time", 40), max_freq=cfg.get("max_freq", 16))
    if cfg.get("noise", False):
        S = aug_gaussian_noise(S, rng, cfg.get("noise_sigma", 0.05))
    return S.astype(np.float32)


# ----------------------------------------------------------------------------
# Dataset de PyTorch (solo si torch está disponible)
# ----------------------------------------------------------------------------
try:
    import torch
    from torch.utils.data import Dataset

    class SpectrogramDataset(Dataset):
        """Devuelve (1, 128, T) ya estandarizado, con augmentation opcional en train.

        X: (N,128,T) float32 ya estandarizado (MelStandardizer.transform).
        y: (N,) int64. aug_cfg: dict o None (None = sin augmentation, para test).
        """
        def __init__(self, X, y, aug_cfg=None, seed=0):
            self.X = np.asarray(X, dtype=np.float32)
            self.y = np.asarray(y, dtype=np.int64)
            self.aug_cfg = aug_cfg
            self.rng = np.random.default_rng(seed)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            S = self.X[i]
            if self.aug_cfg:
                S = apply_augment(S, self.rng, self.aug_cfg)
            return torch.from_numpy(np.ascontiguousarray(S))[None, :, :], int(self.y[i])

    _TORCH_OK = True
except Exception:  # torch no instalado (p.ej. al testear solo los helpers numpy)
    _TORCH_OK = False
