"""
audio.py — Preprocesamiento de audio para ESC-50 (Trabajo Final · Deep Learning UNAL 2026-2)

Replica EXACTAMENTE los parámetros fijados en `001_exploracion.ipynb`, pero sin
depender de TensorFlow ni librosa: solo numpy + scipy (ya presentes en el entorno).

Convenciones (idénticas a la exploración):
    SR = 16 kHz, mono
    STFT: frame_length=1024 (~64 ms), frame_step=256 (~16 ms, 75% solape), Hann periódica
    Mel : 128 bandas, 20–8000 Hz, fórmula HTK (mel = 2595*log10(1+f/700)), filtros
          triangulares SIN normalizar por ancho de banda  → igual que tf.signal.
    Cada clip de 5 s -> espectrograma de 309 frames x 128 bandas.

Salidas que se cachean (en el mismo orden que meta/esc50.csv):
    logmel.npy      (N, 128, 309) float32  -> entrada de CNN / CRNN  (dB de potencia)
    mfcc_stats.npy  (N, 40)       float32  -> features del baseline ML (mean+std de 20 MFCC)
    labels.npy      (N,)          int64    -> target 0..49
    folds.npy       (N,)          int64    -> fold oficial 1..5
    filenames.npy   (N,)          <U...    -> nombre de archivo (trazabilidad)
"""
from __future__ import annotations
from pathlib import Path
from math import gcd
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.fft import dct

# ----------------------------------------------------------------------------
# Parámetros (NO cambiar sin re-generar el cache: romperían la comparabilidad)
# ----------------------------------------------------------------------------
SR           = 16_000
FRAME_LENGTH = 1024
FRAME_STEP   = 256
N_MELS       = 128
N_MFCC       = 20
FMIN         = 20.0
FMAX         = SR / 2          # 8000 Hz
N_FFT_BINS   = FRAME_LENGTH // 2 + 1   # 513
EPS          = 1e-10

# ----------------------------------------------------------------------------
# Lectura de WAV -> señal mono float32 a 16 kHz
# ----------------------------------------------------------------------------
def load_wav_16k_mono(path, target_sr: int = SR) -> np.ndarray:
    """Lee un WAV y devuelve un vector float32 en [-1, 1], mono, a `target_sr`.

    Equivale a `tf.audio.decode_wav` + `resample_poly` de la exploración.
    """
    # acepta una ruta o un objeto tipo archivo (BytesIO), p.ej. un audio subido a la API
    sr, data = wavfile.read(path if hasattr(path, "read") else str(path))
    data = np.asarray(data)
    # A float en [-1, 1] según el tipo original (ESC-50 es PCM int16).
    if data.dtype == np.int16:
        x = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        x = (data.astype(np.float32) - 128.0) / 128.0
    else:  # ya es float
        x = data.astype(np.float32)
    if x.ndim > 1:                      # estéreo -> mono
        x = x.mean(axis=1)
    if sr != target_sr:                 # resample polifásico (idéntico a la exploración)
        g = gcd(sr, target_sr)
        x = resample_poly(x, up=target_sr // g, down=sr // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


# ----------------------------------------------------------------------------
# STFT (framing + Hann periódica + rfft) — equivalente a tf.signal.stft
# ----------------------------------------------------------------------------
def _hann_periodic(n: int) -> np.ndarray:
    # periodic=True (como tf.signal.hann_window), NO la simétrica de np.hanning
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)).astype(np.float32)

_HANN = _hann_periodic(FRAME_LENGTH)

def _frame(x: np.ndarray, frame_length: int, frame_step: int) -> np.ndarray:
    """Divide la señal en marcos solapados. Descarta el resto final (como tf)."""
    n = 1 + (len(x) - frame_length) // frame_step if len(x) >= frame_length else 0
    if n <= 0:
        return np.zeros((0, frame_length), dtype=np.float32)
    idx = np.arange(frame_length)[None, :] + frame_step * np.arange(n)[:, None]
    return x[idx]

def stft_magnitude(wav: np.ndarray) -> np.ndarray:
    """|STFT|. Devuelve (frames, 513)."""
    frames = _frame(wav, FRAME_LENGTH, FRAME_STEP) * _HANN
    spec = np.fft.rfft(frames, n=FRAME_LENGTH, axis=-1)
    return np.abs(spec).astype(np.float32)


# ----------------------------------------------------------------------------
# Banco de filtros Mel (HTK, sin normalizar) — equivalente a
# tf.signal.linear_to_mel_weight_matrix(lower=20, upper=8000, n_mels=128)
# ----------------------------------------------------------------------------
def _hz_to_mel(f):  return 2595.0 * np.log10(1.0 + f / 700.0)
def _mel_to_hz(m):  return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

def _mel_filterbank(n_mels=N_MELS, n_bins=N_FFT_BINS, sr=SR,
                    fmin=FMIN, fmax=FMAX) -> np.ndarray:
    """Matriz (n_bins, n_mels) de filtros triangulares. Igual convención que tf.signal."""
    bin_freqs = np.linspace(0.0, sr / 2.0, n_bins)                 # frecuencia de cada bin
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)                                   # bordes en Hz
    fb = np.zeros((n_bins, n_mels), dtype=np.float32)
    for m in range(1, n_mels + 1):
        lo, ce, hi = hz_pts[m - 1], hz_pts[m], hz_pts[m + 1]
        lower = (bin_freqs - lo) / (ce - lo + EPS)                 # rampa de subida
        upper = (hi - bin_freqs) / (hi - ce + EPS)                 # rampa de bajada
        fb[:, m - 1] = np.clip(np.minimum(lower, upper), 0.0, None)
    return fb

_MEL_FB = _mel_filterbank()

def mel_power(wav: np.ndarray) -> np.ndarray:
    """Espectrograma Mel de potencia. (frames, 128). = |STFT|^2 @ mel_fb (como la exploración)."""
    mag = stft_magnitude(wav)
    return (mag ** 2) @ _MEL_FB

def log_mel_db(wav: np.ndarray) -> np.ndarray:
    """log-Mel de potencia en dB absolutos: 10*log10(mel). (frames, 128).

    OJO: a diferencia de la función de *visualización* de la exploración, aquí NO se
    resta el máximo por clip. Conservar los dB absolutos preserva la información de
    volumen; la estandarización por-fold (sin fuga) se hace luego en el entrenamiento.
    """
    return (10.0 * np.log10(np.maximum(mel_power(wav), EPS))).astype(np.float32)

def mfcc(wav: np.ndarray, n_mfcc: int = N_MFCC) -> np.ndarray:
    """MFCC (frames, n_mfcc) vía DCT-II ortonormal del log-Mel natural (como tf)."""
    log_mel = np.log(mel_power(wav) + 1e-6)
    coeffs = dct(log_mel, type=2, norm="ortho", axis=-1)
    return coeffs[:, :n_mfcc].astype(np.float32)


# ----------------------------------------------------------------------------
# Representaciones por clip
# ----------------------------------------------------------------------------
def wav_to_logmel(path, n_frames: int = 309) -> np.ndarray:
    """(128, n_frames) para entrada de CNN/CRNN. Recorta/rellena a n_frames por robustez."""
    S = log_mel_db(load_wav_16k_mono(path)).T          # (128, T)
    if S.shape[1] >= n_frames:
        S = S[:, :n_frames]
    else:                                              # relleno con el piso (dB mínimo)
        pad = np.full((S.shape[0], n_frames - S.shape[1]), S.min(), dtype=np.float32)
        S = np.concatenate([S, pad], axis=1)
    return np.ascontiguousarray(S, dtype=np.float32)

def wav_to_mfcc_stats(path) -> np.ndarray:
    """(40,) = [mean(20), std(20)] de los MFCC en el tiempo. Feature del baseline ML."""
    mf = mfcc(load_wav_16k_mono(path))                 # (T, 20)
    return np.concatenate([mf.mean(0), mf.std(0)]).astype(np.float32)


# ----------------------------------------------------------------------------
# Generación del cache completo
# ----------------------------------------------------------------------------
def build_cache(audio_dir, meta_df, out_dir, n_frames: int = 309, verbose: bool = True):
    """Calcula y guarda logmel/mfcc_stats/labels/folds/filenames para todos los clips.

    meta_df debe tener columnas: filename, target, fold (en el orden deseado).
    Devuelve un dict con las rutas .npy creadas.
    """
    audio_dir, out_dir = Path(audio_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(meta_df)
    logmel = np.zeros((n, N_MELS, n_frames), dtype=np.float32)
    mfccst = np.zeros((n, 2 * N_MFCC), dtype=np.float32)
    labels = meta_df["target"].to_numpy(dtype=np.int64)
    folds  = meta_df["fold"].to_numpy(dtype=np.int64)
    fnames = meta_df["filename"].to_numpy().astype("U64")

    it = range(n)
    try:
        from tqdm.auto import tqdm
        it = tqdm(it, total=n, desc="preprocesando")
    except Exception:
        pass
    for i in it:
        p = audio_dir / fnames[i]
        logmel[i] = wav_to_logmel(p, n_frames=n_frames)
        mfccst[i] = wav_to_mfcc_stats(p)

    paths = {
        "logmel":     out_dir / "logmel.npy",
        "mfcc_stats": out_dir / "mfcc_stats.npy",
        "labels":     out_dir / "labels.npy",
        "folds":      out_dir / "folds.npy",
        "filenames":  out_dir / "filenames.npy",
    }
    np.save(paths["logmel"], logmel)
    np.save(paths["mfcc_stats"], mfccst)
    np.save(paths["labels"], labels)
    np.save(paths["folds"], folds)
    np.save(paths["filenames"], fnames)
    if verbose:
        print("Cache guardado en", out_dir)
        print("  logmel    ", logmel.shape, logmel.dtype)
        print("  mfcc_stats", mfccst.shape, mfccst.dtype)
        print("  labels    ", labels.shape, "clases:", len(np.unique(labels)))
        print("  folds     ", dict(zip(*np.unique(folds, return_counts=True))))
    return paths


def load_cache(out_dir):
    """Carga el cache como dict de arrays (logmel via mmap para no gastar RAM)."""
    out_dir = Path(out_dir)
    return {
        "logmel":     np.load(out_dir / "logmel.npy", mmap_mode="r"),
        "mfcc_stats": np.load(out_dir / "mfcc_stats.npy"),
        "labels":     np.load(out_dir / "labels.npy"),
        "folds":      np.load(out_dir / "folds.npy"),
        "filenames":  np.load(out_dir / "filenames.npy"),
    }
