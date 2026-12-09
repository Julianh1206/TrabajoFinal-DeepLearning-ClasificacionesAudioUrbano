# Trabajo Final · Clasificación de audio urbano

Deep Learning · Maestría UNAL 2026-2.

Clasificación de sonidos ambientales sobre **ESC-50** (2000 clips, 50 clases
balanceadas, 5 s cada uno) comparando **tres familias de modelos** bajo un protocolo
de evaluación **estadísticamente riguroso**. El preprocesamiento continúa exactamente
el análisis de `homework/001_exploracion.ipynb`.

---

## Objetivo

Decidir, con evidencia estadística y no solo por una diferencia de accuracy, si un
modelo supera a otro en esta tarea. Para que la comparación sea válida, los tres
modelos comparten dataset, folds, preprocesamiento y presupuesto de entrenamiento;
**lo único que cambia es la arquitectura.**

## Los tres modelos

| modelo | entrada | arquitectura | idea |
|---|---|---|---|
| `baseline_svm` | MFCC-stats (40) | StandardScaler + SVM RBF (scikit-learn) | lado "ML clásico" del contraste ML vs DL |
| `cnn` | log-Mel (1,128,309) | CNN 2D + *global average pooling* | el espectrograma como imagen |
| `crnn` | log-Mel (1,128,309) | CNN + BiLSTM | modela el **ritmo/secuencia** temporal |

La elección conecta con el arco del curso: ML vs DL (Semana 1), CNN (Semana 2) y
secuencias RNN/LSTM (Semana 5).

## Preprocesamiento (heredado de `001_exploracion`)

- Resample a **16 kHz** mono.
- STFT: ventana **1024** (~64 ms), salto **256** (~16 ms, 75 % de solape), Hann periódica.
- **log-Mel de 128 bandas**, 20–8000 Hz, fórmula HTK → tensor **128 × 309** por clip.
- **MFCC** de 20 coeficientes; el baseline usa su media y desviación en el tiempo (40-dim).
- Implementado en **numpy/scipy** (sin TensorFlow ni librosa), en `src/audio.py`.

> El log-Mel se guarda en dB absolutos y se **estandariza por fold** (media/desv por
> banda, ajustadas solo con los clips de *train*) → sin fuga de información.

## Protocolo estadístico

- **Validación cruzada 5-fold con los folds oficiales** de ESC-50 (nunca split
  aleatorio): evita la fuga por grabaciones repartidas (tomas A/B/C), tal como advierte
  la exploración. Cada clip se predice exactamente una vez por semilla.
- **Augmentation** (solo train, solo modelos profundos): *time-shift* circular
  (casi obligatorio: los eventos están pegados al inicio) + **SpecAugment**.
- **Varias semillas** (0,1,2) para separar el efecto de la arquitectura del ruido de
  inicialización.
- **Tests pareados** (`src/stats.py`):
  - **McNemar** sobre las predicciones agrupadas de CV (n = 2000 clips): test principal.
  - **Wilcoxon** y **t-test pareado** sobre las 5 accuracies por fold (complementarios).
  - Corrección **Holm-Bonferroni** por las 3 comparaciones.
  - **IC 95 %** por bootstrap sobre clips.

## Cómo ejecutar

Los notebooks se corren **en orden**, desde `homework/` (igual que `001`):

1. **`homework/002_preprocesamiento.ipynb`** — genera el cache en `output/features/`
   (`logmel.npy`, `mfcc_stats.npy`, `labels.npy`, `folds.npy`, `filenames.npy`).
2. **`homework/003_entrenamiento.ipynb`** — entrena los 3 modelos con 5-fold CV y guarda
   `output/results/result_*.npz`. `QUICK=True` para validar rápido; `QUICK=False` para
   los números finales (3 semillas, 60 épocas). Es **reanudable**: si un `.npz` existe,
   se omite.
3. **`homework/004_comparacion_estadistica.ipynb`** — tablas, tests pareados, matriz de
   confusión y figuras.

Usa automáticamente **GPU/MPS** si está disponible (`training.get_device("auto")`).

## Estructura

```
TRABAJO-FINAL/
├── homework/
│   ├── 001_exploracion.ipynb            # exploración (ya existía)
│   ├── 002_preprocesamiento.ipynb       # genera el cache de features
│   ├── 003_entrenamiento.ipynb          # 5-fold CV de los 3 modelos
│   └── 004_comparacion_estadistica.ipynb# comparación estadística
├── src/
│   ├── audio.py      # STFT / log-Mel / MFCC (espejo de 001, en numpy/scipy)
│   ├── data.py       # folds oficiales, estandarización sin fuga, augmentation, Dataset
│   ├── models.py     # baseline SVM, CNN, CRNN
│   ├── training.py   # entrenador reproducible + runner de 5-fold CV
│   └── stats.py      # McNemar, Wilcoxon, t-test, bootstrap, confusión
├── data/ESC-50-master/                  # dataset (audio + meta)
├── output/
│   ├── features/     # cache de features (lo crea 002)
│   └── results/      # métricas y predicciones por modelo (lo crea 003)
└── requeriments.txt
```

## Entorno

Python 3.12 con el `.venv` del curso. **No requiere dependencias nuevas**: usa
`torch`, `scikit-learn`, `scipy`, `numpy`, `pandas`, `matplotlib` y `tqdm`, todas ya en
`requeriments.txt`. El preprocesamiento NO usa TensorFlow ni librosa.
