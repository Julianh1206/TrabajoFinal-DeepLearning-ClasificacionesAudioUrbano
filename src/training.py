"""
training.py — Entrenamiento reproducible con validación cruzada 5-fold (folds oficiales).

Protocolo IDÉNTICO para todos los modelos profundos (lo único que cambia es la
arquitectura), que es lo que hace la comparación estadísticamente válida:
    * mismas features cacheadas y misma estandarización por-fold (sin fuga),
    * mismo optimizador (Adam), misma tasa, mismo nº de épocas, mismo batch,
    * misma augmentation, mismas semillas.

run_cv() recorre (semilla × fold), entrena, predice el fold de test y guarda:
    - acc por (modelo, semilla, fold)
    - predicción por clip (cada clip se predice una vez por semilla en su fold de test)
    - curvas de pérdida/acc de entrenamiento
Todo se vuelca a disco para el análisis estadístico posterior.
"""
from __future__ import annotations
import os, json, random, time
from pathlib import Path
import numpy as np


# ----------------------------------------------------------------------------
# Reproducibilidad y dispositivo
# ----------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

def get_device(prefer: str = "auto"):
    import torch
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------
# Config por defecto (cambiar aquí afecta a TODOS los modelos por igual)
# ----------------------------------------------------------------------------
DEFAULT_CFG = dict(
    epochs=60, batch_size=32, lr=1e-3, weight_decay=1e-4,
    optimizer="adam", scheduler="cosine", label_smoothing=0.0,
    num_workers=0, grad_clip=5.0,
    aug=dict(time_shift=True, time_shift_frac=0.5,
             spec_augment=True, n_time=2, n_freq=2, max_time=40, max_freq=16,
             noise=False),
    seeds=(0, 1, 2),
)


# ----------------------------------------------------------------------------
# Un entrenamiento (un modelo profundo, un fold, una semilla)
# ----------------------------------------------------------------------------
def train_deep_one(model_name, X_tr, y_tr, X_te, y_te, cfg, seed, device, num_classes=50,
                   return_model=False, verbose_every=0):
    """Entrena un modelo profundo y evalúa en (X_te, y_te).

    return_model=True añade el modelo entrenado (en CPU) al dict de salida; lo usa
    scripts/train_final.py para guardar los pesos que sirve la API. Si X_te está vacío
    se omite la evaluación (acc=nan). verbose_every=k imprime el progreso cada k épocas.
    Ninguna de las dos opciones cambia el protocolo de entrenamiento.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from data import SpectrogramDataset
    from models import make_model, count_params

    set_seed(seed)
    model = make_model(model_name, num_classes=num_classes).to(device)
    n_par = count_params(model)

    ds_tr = SpectrogramDataset(X_tr, y_tr, aug_cfg=cfg["aug"], seed=seed)
    ds_te = SpectrogramDataset(X_te, y_te, aug_cfg=None, seed=seed)
    g = torch.Generator(); g.manual_seed(seed)
    dl_tr = DataLoader(ds_tr, batch_size=cfg["batch_size"], shuffle=True,
                       num_workers=cfg["num_workers"], drop_last=False, generator=g)
    dl_te = DataLoader(ds_te, batch_size=cfg["batch_size"], shuffle=False,
                       num_workers=cfg["num_workers"])

    crit = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])
    sched = None
    if cfg.get("scheduler") == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])

    history = {"train_loss": [], "train_acc": []}
    for ep in range(cfg["epochs"]):
        model.train()
        tot, correct, loss_sum = 0, 0, 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            if cfg.get("grad_clip"):
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            loss_sum += loss.item() * yb.size(0)
            correct += (out.argmax(1) == yb).sum().item(); tot += yb.size(0)
        if sched: sched.step()
        history["train_loss"].append(loss_sum / tot)
        history["train_acc"].append(correct / tot)
        if verbose_every and ((ep + 1) % verbose_every == 0 or ep == 0):
            print(f"  época {ep+1}/{cfg['epochs']}  loss={loss_sum/tot:.4f}  "
                  f"acc_train={correct/tot:.4f}", flush=True)

    # Evaluación en el fold de test
    model.eval()
    if len(y_te) == 0:
        preds = np.zeros(0, dtype=np.int64)
        probs = np.zeros((0, num_classes), dtype=np.float32)
        acc = float("nan")
    else:
        preds, probs = [], []
        with torch.no_grad():
            for xb, _ in dl_te:
                out = model(xb.to(device))
                probs.append(torch.softmax(out, 1).cpu().numpy())
                preds.append(out.argmax(1).cpu().numpy())
        preds = np.concatenate(preds); probs = np.concatenate(probs)
        acc = float((preds == y_te).mean())
    out = dict(preds=preds, probs=probs, acc=acc, n_params=n_par, history=history)
    if return_model:
        out["model"] = model.cpu()
    return out


# ----------------------------------------------------------------------------
# Baseline ML clásico (un fold) — usa MFCC-stats, no espectrograma
# ----------------------------------------------------------------------------
def train_baseline_one(kind, F_tr, y_tr, F_te, y_te, seed):
    from models import make_baseline
    clf = make_baseline(kind, seed=seed)
    clf.fit(F_tr, y_tr)
    preds = clf.predict(F_te)
    return dict(preds=preds, acc=float((preds == y_te).mean()))


# ----------------------------------------------------------------------------
# Runner de validación cruzada completo
# ----------------------------------------------------------------------------
def run_cv(spec, cache, cfg=None, out_dir=None, device_str="auto", verbose=True):
    """
    spec: dict que describe el modelo:
        {'name':'baseline_svm','type':'baseline','kind':'svm'}
        {'name':'cnn','type':'deep','model':'cnn'}
        {'name':'crnn','type':'deep','model':'crnn'}
    cache: dict de arrays (ver audio.load_cache): logmel, mfcc_stats, labels, folds, filenames
    Guarda y devuelve un dict de resultados. Reanudable: si el .json de un (modelo) ya
    existe en out_dir, lo carga y no reentrena.
    """
    from data import cv_splits, MelStandardizer
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    name = spec["name"]
    out_dir = Path(out_dir) if out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        res_path = out_dir / f"result_{name}.npz"
        if res_path.exists():
            if verbose: print(f"[{name}] ya existe -> se omite ({res_path.name})")
            d = np.load(res_path, allow_pickle=True)
            return {k: d[k] for k in d.files}

    y   = np.asarray(cache["labels"]); folds = np.asarray(cache["folds"])
    fn  = np.asarray(cache["filenames"])
    splits = cv_splits(folds)
    num_classes = int(len(np.unique(y)))

    seeds = cfg["seeds"] if spec["type"] == "deep" else (spec.get("seed", 0),)
    N = len(y)
    # Predicción agrupada de CV, por semilla: cada clip se predice 1 vez por semilla
    pred_by_seed = np.full((len(seeds), N), -1, dtype=np.int64)
    rows = []        # (model, seed, fold, acc, n_params)
    histories = {}
    device = None
    if spec["type"] == "deep":
        device = get_device(device_str)
        if verbose: print(f"[{name}] dispositivo: {device}")

    for si, seed in enumerate(seeds):
        for sp in splits:
            k = sp["test_fold"]; tr, te = sp["train_idx"], sp["test_idx"]
            t0 = time.time()
            if spec["type"] == "deep":
                X = np.asarray(cache["logmel"])
                std = MelStandardizer().fit(X[tr])
                Xtr, Xte = std.transform(X[tr]), std.transform(X[te])
                r = train_deep_one(spec["model"], Xtr, y[tr], Xte, y[te],
                                   cfg, seed, device, num_classes)
                histories[f"seed{seed}_fold{k}"] = r["history"]
                n_par = r["n_params"]
            else:
                F = np.asarray(cache["mfcc_stats"])
                r = train_baseline_one(spec["kind"], F[tr], y[tr], F[te], y[te], seed)
                n_par = 0
            pred_by_seed[si, te] = r["preds"]
            rows.append((name, seed, k, r["acc"], n_par))
            if verbose:
                print(f"[{name}] seed={seed} fold={k} acc={r['acc']:.4f} "
                      f"({time.time()-t0:.1f}s)")

    rows = np.array(rows, dtype=object)
    accs = rows[:, 3].astype(float)
    result = dict(
        name=name, y_true=y, filenames=fn, seeds=np.array(seeds),
        pred_by_seed=pred_by_seed, rows=rows, accs=accs,
        acc_mean=float(accs.mean()), acc_std=float(accs.std(ddof=1)),
        histories=histories, cfg=cfg,
    )
    if out_dir:
        np.savez(out_dir / f"result_{name}.npz", **{
            k: (np.array(v, dtype=object) if isinstance(v, (dict, list)) else v)
            for k, v in result.items()})
        if verbose: print(f"[{name}] guardado -> result_{name}.npz")
    return result
