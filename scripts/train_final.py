"""
train_final.py — Entrena los modelos que sirve la API de demostración.

La validación cruzada (003/003b) mide qué tan buenos son los modelos, pero no guarda
pesos. Este script entrena UNA vez cada modelo con EXACTAMENTE el mismo protocolo
(mismas features, estandarización por banda ajustada en train, augmentation, Adam,
coseno, épocas) y guarda todo lo necesario para predecir:

    output/models/cnn.pt         pesos + estandarizador + config
    output/models/crnn.pt        pesos + estandarizador + config
    output/models/svm.joblib     Pipeline(StandardScaler + SVC) con probabilidades
    output/models/meta.json      clases, fold reservado, accuracy en ese fold, etc.

Por defecto se RESERVA el fold 5: se entrena con los folds 1-4 y el fold 5 queda como
conjunto "nunca visto" para la demo (y su accuracy debe parecerse a la de CV).
Con --holdout 0 se entrena con los 2000 clips (entonces no hay clips nunca vistos).

Uso (desde la raíz del proyecto):
    python scripts/train_final.py                     # 200 épocas, reserva fold 5
    python scripts/train_final.py --models cnn svm    # solo algunos modelos
    python scripts/train_final.py --epochs 2          # prueba rápida del pipeline
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import audio, training                      # noqa: E402
from data import MelStandardizer            # noqa: E402


def class_names_from_csv(csv_path: Path, n=50):
    import pandas as pd
    meta = pd.read_csv(csv_path)
    names = meta.drop_duplicates("target").set_index("target")["category"]
    return [str(names[i]) for i in range(n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["svm", "cnn", "crnn"],
                    choices=["svm", "cnn", "crnn"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", type=int, default=5,
                    help="fold reservado (1-5); 0 = entrenar con todo")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--features", default=str(PROJECT_DIR / "output" / "features"))
    ap.add_argument("--out", default=str(PROJECT_DIR / "output" / "models"))
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    cache = audio.load_cache(args.features)
    y, folds = np.asarray(cache["labels"]), np.asarray(cache["folds"])
    tr = np.where(folds != args.holdout)[0]
    te = np.where(folds == args.holdout)[0]           # vacío si holdout=0
    classes = class_names_from_csv(PROJECT_DIR / "data" / "ESC-50-master" / "meta" / "esc50.csv")

    cfg = dict(training.DEFAULT_CFG); cfg.update(epochs=args.epochs)
    print(f"Entrenando {args.models} | train={len(tr)} clips, "
          f"reservado fold {args.holdout or '-'} = {len(te)} clips | épocas={args.epochs}")

    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update(classes=classes, holdout_fold=args.holdout, seed=args.seed,
                preprocessing=dict(sr=audio.SR, frame_length=audio.FRAME_LENGTH,
                                   frame_step=audio.FRAME_STEP, n_mels=audio.N_MELS,
                                   n_frames=309, n_mfcc=audio.N_MFCC))
    meta.setdefault("models", {})

    # ---------------- SVM (segundos) ----------------
    if "svm" in args.models:
        import joblib
        from models import make_baseline
        t0 = time.time()
        F = np.asarray(cache["mfcc_stats"])
        clf = make_baseline("svm", seed=args.seed)
        # probability=True solo añade la calibración de Platt para poder mostrar
        # probabilidades; predict() sigue usando la misma función de decisión.
        import warnings
        clf.set_params(clf__probability=True)
        with warnings.catch_warnings():     # sklearn>=1.9 avisa que probability se depreca
            warnings.simplefilter("ignore", FutureWarning)
            clf.fit(F[tr], y[tr])
        acc = float((clf.predict(F[te]) == y[te]).mean()) if len(te) else None
        joblib.dump(clf, out_dir / "svm.joblib")
        meta["models"]["svm"] = dict(file="svm.joblib", holdout_acc=acc,
                                     train_seconds=round(time.time() - t0, 1))
        print(f"[svm] acc fold reservado = {acc}  ({time.time()-t0:.1f}s)")

    # ---------------- CNN / CRNN ----------------
    deep = [m for m in ("cnn", "crnn") if m in args.models]
    if deep:
        import torch
        device = training.get_device(args.device)
        print("dispositivo:", device)
        X = np.asarray(cache["logmel"])
        std = MelStandardizer().fit(X[tr])
        Xtr = std.transform(X[tr])
        Xte = std.transform(X[te]) if len(te) else np.zeros((0,) + X.shape[1:], np.float32)
        for name in deep:
            t0 = time.time()
            print(f"[{name}] entrenando {args.epochs} épocas…", flush=True)
            r = training.train_deep_one(name, Xtr, y[tr], Xte, y[te], cfg, args.seed,
                                        device, num_classes=len(classes),
                                        return_model=True,
                                        verbose_every=max(1, args.epochs // 20))
            acc = None if np.isnan(r["acc"]) else r["acc"]
            torch.save(dict(model_name=name, state_dict=r["model"].state_dict(),
                            std_mean=torch.from_numpy(std.mean), std_std=torch.from_numpy(std.std),
                            num_classes=len(classes), epochs=args.epochs,
                            seed=args.seed, holdout_fold=args.holdout,
                            holdout_acc=acc, history=r["history"]),
                       out_dir / f"{name}.pt")
            meta["models"][name] = dict(file=f"{name}.pt", holdout_acc=acc,
                                        n_params=int(r["n_params"]), epochs=args.epochs,
                                        train_seconds=round(time.time() - t0, 1))
            print(f"[{name}] acc fold reservado = {acc}  ({time.time()-t0:.0f}s)")

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Modelos guardados en", out_dir)


if __name__ == "__main__":
    main()
