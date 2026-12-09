"""
inference.py — Predicción sobre un audio cualquiera con los modelos de output/models.

Pensado para la API de demostración, pero se puede usar solo:

    from inference import SoundAnalyzer
    an = SoundAnalyzer(PROJECT_DIR)
    res = an.analyze(open("perro.wav", "rb").read())

Qué hace con un audio:
  1. Lo lleva a 16 kHz mono con la MISMA función del entrenamiento (audio.py).
  2. Lo parte en ventanas de 5 s (salto 2.5 s); un audio más corto se rellena con
     silencio, como los clips de ESC-50. Las ventanas en silencio se ignoran.
  3. Cada modelo predice cada ventana; la predicción del audio completo es el
     promedio de probabilidades de las ventanas con sonido.
  4. Grad-CAM de la CNN: qué zonas tiempo-frecuencia empujaron la decisión.
  5. "Evidencia": cómo le fue a cada modelo con la clase predicha en la validación
     cruzada 5-fold (output/results/result_*200.npz): precisión, recall y confusiones.
"""
from __future__ import annotations
import io, json, base64, math
from pathlib import Path
import numpy as np

import audio
from audio import SR, log_mel_db, mfcc

WIN_SEC = 5.0
HOP_SEC = 2.5
N_FRAMES = 309
SILENCE_DBFS = -60.0           # ventanas por debajo de este RMS se consideran silencio
MAX_SECONDS = 60.0             # límite de duración que se analiza

MODEL_LABELS = {"svm": "SVM (MFCC)", "cnn": "CNN", "crnn": "CRNN"}
RESULT_FILES = {"svm": "result_baseline_svm200.npz",
                "cnn": "result_cnn200.npz",
                "crnn": "result_crnn200.npz"}

# Macro-categorías oficiales de ESC-50 (10 clases cada una, en orden de target)
MACRO = ["Animales", "Paisajes naturales y agua", "Humanos (no habla)",
         "Domésticos / interiores", "Urbanos / exteriores"]


def _dbfs(x):
    return float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12))


# ----------------------------------------------------------------------------
# Evidencia de la validación cruzada
# ----------------------------------------------------------------------------
def _cv_evidence(results_dir: Path, classes):
    """Por modelo: accuracy global, IC95 bootstrap, y por clase precisión/recall/confusiones.
    Agrupa todas las semillas (cada clip se predijo una vez por semilla)."""
    import stats
    C = len(classes)
    ev, pooled = {}, {}
    for key, fname in RESULT_FILES.items():
        p = results_dir / fname
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        y = np.asarray(d["y_true"]); P = np.asarray(d["pred_by_seed"])
        yy = np.tile(y, P.shape[0]); pp = P.reshape(-1)
        cm = np.zeros((C, C), dtype=np.int64)
        np.add.at(cm, (yy, pp), 1)
        per_class = []
        for c in range(C):
            tp = cm[c, c]; support = cm[c].sum(); predicted = cm[:, c].sum()
            conf_out = [(classes[j], int(cm[c, j])) for j in np.argsort(-cm[c]) if j != c and cm[c, j] > 0][:3]
            conf_in = [(classes[i], int(cm[i, c])) for i in np.argsort(-cm[:, c]) if i != c and cm[i, c] > 0][:3]
            per_class.append(dict(
                recall=float(tp / support) if support else None,
                precision=float(tp / predicted) if predicted else None,
                confused_as=[{"clase": n, "veces": k} for n, k in conf_out],
                mistaken_from=[{"clase": n, "veces": k} for n, k in conf_in],
                n_eval=int(support)))
        seed_accs = [(P[s] == y).mean() for s in range(P.shape[0])]
        acc, lo, hi = stats.bootstrap_ci(y, P[0])
        ev[key] = dict(acc_mean=float(np.mean(seed_accs)),
                       acc_seeds=[float(a) for a in seed_accs],
                       ci95_seed0=[lo, hi], n_seeds=int(P.shape[0]),
                       per_class=per_class)
        pooled[key] = (y, P[0])
    # McNemar pareado (semilla 0) + Holm, como en 004b
    pairs, pvals = [], []
    keys = [k for k in ("cnn", "crnn", "svm") if k in pooled]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            r = stats.mcnemar_test(pooled[a][0], pooled[a][1], pooled[b][1])
            pairs.append(dict(a=a, b=b, a_ok_b_fail=r["b"], a_fail_b_ok=r["c"], p=r["p"]))
            pvals.append(r["p"])
    if pvals:
        for pr, h in zip(pairs, stats.holm_correction(pvals)):
            pr.update(p_holm=h["p_adj"], significativo=h["reject"])
    return ev, pairs


# ----------------------------------------------------------------------------
# Analizador
# ----------------------------------------------------------------------------
class SoundAnalyzer:
    def __init__(self, project_dir, device="cpu"):
        import torch
        from models import make_model
        self.torch = torch
        self.project_dir = Path(project_dir)
        mdir = self.project_dir / "output" / "models"
        meta_path = mdir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"No hay modelos en {mdir}. Corre primero: python scripts/train_final.py")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.classes = self.meta["classes"]
        self.holdout = self.meta.get("holdout_fold", 0)
        self.device = torch.device(device)

        self.models, self.std = {}, {}
        for name in ("cnn", "crnn"):
            f = mdir / f"{name}.pt"
            if f.exists():
                ck = torch.load(f, map_location="cpu", weights_only=True)
                m = make_model(name, num_classes=ck["num_classes"])
                m.load_state_dict(ck["state_dict"]); m.eval().to(self.device)
                self.models[name] = m
                self.std[name] = (np.asarray(ck["std_mean"], np.float32),
                                  np.asarray(ck["std_std"], np.float32))
        self.svm = None
        if (mdir / "svm.joblib").exists():
            import joblib
            self.svm = joblib.load(mdir / "svm.joblib")
        if "cnn" in self.models:
            # Grad-CAM: activaciones de la última ReLU del 4º bloque conv (16 x T/8)
            self.models["cnn"].features[3][5].inplace = False

        self.available = [k for k in ("svm", "cnn", "crnn")
                          if (k == "svm" and self.svm is not None) or k in self.models]
        self.evidence, self.mcnemar = _cv_evidence(
            self.project_dir / "output" / "results", self.classes)

        # metadatos de ESC-50 (para reconocer clips del dataset y listar ejemplos)
        self.esc = {}
        csv = self.project_dir / "data" / "ESC-50-master" / "meta" / "esc50.csv"
        if csv.exists():
            import pandas as pd
            for r in pd.read_csv(csv).itertuples():
                self.esc[r.filename] = dict(fold=int(r.fold), target=int(r.target),
                                            category=str(r.category))

    # ------------------------------------------------------------------ info
    def summary(self):
        models = {}
        for k in self.available:
            m = self.meta.get("models", {}).get(k, {})
            e = self.evidence.get(k, {})
            models[k] = dict(nombre=MODEL_LABELS[k], n_params=m.get("n_params"),
                             holdout_acc=m.get("holdout_acc"), epochs=m.get("epochs"),
                             cv_acc=e.get("acc_mean"), cv_ci95=e.get("ci95_seed0"),
                             cv_seeds=e.get("n_seeds"))
        return dict(classes=self.classes, holdout_fold=self.holdout, models=models,
                    mcnemar=self.mcnemar, macro=MACRO,
                    window_sec=WIN_SEC, hop_sec=HOP_SEC, sr=SR)

    def examples(self, per_class=1):
        """Clips del fold reservado (nunca vistos por los modelos servidos)."""
        if not self.holdout:
            return []
        audio_dir = self.project_dir / "data" / "ESC-50-master" / "audio"
        seen, out = {}, []
        for fn, r in sorted(self.esc.items()):
            if r["fold"] != self.holdout or seen.get(r["target"], 0) >= per_class:
                continue
            if (audio_dir / fn).exists():
                seen[r["target"]] = seen.get(r["target"], 0) + 1
                out.append(dict(filename=fn, clase=r["category"], target=r["target"],
                                macro=MACRO[r["target"] // 10]))
        return sorted(out, key=lambda d: d["target"])

    # ------------------------------------------------------------- análisis
    def _windows(self, wav):
        win, hop = int(WIN_SEC * SR), int(HOP_SEC * SR)
        if len(wav) <= win:
            return [(0.0, np.pad(wav, (0, win - len(wav))))]
        starts = list(range(0, len(wav) - win + 1, hop))
        if starts[-1] + win < len(wav):          # que el final también quede cubierto
            starts.append(len(wav) - win)
        return [(s / SR, wav[s:s + win]) for s in starts]

    def _logmel(self, w):
        S = log_mel_db(w).T
        if S.shape[1] < N_FRAMES:
            S = np.concatenate([S, np.full((S.shape[0], N_FRAMES - S.shape[1]), S.min(),
                                           np.float32)], axis=1)
        return np.ascontiguousarray(S[:, :N_FRAMES], np.float32)

    def _deep_probs(self, name, S_batch):
        torch = self.torch
        mean, std = self.std[name]
        x = torch.from_numpy(((S_batch - mean) / std).astype(np.float32))[:, None].to(self.device)
        with torch.no_grad():
            return torch.softmax(self.models[name](x), 1).cpu().numpy()

    def _gradcam(self, S, cls):
        """Grad-CAM (Selvaraju et al., 2017) de la CNN para la clase `cls`. -> (128, 309) en [0,1]."""
        torch = self.torch
        m = self.models["cnn"]; mean, std = self.std["cnn"]
        store = {}
        def fwd_hook(_, __, out):
            store["act"] = out
            out.register_hook(lambda g: store.__setitem__("grad", g))
        h = m.features[3][5].register_forward_hook(fwd_hook)
        try:
            z = ((S[None] - mean) / std).astype(np.float32)          # (1, 128, T)
            x = torch.from_numpy(z)[None].to(self.device)            # (1, 1, 128, T)
            m.zero_grad()
            m(x)[0, cls].backward()
        finally:
            h.remove()
        A, G = store["act"][0], store["grad"][0]                   # (C, F', T')
        cam = torch.relu((G.mean(dim=(1, 2))[:, None, None] * A).sum(0))
        cam = torch.nn.functional.interpolate(cam[None, None], size=S.shape,
                                              mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        return cam / cam.max() if cam.max() > 0 else cam

    def analyze(self, wav_bytes: bytes, filename: str | None = None, top_k=5):
        wav = audio.load_wav_16k_mono(io.BytesIO(wav_bytes))
        dur = len(wav) / SR
        truncated = dur > MAX_SECONDS
        if truncated:
            wav = wav[:int(MAX_SECONDS * SR)]
        if len(wav) < SR // 4:
            raise ValueError("El audio dura menos de 0.25 s.")

        wins = self._windows(wav)
        active = [i for i, (_, w) in enumerate(wins) if _dbfs(w) > SILENCE_DBFS]
        silent = not active
        if silent:
            active = list(range(len(wins)))          # se analiza igual, con aviso
        S_all = np.stack([self._logmel(w) for _, w in wins])

        # --- probabilidades por modelo y por ventana
        probs = {}
        if self.svm is not None:
            F = np.stack([np.concatenate([m.mean(0), m.std(0)]) for m in
                          (mfcc(w) for _, w in wins)]).astype(np.float32)
            p = np.zeros((len(wins), len(self.classes)), np.float32)
            p[:, self.svm.classes_] = self.svm.predict_proba(F)
            probs["svm"] = p
        for name in self.models:
            probs[name] = self._deep_probs(name, S_all)

        main = "cnn" if "cnn" in probs else self.available[0]
        out_models = {}
        for k, P in probs.items():
            clip = P[active].mean(0)
            order = np.argsort(-clip)[:top_k]
            ent = float(-(clip * np.log(clip + 1e-12)).sum() / math.log(len(clip)))
            out_models[k] = dict(
                nombre=MODEL_LABELS[k],
                top=[dict(clase=self.classes[i], target=int(i), prob=float(clip[i]),
                          macro=MACRO[i // 10]) for i in order],
                entropia=ent)
        pred = int(np.argmax(probs[main][active].mean(0)))
        top1 = out_models[main]["top"][0]["prob"]
        ent = out_models[main]["entropia"]
        tops = {k: v["top"][0]["clase"] for k, v in out_models.items()}

        # --- veredicto
        if silent:
            certeza = "silencio"
        elif top1 >= 0.6 and ent < 0.35:
            certeza = "alta"
        elif top1 >= 0.35:
            certeza = "media"
        else:
            certeza = "baja"

        # --- evidencia de CV para la clase predicha
        evid = {k: dict(**self.evidence[k]["per_class"][pred], acc_global=self.evidence[k]["acc_mean"])
                for k in out_models if k in self.evidence}

        # --- línea de tiempo (una fila por ventana)
        timeline = []
        for i, (t0, w) in enumerate(wins):
            p = probs[main][i]; j = int(np.argmax(p))
            timeline.append(dict(inicio=round(t0, 2), fin=round(min(t0 + WIN_SEC, len(wav) / SR), 2),
                                 clase=self.classes[j], prob=float(p[j]),
                                 silencio=i not in active or silent,
                                 nivel_dbfs=round(_dbfs(w), 1)))

        # --- figura: espectrograma completo + Grad-CAM
        figura = self._figure(wav, wins, S_all, active, pred) if "cnn" in self.models else None

        # --- ¿es un clip de ESC-50?
        dataset = None
        if filename and Path(filename).name in self.esc:
            r = self.esc[Path(filename).name]
            dataset = dict(clase_real=r["category"], fold=r["fold"],
                           nunca_visto=(r["fold"] == self.holdout),
                           acierto={k: v["top"][0]["target"] == r["target"]
                                    for k, v in out_models.items()})

        return dict(
            prediccion=dict(clase=self.classes[pred], target=pred, macro=MACRO[pred // 10],
                            modelo=MODEL_LABELS[main], prob=top1, certeza=certeza,
                            acuerdo=len(set(tops.values())) == 1, tops=tops),
            modelos=out_models, evidencia=evid, timeline=timeline, figura=figura,
            dataset=dataset,
            audio=dict(duracion=round(dur, 2), analizado=round(len(wav) / SR, 2),
                       truncado=truncated, ventanas=len(wins),
                       ventanas_con_sonido=0 if silent else len(active),
                       nivel_dbfs=round(_dbfs(wav), 1),
                       pico=float(np.abs(wav).max()),
                       recorte=float((np.abs(wav) > 0.999).mean())))

    # ------------------------------------------------------------- figura
    def _figure(self, wav, wins, S_all, active, cls):
        """PNG (base64) con el log-Mel completo y el Grad-CAM de la clase predicha encima."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        S_full = log_mel_db(wav).T                                    # (128, T_total)
        T = S_full.shape[1]
        cam_sum = np.zeros_like(S_full); cnt = np.zeros(T, np.float32)
        hop_frames = audio.FRAME_STEP
        pcls = self._deep_probs("cnn", S_all)[:, cls]
        for i, (t0, _) in enumerate(wins):
            if i not in active:
                continue
            f0 = int(round(t0 * SR / hop_frames))
            n = min(N_FRAMES, T - f0)
            if n <= 0:
                continue
            cam = self._gradcam(S_all[i], cls)[:, :n]
            cam_sum[:, f0:f0 + n] += cam * pcls[i]
            cnt[f0:f0 + n] += 1
        cam_full = np.divide(cam_sum, np.maximum(cnt, 1)[None, :])
        if cam_full.max() > 0:
            cam_full /= cam_full.max()

        dur = len(wav) / SR
        ext = [0, dur, 0, S_full.shape[0]]
        vmax = S_full.max(); vmin = vmax - 80
        fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, dpi=110)
        fig.patch.set_alpha(0)
        for ax in axes:
            ax.imshow(S_full, origin="lower", aspect="auto", extent=ext, cmap="magma",
                      vmin=vmin, vmax=vmax)
            ax.set_ylabel("banda Mel")
            ax.tick_params(colors="#555"); [s.set_color("#bbb") for s in ax.spines.values()]
        axes[0].set_title("Espectrograma log-Mel (lo que ven la CNN y la CRNN)", fontsize=10, loc="left")
        axes[1].imshow(S_full, origin="lower", aspect="auto", extent=ext, cmap="gray",
                       vmin=vmin, vmax=vmax)
        axes[1].imshow(np.ma.masked_less(cam_full, 0.15), origin="lower", aspect="auto",
                       extent=ext, cmap="jet", alpha=0.55, vmin=0, vmax=1)
        axes[1].set_title(f"Grad-CAM de la CNN para «{self.classes[cls]}»: zonas que más pesaron",
                          fontsize=10, loc="left")
        axes[1].set_xlabel("tiempo (s)")
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, format="png", transparent=True); plt.close(fig)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
