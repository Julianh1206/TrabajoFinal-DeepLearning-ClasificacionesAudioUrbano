"""
stats.py — Comparación estadística de modelos bajo validación cruzada 5-fold.

Herramientas (sin statsmodels; solo numpy/scipy/sklearn):
  * tabla de accuracy por fold (media ± desv) y por semilla,
  * IC 95% por bootstrap sobre clips (cada clip predicho 1 vez en su fold),
  * test de McNemar pareado sobre las predicciones agrupadas de CV (exacto o chi2),
  * Wilcoxon de rangos con signo y t-test pareado sobre las 5 accuracies por fold,
  * corrección de Holm para comparaciones múltiples,
  * matriz de confusión y pares más confundidos.

Convención: todos los modelos se evalúan sobre los MISMOS clips/folds, así que las
predicciones están alineadas por índice de clip -> los tests pareados son válidos.
"""
from __future__ import annotations
import numpy as np
from scipy import stats as sstats


# ----------------------------------------------------------------------------
# Resúmenes de accuracy
# ----------------------------------------------------------------------------
def fold_accuracies(result):
    """Devuelve dict seed -> {fold: acc} a partir de result['rows']."""
    rows = result["rows"]
    out = {}
    for name, seed, fold, acc, npar in rows:
        out.setdefault(int(seed), {})[int(fold)] = float(acc)
    return out

def per_seed_cv_accuracy(result):
    """Accuracy agrupada de CV por semilla (predicción única por clip)."""
    y = np.asarray(result["y_true"]); P = np.asarray(result["pred_by_seed"])
    return np.array([(P[s] == y).mean() for s in range(P.shape[0])], dtype=float)

def pooled_preds(result, seed_index=0):
    """Predicción agrupada de CV para una semilla (la 0 por defecto)."""
    return np.asarray(result["pred_by_seed"])[seed_index]


# ----------------------------------------------------------------------------
# IC 95% por bootstrap sobre clips
# ----------------------------------------------------------------------------
def bootstrap_ci(y_true, y_pred, n_boot=2000, alpha=0.05, seed=0):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true); correct = (y_true == y_pred).astype(float)
    accs = np.array([correct[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(accs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(correct.mean()), float(lo), float(hi)


# ----------------------------------------------------------------------------
# McNemar pareado (sobre predicciones agrupadas de CV)
# ----------------------------------------------------------------------------
def mcnemar_test(y_true, pred_a, pred_b):
    """H0: ambos modelos tienen la misma tasa de error. Discordancias b y c."""
    y_true = np.asarray(y_true)
    a_ok = (pred_a == y_true); b_ok = (pred_b == y_true)
    b = int(np.sum(a_ok & ~b_ok))     # A acierta, B falla
    c = int(np.sum(~a_ok & b_ok))     # A falla, B acierta
    n = b + c
    if n == 0:
        return dict(b=b, c=c, stat=0.0, p=1.0, method="sin discordancias")
    if n <= 25:                        # exacto (binomial)
        k = min(b, c)
        p = min(1.0, 2.0 * sstats.binom.cdf(k, n, 0.5))
        return dict(b=b, c=c, stat=float(k), p=float(p), method="exacto (binomial)")
    stat = (abs(b - c) - 1) ** 2 / n   # chi2 con corrección de continuidad
    p = float(sstats.chi2.sf(stat, df=1))
    return dict(b=b, c=c, stat=float(stat), p=p, method="chi2 (continuidad)")


# ----------------------------------------------------------------------------
# Tests pareados sobre las 5 accuracies por fold
# ----------------------------------------------------------------------------
def paired_fold_tests(acc_a, acc_b):
    """acc_a, acc_b: arrays de 5 accuracies (una por fold), pareadas por fold."""
    acc_a, acc_b = np.asarray(acc_a, float), np.asarray(acc_b, float)
    out = {}
    try:
        t, p = sstats.ttest_rel(acc_a, acc_b)
        out["ttest"] = dict(stat=float(t), p=float(p))
    except Exception as e:
        out["ttest"] = dict(stat=np.nan, p=np.nan, error=str(e))
    try:   # Wilcoxon (n pequeño: aviso esperado)
        w, p = sstats.wilcoxon(acc_a, acc_b)
        out["wilcoxon"] = dict(stat=float(w), p=float(p))
    except Exception as e:
        out["wilcoxon"] = dict(stat=np.nan, p=np.nan, error=str(e))
    out["mean_diff"] = float(acc_a.mean() - acc_b.mean())
    return out


# ----------------------------------------------------------------------------
# Corrección de Holm-Bonferroni para comparaciones múltiples
# ----------------------------------------------------------------------------
def holm_correction(pvalues, alpha=0.05):
    """Devuelve lista de dicts {p, p_adj, reject} en el orden de entrada."""
    p = np.asarray(pvalues, float); m = len(p)
    order = np.argsort(p)
    adj = np.empty(m); running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return [dict(p=float(p[i]), p_adj=float(adj[i]), reject=bool(adj[i] < alpha))
            for i in range(m)]


# ----------------------------------------------------------------------------
# Confusión
# ----------------------------------------------------------------------------
def confusion(y_true, y_pred, num_classes=50):
    from sklearn.metrics import confusion_matrix
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

def top_confusions(y_true, y_pred, class_names, k=15):
    """Pares (verdadero, predicho) más frecuentes fuera de la diagonal."""
    cm = confusion(y_true, y_pred, len(class_names))
    pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                pairs.append((class_names[i], class_names[j], int(cm[i, j])))
    return sorted(pairs, key=lambda x: -x[2])[:k]
