"""
models.py — Los tres modelos a comparar (ESC-50, 50 clases).

  1) baseline ML clásico : MFCC-stats (40) -> StandardScaler + SVM RBF (scikit-learn).
                           Alternativas: 'logreg', 'rf'. Es el lado "ML" del clásico
                           contraste ML vs DL del curso.
  2) CNN                 : log-Mel (1,128,T) tratado como imagen. Bloques conv + BN +
                           pooling + global average pooling + clasificador.
  3) CRNN                : CNN extrae features locales; una BiLSTM modela la evolución
                           temporal (ritmo/secuencia) que la exploración resaltó como
                           clave (p.ej. clock_tick, footsteps).

CNN y CRNN se definen solo si torch está disponible.
"""
from __future__ import annotations

# ----------------------------------------------------------------------------
# 1) Baseline ML clásico (scikit-learn) sobre MFCC-stats
# ----------------------------------------------------------------------------
def make_baseline(kind: str = "svm", seed: int = 0):
    """Devuelve un estimador sklearn (Pipeline) para las features MFCC (40-dim)."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "svm":
        from sklearn.svm import SVC
        clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=seed)
    elif kind == "logreg":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    elif kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1)
    else:
        raise ValueError(f"baseline desconocido: {kind}")
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


# ----------------------------------------------------------------------------
# 2) y 3) modelos profundos (PyTorch)
# ----------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn

    def _conv_block(cin, cout, pool=(2, 2)):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.MaxPool2d(pool),
        )

    class AudioCNN(nn.Module):
        """CNN 2D sobre log-Mel. Entrada (B,1,128,T). Global avg pooling -> FC."""
        def __init__(self, num_classes=50, p_drop=0.3, widths=(32, 64, 128, 128)):
            super().__init__()
            w = widths
            self.features = nn.Sequential(
                _conv_block(1,    w[0]),   # 128xT   -> 64 x T/2
                _conv_block(w[0], w[1]),   #         -> 32 x T/4
                _conv_block(w[1], w[2]),   #         -> 16 x T/8
                _conv_block(w[2], w[3]),   #         ->  8 x T/16
            )
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Sequential(
                nn.Flatten(), nn.Dropout(p_drop), nn.Linear(w[3], num_classes))

        def forward(self, x):
            x = self.features(x)
            x = self.pool(x)
            return self.classifier(x)

    class AudioCRNN(nn.Module):
        """CNN -> secuencia temporal -> BiLSTM -> FC. Entrada (B,1,128,T)."""
        def __init__(self, num_classes=50, p_drop=0.3, cnn_width=(32, 64, 128),
                     lstm_hidden=128, lstm_layers=1):
            super().__init__()
            w = cnn_width
            # Pooling que reduce frecuencia fuerte y tiempo con moderación.
            self.features = nn.Sequential(
                _conv_block(1,    w[0], pool=(2, 2)),   # 64 x T/2
                _conv_block(w[0], w[1], pool=(2, 2)),   # 32 x T/4
                _conv_block(w[1], w[2], pool=(2, 1)),   # 16 x T/4  (tiempo intacto aquí)
            )
            self.lstm = nn.LSTM(input_size=w[2], hidden_size=lstm_hidden,
                                num_layers=lstm_layers, batch_first=True,
                                bidirectional=True,
                                dropout=p_drop if lstm_layers > 1 else 0.0)
            self.classifier = nn.Sequential(
                nn.Dropout(p_drop), nn.Linear(2 * lstm_hidden, num_classes))

        def forward(self, x):
            x = self.features(x)             # (B, C, F', T')
            x = x.mean(dim=2)                # colapsa frecuencia -> (B, C, T')
            x = x.transpose(1, 2)            # (B, T', C) secuencia temporal
            out, _ = self.lstm(x)            # (B, T', 2*hidden)
            out = out.mean(dim=1)            # pooling temporal medio
            return self.classifier(out)

    def make_model(name: str, num_classes: int = 50, **kw):
        name = name.lower()
        if name == "cnn":
            return AudioCNN(num_classes=num_classes, **kw)
        if name == "crnn":
            return AudioCRNN(num_classes=num_classes, **kw)
        raise ValueError(f"modelo profundo desconocido: {name}")

    def count_params(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    _TORCH_OK = True
except Exception:
    _TORCH_OK = False
