"""
app.py — API de demostración: clasificación de sonidos ambientales (ESC-50).

Arranque (desde la raíz del proyecto, con el .venv activo):
    python api/app.py                 # http://127.0.0.1:8000  (página)  y  /docs (Swagger)
    python api/app.py --port 8080 --device cuda

Endpoints:
    GET  /                      página de demostración
    GET  /api/info              modelos, accuracy de CV, IC 95 %, McNemar + Holm
    GET  /api/examples          clips del fold reservado (nunca vistos por los modelos)
    GET  /api/examples/{file}   audio WAV de un clip de ejemplo
    POST /api/predict           sube un WAV (campo "file") -> análisis completo en JSON
"""
from __future__ import annotations
import sys, argparse, threading
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from fastapi import FastAPI, File, UploadFile, HTTPException, Query   # noqa: E402
from fastapi.responses import FileResponse                           # noqa: E402
from fastapi.staticfiles import StaticFiles                          # noqa: E402

from inference import SoundAnalyzer                                  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
AUDIO_DIR = PROJECT_DIR / "data" / "ESC-50-master" / "audio"
MAX_BYTES = 25 * 1024 * 1024

app = FastAPI(
    title="Clasificación de sonidos ambientales · ESC-50",
    description="Trabajo final de Deep Learning (UNAL 2026-2). SVM vs CNN vs CRNN sobre "
                "log-Mel / MFCC, con la evidencia estadística de la validación cruzada.",
    version="1.0")

_analyzer: SoundAnalyzer | None = None
_device = "cpu"
_lock = threading.Lock()


def analyzer() -> SoundAnalyzer:
    global _analyzer
    if _analyzer is None:
        try:
            _analyzer = SoundAnalyzer(PROJECT_DIR, device=_device)
        except FileNotFoundError as e:
            raise HTTPException(503, str(e))
    return _analyzer


@app.get("/api/info", summary="Modelos cargados y evidencia estadística")
def info():
    return analyzer().summary()


@app.get("/api/examples", summary="Clips del fold reservado (nunca vistos)")
def examples(per_class: int = Query(1, ge=1, le=8)):
    return analyzer().examples(per_class=per_class)


@app.get("/api/examples/{filename}", summary="Audio de un clip de ejemplo")
def example_audio(filename: str):
    an = analyzer()
    allowed = {e["filename"] for e in an.examples(per_class=8)}
    if filename not in allowed:                     # solo clips del fold reservado
        raise HTTPException(404, "Clip no disponible")
    return FileResponse(AUDIO_DIR / filename, media_type="audio/wav")


@app.post("/api/predict", summary="Clasifica un audio WAV")
def predict(file: UploadFile = File(..., description="Audio WAV (cualquier frecuencia, mono o estéreo)")):
    # función síncrona: FastAPI la corre en un hilo aparte y no bloquea el servidor
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "El archivo supera 25 MB.")
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise HTTPException(415, "Solo se aceptan archivos WAV. La página web convierte "
                                 "MP3/OGG/M4A y las grabaciones del micrófono a WAV.")
    an = analyzer()
    try:
        with _lock:                                  # un análisis a la vez (Grad-CAM usa hooks)
            return an.analyze(data, filename=file.filename)
    except ValueError as e:
        raise HTTPException(422, str(e))


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cpu",
                    help="cpu basta para inferencia; cuda también funciona")
    a = ap.parse_args()
    _device = a.device
    analyzer()                                       # carga los modelos al arrancar
    print(f"\n  Demo:    http://{a.host}:{a.port}\n  Swagger: http://{a.host}:{a.port}/docs\n")
    uvicorn.run(app, host=a.host, port=a.port)
