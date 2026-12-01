from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from . import config, model_loader, predictor
from .preprocessing import ImageError, load_image
from .schemas import ExplainResponse, HealthResponse, PredictionResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_loader.get_bundle()          # load once at start-up (a missing model is reported by /health, not a crash)
    yield


app = FastAPI(title="TeaGuard AI API", version="1.0.0", lifespan=lifespan,
              description="Tea-leaf disease classification (6 classes) with Grad-CAM explanations.")
app.add_middleware(CORSMiddleware, allow_origins=config.ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"])


def _bundle_or_503():
    b = model_loader.get_bundle()
    if b is None:
        raise HTTPException(503, "Model is not loaded. Put best_model.pth in the models/ folder.")
    return b


def _read_image(file: UploadFile):
    limit = int(config.MAX_UPLOAD_MB * 1024 * 1024)
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File too large (max {config.MAX_UPLOAD_MB:g} MB).")
    if not data:
        raise HTTPException(400, "Empty file.")
    try:
        return load_image(data)
    except ImageError as e:
        raise HTTPException(415, str(e))


@app.get("/")
def root():
    return {"service": "TeaGuard AI API", "status": "ok", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
def health():
    b = model_loader.get_bundle()
    if b is None:
        return HealthResponse(status="model_not_loaded", model_loaded=False)
    return HealthResponse(status="ok", model_loaded=True, model=dict(tag=b.tag, arch=b.arch), classes=b.class_names,
                          device="cpu", explanation_available=b.can_explain)


@app.get("/classes")
def classes():
    b = _bundle_or_503()
    return {"classes": b.class_names}


@app.post("/predict", response_model=PredictionResponse)
def predict(file: UploadFile = File(...)):
    b = _bundle_or_503()
    return predictor.predict(b, _read_image(file))


@app.post("/explain", response_model=ExplainResponse)
def explain(file: UploadFile = File(...), target_class: Optional[str] = Form(None)):
    b = _bundle_or_503()
    if not b.can_explain:
        raise HTTPException(501, "Grad-CAM is not available for the deployed model type.")
    if target_class and target_class not in b.class_names:
        raise HTTPException(400, f"Unknown class '{target_class}'.")
    return predictor.explain(b, _read_image(file), target_class)
