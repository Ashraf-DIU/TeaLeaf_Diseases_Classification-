from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict


class ClassProbability(BaseModel):
    cls: str
    probability: float


class ModelInfo(BaseModel):
    tag: str
    arch: str


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    predicted_class: str
    confidence: float
    low_confidence: bool
    predictions: List[ClassProbability]          # top-3
    all_probabilities: Dict[str, float]
    explanation_available: bool
    model: ModelInfo
    inference_ms: float


class ExplainResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    predicted_class: str
    explained_class: str
    confidence: float
    original_image: str                          # data URL (PNG), 224x224 as seen by the model
    heatmap_overlay: str                         # data URL (PNG), Grad-CAM overlay
    heatmap_only: str                            # data URL (PNG), colour map only
    method: str
    model: ModelInfo
    inference_ms: float


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: str
    model_loaded: bool
    model: Optional[ModelInfo] = None
    classes: List[str] = []
    device: str = "cpu"
    explanation_available: bool = False
