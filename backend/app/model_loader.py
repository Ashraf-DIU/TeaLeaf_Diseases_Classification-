import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import torch

from . import config
from .tea_models import build_model

_lock = threading.Lock()
INFER_LOCK = threading.Lock()          # one inference at a time: the model + Grad-CAM hooks are not thread-safe


@dataclass
class Bundle:
    model: torch.nn.Module
    class_names: List[str]
    arch: str
    tag: str
    cfg: dict = field(default_factory=dict)

    @property
    def pipeline(self) -> dict:
        return self.cfg.get("pipeline")           # None -> legacy preprocessing

    @property
    def can_explain(self) -> bool:
        return hasattr(self.model, "cam_layer") and self.model.cam_layer() is not None


_bundle: Optional[Bundle] = None


def load_bundle(model_dir: Path = config.MODEL_DIR) -> Bundle:
    torch.set_num_threads(config.TORCH_THREADS)
    ck = torch.load(Path(model_dir) / "best_model.pth", map_location="cpu", weights_only=True)
    names = ck["class_names"]
    model = build_model(ck["arch"], len(names), pretrained=False)     # no download: weights come from the checkpoint
    model.load_state_dict(ck["state_dict"])
    model.eval()
    cfg_path = Path(model_dir) / "model_config.json"
    cfg = json.load(open(cfg_path)) if cfg_path.exists() else {}
    return Bundle(model, names, ck["arch"], ck.get("tag", ck["arch"]), cfg)


def get_bundle() -> Optional[Bundle]:
    global _bundle
    with _lock:
        if _bundle is None:
            try:
                _bundle = load_bundle()
            except Exception as e:           # pragma: no cover
                print("MODEL LOAD FAILED:", repr(e))
                return None
        return _bundle
