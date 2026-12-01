import time
import numpy as np
import torch

from . import config
from .gradcam import gradcam, render
from .model_loader import Bundle, INFER_LOCK
from .preprocessing import model_view, to_array


def predict(bundle: Bundle, img):
    view = model_view(img, bundle.pipeline)
    x = torch.from_numpy(to_array(view)).unsqueeze(0)
    t0 = time.perf_counter()
    with INFER_LOCK, torch.no_grad():
        probs = bundle.model(x).softmax(1)[0].numpy()
    ms = (time.perf_counter() - t0) * 1000
    order = np.argsort(-probs)
    names = bundle.class_names
    return dict(
        predicted_class=names[order[0]], confidence=float(probs[order[0]]),
        low_confidence=bool(probs[order[0]] < config.CONF_THRESHOLD),
        predictions=[dict(cls=names[i], probability=float(probs[i])) for i in order[:3]],
        all_probabilities={names[i]: float(probs[i]) for i in range(len(names))},
        explanation_available=bundle.can_explain,
        model=dict(tag=bundle.tag, arch=bundle.arch), inference_ms=ms,
    )


def explain(bundle: Bundle, img, target_class=None):
    if not bundle.can_explain:
        raise RuntimeError("Grad-CAM is not available for this model.")
    names = bundle.class_names
    target = names.index(target_class) if target_class else None
    view = model_view(img, bundle.pipeline)
    x = torch.from_numpy(to_array(view)).unsqueeze(0)
    t0 = time.perf_counter()
    with INFER_LOCK:
        cam, probs, t = gradcam(bundle.model, x, target)
    ms = (time.perf_counter() - t0) * 1000
    orig, overlay, heat = render(view, cam)
    pred = int(np.argmax(probs))
    return dict(predicted_class=names[pred], explained_class=names[t], confidence=float(probs[pred]),
                original_image=orig, heatmap_overlay=overlay, heatmap_only=heat, method="Grad-CAM",
                model=dict(tag=bundle.tag, arch=bundle.arch), inference_ms=ms)
