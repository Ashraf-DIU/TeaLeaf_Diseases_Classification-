import base64
import io
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def gradcam(model, x, target=None):
    """Grad-CAM on model.cam_layer(); x: (1,3,H,W) tensor. Returns (cam HxW in [0,1], probs (C,), target index)."""
    layer = model.cam_layer()
    if layer is None:
        raise RuntimeError("This model has no convolutional layer for Grad-CAM.")
    store = {}

    def fwd_hook(m, i, o):
        store["a"] = o
        o.register_hook(lambda g: store.__setitem__("g", g))

    h = layer.register_forward_hook(fwd_hook)
    try:
        model.eval()
        with torch.enable_grad():
            out = model(x)
            t = int(out.argmax(1).item()) if target is None else int(target)
            model.zero_grad(set_to_none=True)
            out[0, t].backward()
    finally:
        h.remove()
    a, g = store["a"].detach(), store["g"].detach()
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), out.detach().softmax(1)[0].cpu().numpy(), t


def _jet(v):
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], -1)


def to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def render(view: Image.Image, cam: np.ndarray, alpha: float = 0.45):
    heat = (_jet(cam) * 255).astype(np.uint8)
    base = np.asarray(view.convert("RGB"), dtype=np.float32)
    overlay = (base * (1 - alpha) + heat * alpha).astype(np.uint8)
    return to_data_url(view), to_data_url(Image.fromarray(overlay)), to_data_url(Image.fromarray(heat))
