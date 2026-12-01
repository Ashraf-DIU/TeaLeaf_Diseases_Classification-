"""Exactly mirrors the training/evaluation pipeline (see model_config.json -> preprocessing_steps)."""
import io
import numpy as np
from PIL import Image, UnidentifiedImageError
from . import config
from .tea_preprocess import LEGACY_PIPE, preprocess_image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS


class ImageError(ValueError):
    pass


def load_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()                                   # integrity check
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > config.MAX_IMAGE_PIXELS:
            raise ImageError("Image is too large.")
        return img.convert("RGB")
    except ImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise ImageError("The uploaded file is not a valid image (use JPG, PNG or WEBP).")


def model_view(img: Image.Image, pipe=None) -> Image.Image:
    """Apply the SAME preprocessing pipeline as in training (model_config.json -> pipeline), then resize to the network input.
    Legacy checkpoints (no pipeline in the config) use the old squash-to-256 path."""
    pipe = dict(pipe or LEGACY_PIPE)
    pipe["bg_fill"] = tuple(pipe.get("bg_fill", (235, 235, 235)))
    out, _ = preprocess_image(img, pipe, want_mask=False)
    size = int(pipe.get("img_size", 224))
    return out.resize((size, size), Image.BILINEAR)


def to_array(view: Image.Image) -> np.ndarray:
    a = (np.asarray(view, dtype=np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)                         # 3,224,224
