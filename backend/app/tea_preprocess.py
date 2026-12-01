# Preprocessing - identical to the training notebook (auto-generated, do not edit).
# --------------------------------------------------------------------------------------------------
# Tea-leaf preprocessing shared by the training notebooks AND the web backend (numpy + PIL + scipy only).
#   1. estimate the (plain) background colour from the image border
#   2. segment the leaf(s)  (colour distance from the background, Otsu threshold, morphology)
#   3. optional background white-balance  (makes the background a fixed neutral colour -> removes colour casts)
#   4. optional leaf crop with a margin     (lesions get more pixels instead of wasted background)
#   5. pad to a SQUARE with the background colour (keeps the aspect ratio; legacy v1 squashed the image)
#   6. optional flat background             (removes shadows / texture cues)
#   7. resize to cache_size (the training/inference code later resizes to img_size)
# If segmentation looks implausible (leaf < 2 % or > 95 % of the image) the image is NOT cropped (safe fallback).
# --------------------------------------------------------------------------------------------------
import json
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi

DEFAULT_PIPE = dict(version=2, leaf_crop=True, crop_margin=0.10, pad_square=True, color_norm="bgwb", bg="keep",
                    cache_size=288, img_size=224, bg_fill=(236, 233, 238))
LEGACY_PIPE = dict(version=1, leaf_crop=False, crop_margin=0.0, pad_square=False, color_norm=None, bg="keep",
                   cache_size=256, img_size=224, bg_fill=(235, 235, 235))
_PRE_KEYS = ("version", "leaf_crop", "crop_margin", "pad_square", "color_norm", "bg", "cache_size", "bg_fill")


def pipe_key(pipe):
    return json.dumps({k: (list(pipe[k]) if isinstance(pipe.get(k), tuple) else pipe.get(k)) for k in _PRE_KEYS}, sort_keys=True)


def estimate_bg(arr, frac=0.04):
    h, w = arr.shape[:2]; t = max(2, int(frac * min(h, w)))
    border = np.concatenate([arr[:t].reshape(-1, 3), arr[-t:].reshape(-1, 3), arr[:, :t].reshape(-1, 3), arr[:, -t:].reshape(-1, 3)])
    return np.median(border, axis=0).astype(np.float32)


def _otsu(v, bins=64):
    hist, edges = np.histogram(v, bins=bins, range=(0, float(v.max()) + 1e-6)); p = hist / max(hist.sum(), 1); c = np.cumsum(p)
    mids = (edges[:-1] + edges[1:]) / 2; m = np.cumsum(p * mids); mt = m[-1]
    sb = (mt * c - m) ** 2 / np.clip(c * (1 - c), 1e-9, None)
    return float(mids[int(np.argmax(sb))])


def leaf_mask(arr, bg=None, max_side=256):
    """bool mask (same HxW as arr) or None when segmentation is not plausible."""
    h, w = arr.shape[:2]; s = max_side / max(h, w)
    small = arr if s >= 1 else np.asarray(Image.fromarray(arr).resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR))
    bgc = estimate_bg(small) if bg is None else bg
    d = np.sqrt(((small.astype(np.float32) - bgc) ** 2).sum(-1))
    mx, mn = small.max(-1).astype(np.float32), small.min(-1).astype(np.float32); sat = (mx - mn) / (mx + 1e-6)
    thr = float(np.clip(_otsu(d), 18, 70))
    m = (d > thr) | ((sat > 0.28) & (d > 12))
    m = ndi.binary_fill_holes(ndi.binary_closing(ndi.binary_opening(m, iterations=1), iterations=2))
    lab, n = ndi.label(m)
    if n == 0:
        return None
    sizes = np.asarray(ndi.sum(m, lab, range(1, n + 1))); keep = [i + 1 for i, z in enumerate(sizes) if z >= 0.05 * sizes.max() and z >= 0.002 * m.size]
    m = np.isin(lab, keep); area = m.mean()
    if area < 0.02 or area > 0.95:
        return None
    if s < 1:
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((w, h), Image.NEAREST)) > 127
    return m


def preprocess_image(img, pipe=None, want_mask=False):
    """PIL image -> (square PIL RGB of size cache_size, uint8 leaf mask of the same size or None)."""
    pipe = pipe or DEFAULT_PIPE; cs = int(pipe["cache_size"]); img = img.convert("RGB")
    need_mask = pipe.get("leaf_crop") or pipe.get("bg", "keep") != "keep" or want_mask
    legacy_only = not need_mask and pipe.get("color_norm") is None and not pipe.get("pad_square")
    if legacy_only:
        return img.resize((cs, cs), Image.BICUBIC), None
    arr = np.asarray(img); bg = estimate_bg(arr); fill = np.array(pipe.get("bg_fill", (235, 235, 235)), dtype=np.float32)
    m = leaf_mask(arr, bg) if need_mask else None
    if pipe.get("color_norm") == "bgwb":                       # white-balance so that the background becomes `fill`
        gain = np.clip(fill / np.maximum(bg, 1.0), 0.7, 1.4); arr = np.clip(arr.astype(np.float32) * gain, 0, 255).astype(np.uint8); bg = np.clip(bg * gain, 0, 255)
    pad_col = tuple(int(x) for x in (bg if pipe.get("color_norm") == "bgwb" else estimate_bg(arr)))
    if pipe.get("bg") == "flat" and m is not None:
        alpha = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)[..., None] / 255.0
        arr = (arr * alpha + fill * (1 - alpha)).astype(np.uint8); pad_col = tuple(int(x) for x in fill)
    out = Image.fromarray(arr); mk = None if m is None else Image.fromarray((m * 255).astype(np.uint8))
    if pipe.get("leaf_crop") and m is not None:
        ys, xs = np.where(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; mg = pipe.get("crop_margin", 0.1)
        my, mx_ = int((y1 - y0) * mg), int((x1 - x0) * mg)
        box = (max(0, x0 - mx_), max(0, y0 - my), min(arr.shape[1], x1 + mx_), min(arr.shape[0], y1 + my))
        out = out.crop(box); mk = mk.crop(box)
    if pipe.get("pad_square"):
        side = max(out.size); canvas = Image.new("RGB", (side, side), pad_col); off = ((side - out.size[0]) // 2, (side - out.size[1]) // 2); canvas.paste(out, off); out = canvas
        if mk is not None:
            mc = Image.new("L", (side, side), 0); mc.paste(mk, off); mk = mc
    out = out.resize((cs, cs), Image.BICUBIC)
    mk = None if mk is None else (np.asarray(mk.resize((cs, cs), Image.NEAREST)) > 127).astype(np.uint8)
    return out, mk


def random_background(img, mask, rs):
    """Replace the background by a random colour / gradient / soft texture (training-only augmentation)."""
    a = np.asarray(img).astype(np.float32); h, w = a.shape[:2]; kind = rs.randint(4)
    if kind == 0:
        bg = np.ones_like(a) * rs.randint(150, 256, 3)
    elif kind == 1:
        c1, c2 = rs.randint(60, 256, 3), rs.randint(60, 256, 3); t = (np.linspace(0, 1, h)[:, None, None] if rs.rand() < 0.5 else np.linspace(0, 1, w)[None, :, None]); bg = c1 * (1 - t) + c2 * t + np.zeros_like(a)
    elif kind == 2:
        base = rs.randint(100, 240, 3); n = rs.randn(max(2, h // 12), max(2, w // 12)) * 22
        n = np.asarray(Image.fromarray(n.astype(np.float32), mode="F").resize((w, h), Image.BICUBIC))[..., None]; bg = base + n
    else:
        bg = np.ones_like(a) * rs.randint(25, 130, 3)
    alpha = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32)[..., None] / 255.0
    return Image.fromarray(np.clip(a * alpha + bg * (1 - alpha), 0, 255).astype(np.uint8))
