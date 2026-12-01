import io, sys
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.main import app


def _img(fmt="JPEG"):
    b = io.BytesIO(); Image.new("RGB", (300, 220), (40, 120, 50)).save(b, fmt); b.seek(0); return b


def test_preprocessing_pipeline():
    from app.preprocessing import model_view
    from app.tea_preprocess import DEFAULT_PIPE
    im = Image.new("RGB", (640, 480), (236, 232, 240))
    from PIL import ImageDraw
    ImageDraw.Draw(im).ellipse([200, 120, 440, 380], fill=(40, 120, 50))
    assert model_view(im, DEFAULT_PIPE).size == (224, 224)
    assert model_view(im, None).size == (224, 224)          # legacy checkpoints


def test_all():
    with TestClient(app) as c:
        assert c.get("/").json()["status"] == "ok"
        h = c.get("/health").json(); assert h["model_loaded"], h
        assert len(c.get("/classes").json()["classes"]) == 6
        r = c.post("/predict", files={"file": ("leaf.jpg", _img(), "image/jpeg")}); assert r.status_code == 200, r.text
        j = r.json(); assert abs(sum(j["all_probabilities"].values()) - 1) < 1e-4 and len(j["predictions"]) == 3
        if h["explanation_available"]:
            e = c.post("/explain", files={"file": ("leaf.png", _img("PNG"), "image/png")}); assert e.status_code == 200, e.text
            assert e.json()["heatmap_overlay"].startswith("data:image/png;base64,")
        assert c.post("/predict", files={"file": ("x.txt", io.BytesIO(b"not an image"), "text/plain")}).status_code == 415
        assert c.post("/explain", files={"file": ("leaf.jpg", _img(), "image/jpeg")}, data={"target_class": "Nope"}).status_code in (400, 501)
