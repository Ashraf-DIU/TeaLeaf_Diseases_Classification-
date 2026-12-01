# TeaGuard AI - Backend (FastAPI)

Tea-leaf disease classification API (6 classes) with Grad-CAM explanations. CPU inference, no weights downloaded at runtime.

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | `/` | API status |
| GET | `/health` | model status, model tag/arch, class list, whether Grad-CAM is available |
| GET | `/classes` | the six class names |
| POST | `/predict` | multipart field `file` -> predicted class, confidence, top-3, all probabilities, `low_confidence` flag |
| POST | `/explain` | multipart field `file` (+ optional form field `target_class`) -> Grad-CAM overlay as PNG data URLs |

Interactive docs: `/docs`.

## 1. Add your model
Copy `final_results/deployment_model/best_model.pth` (from Notebook 04) into `models/`.
No model yet? `python scripts/make_dummy_model.py` creates a random-weight file so you can test the plumbing (its predictions are meaningless).

## 2. Run locally
```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
pytest -q tests                                             # smoke test of every endpoint
```

## 3. Deploy to Render (free tier)
1. Push this folder to GitHub (if it is inside a monorepo, set **Root Directory** to `deployment/backend`).
2. Render -> *New* -> *Web Service* -> pick the repo -> **Runtime: Docker** (uses the `Dockerfile`; `render.yaml` is provided for Blueprint deploys).
3. Environment variables: `ALLOWED_ORIGINS=https://<your-app>.vercel.app` (comma-separate several; no trailing slash).
4. Health check path: `/health`. After deploy open `https://<service>.onrender.com/docs`.

**Free-tier notes**
- 512 MB RAM: a lightweight CNN (e.g. EfficientNet-B0) fits; RAT-GFN (DeiT-S + EfficientNet + graph, ~26 M parameters) may not. If the service crashes with out-of-memory, deploy the lightweight model publicly and keep RAT-GFN as the research model.
- Free services sleep after inactivity; the first request wakes them (slow cold start). The frontend shows a "waking up" message.
- Check `latency_cpu_ms` from Notebook 04 (`efficiency_benchmark.csv`) before choosing the model.

## Behaviour and limits
- Upload validation: image types only, max `MAX_UPLOAD_MB` (default 8), integrity check, max pixel count.
- The model only knows the six trained classes - it has **no "not a tea leaf" class**. Photos of other plants or objects still get a (meaningless) prediction. `low_confidence=true` is set when the top probability is below `CONF_THRESHOLD` (default 0.60), but a low threshold is not a reliable out-of-distribution detector. Tell users to photograph a single leaf on a plain background, like the training data.
- Preprocessing mirrors training exactly: `app/tea_preprocess.py` is generated from the training notebooks and the pipeline (leaf crop, background white-balance, pad-to-square, ...) is read from `model_config.json` next to `best_model.pth`. Always deploy `best_model.pth` **together with** `model_config.json` (a checkpoint without it falls back to the old squash-to-256 preprocessing). Do not change the preprocessing without retraining.
- Predictions are a decision-support aid, not a diagnosis.
- No authentication or rate limiting is included; add them (e.g. an API key header, `slowapi`) before heavy public use.
