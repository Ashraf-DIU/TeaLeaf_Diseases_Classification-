# TeaGuard AI - deployment package

backend/   FastAPI + PyTorch (CPU) + Grad-CAM   -> Render (Docker)      see backend/README.md
frontend/  Next.js + Tailwind                   -> Vercel               see frontend/README.md

Steps: 1) test the backend locally (pip install -r requirements-dev.txt; uvicorn app.main:app)  
2) push this folder to GitHub
3) Render: root directory 'backend', runtime Docker, env ALLOWED_ORIGINS=<your vercel url>  
4) Vercel: root directory 'frontend', env NEXT_PUBLIC_API_URL=<your render url>.

best_model.pth must be deployed TOGETHER with model_config.json (it holds the preprocessing pipeline). 

Files over 100 MB need Git LFS or a release download (see backend/models/README.md).
