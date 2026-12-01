# TeaGuard AI - Frontend (Next.js + Tailwind)

Upload a tea-leaf photo -> prediction, confidence, top-3, optional Grad-CAM, disease information and local prediction history.

## Run locally
```bash
cp .env.example .env.local        # set NEXT_PUBLIC_API_URL to your backend (http://localhost:8000 for local)
npm install
npm run dev                       # http://localhost:3000
```

## Deploy to Vercel
1. Push to GitHub (in a monorepo set **Root Directory** to `deployment/frontend`).
2. Vercel -> *Add New Project* -> import the repo (framework: Next.js, defaults are fine).
3. *Settings -> Environment Variables*: `NEXT_PUBLIC_API_URL = https://<your-service>.onrender.com` (no trailing slash). Redeploy after changing it.
4. Put the final Vercel URL into the backend's `ALLOWED_ORIGINS` on Render (CORS), then redeploy the backend.

## Structure
`app/` pages (Detect, History, Research, About) · `components/` ImageUploader, PredictionCard, ConfidenceChart, GradCAMViewer, DiseaseInfo, ResultHistory · `lib/` API client, disease texts, history storage.

Edit `lib/diseases.ts` if you want different wording, and `app/research/page.tsx` to add your paper link and final results.
