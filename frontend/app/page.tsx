"use client";
import { useEffect, useState } from "react";
import ImageUploader from "@/components/ImageUploader";
import PredictionCard from "@/components/PredictionCard";
import GradCAMViewer from "@/components/GradCAMViewer";
import DiseaseInfo from "@/components/DiseaseInfo";
import ResultHistory from "@/components/ResultHistory";
import { ApiError, Explanation, Prediction, explain, getHealth, predict } from "@/lib/api";
import { HistoryItem, clearHistory, loadHistory, makeThumb, saveHistory } from "@/lib/history";

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [cam, setCam] = useState<Explanation | null>(null);
  const [busy, setBusy] = useState<"" | "predict" | "explain">("");
  const [error, setError] = useState("");
  const [history, setHistory] = useState<HistoryItem[]>([]);

  useEffect(() => { setHistory(loadHistory()); getHealth().catch(() => undefined); }, []);   // the health call wakes a sleeping server

  const select = (f: File | null) => { setFile(f); setResult(null); setCam(null); setError(""); };

  async function analyse() {
    if (!file) return;
    setBusy("predict"); setError(""); setCam(null);
    try {
      const r = await predict(file);
      setResult(r);
      const item: HistoryItem = { id: `${Date.now()}`, ts: Date.now(), cls: r.predicted_class, confidence: r.confidence, lowConfidence: r.low_confidence, model: r.model.tag, thumb: await makeThumb(file) };
      const next = [item, ...history].slice(0, 12);
      setHistory(next); saveHistory(next);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Something went wrong.");
    } finally { setBusy(""); }
  }

  async function showCam() {
    if (!file) return;
    setBusy("explain"); setError("");
    try { setCam(await explain(file)); }
    catch (e) { setError(e instanceof ApiError ? e.message : "Could not create the explanation."); }
    finally { setBusy(""); }
  }

  return (
    <div className="grid gap-6 md:grid-cols-2">
      <section className="space-y-4">
        <div>
          <h1 className="text-2xl font-bold text-tea-900">Tea leaf disease detection</h1>
          <p className="text-sm text-slate-600">Detects six conditions: algal leaf spot, brown blight, gray blight, Helopeltis damage, caterpillar damage and healthy leaves.</p>
        </div>
        <ImageUploader file={file} onSelect={select} disabled={busy !== ""} />
        <button className="btn btn-primary w-full" disabled={!file || busy !== ""} onClick={analyse}>
          {busy === "predict" ? "Analysing… (the first request can take up to a minute)" : "Analyse leaf"}
        </button>
        {error && <p role="alert" className="rounded-xl bg-red-50 p-3 text-sm text-red-700">{error}</p>}
      </section>

      <section className="space-y-4">
        {result ? (
          <>
            <PredictionCard result={result} />
            {result.explanation_available && !cam && (
              <button className="btn btn-ghost w-full" disabled={busy !== ""} onClick={showCam}>{busy === "explain" ? "Creating Grad-CAM…" : "Show Grad-CAM explanation"}</button>
            )}
            {cam && <GradCAMViewer data={cam} />}
            <DiseaseInfo name={result.predicted_class} />
          </>
        ) : (
          <div className="card text-sm text-slate-600">
            <h2 className="mb-1 font-semibold text-tea-900">How it works</h2>
            <ol className="list-decimal space-y-1 pl-5">
              <li>Photograph a single tea leaf on a plain background.</li>
              <li>Upload it and press <em>Analyse leaf</em>.</li>
              <li>Read the prediction, the confidence and, optionally, the Grad-CAM view of where the model looked.</li>
            </ol>
          </div>
        )}
      </section>

      <section className="card md:col-span-2">
        <h2 className="mb-2 font-semibold text-tea-900">Recent predictions</h2>
        <ResultHistory items={history} onClear={() => { clearHistory(); setHistory([]); }} />
      </section>
    </div>
  );
}
