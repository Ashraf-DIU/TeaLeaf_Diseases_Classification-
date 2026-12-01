import { Prediction } from "@/lib/api";
import { diseaseInfo } from "@/lib/diseases";
import ConfidenceChart from "./ConfidenceChart";

const TONE = { good: "bg-green-100 text-green-800", warn: "bg-amber-100 text-amber-800", bad: "bg-red-100 text-red-800" };

export default function PredictionCard({ result }: { result: Prediction }) {
  const info = diseaseInfo(result.predicted_class);
  return (
    <div className="card">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-xs uppercase tracking-wide text-slate-500">Predicted class</p>
          <h2 className="text-2xl font-bold text-tea-900">{result.predicted_class}</h2>
          {info && <span className={`mt-1 inline-block rounded-full px-2.5 py-0.5 text-xs font-medium ${TONE[info.tone]}`}>{info.kind}</span>}
        </div>
        <div className="text-right">
          <p className="text-xs uppercase tracking-wide text-slate-500">Confidence</p>
          <p className="text-3xl font-bold tabular-nums text-tea-700">{(result.confidence * 100).toFixed(1)}%</p>
        </div>
      </div>

      {result.low_confidence && (
        <p className="mt-3 rounded-xl bg-amber-50 p-3 text-sm text-amber-900">
          The model is not confident about this image. Retake the photo (single leaf, plain background, good light, in focus). The model only knows six classes and may be wrong for other plants or objects.
        </p>
      )}

      <div className="mt-4"><ConfidenceChart items={result.predictions} /></div>
      <p className="mt-4 text-xs text-slate-500">Model: {result.model.tag} · {result.inference_ms.toFixed(0)} ms</p>
    </div>
  );
}
