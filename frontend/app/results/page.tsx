"use client";
import { useEffect, useState } from "react";
import ResultHistory from "@/components/ResultHistory";
import { Health, getHealth } from "@/lib/api";
import { HistoryItem, clearHistory, loadHistory } from "@/lib/history";

export default function ResultsPage() {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    setItems(loadHistory());
    getHealth().then(setHealth).catch(() => setErr("The model server is not reachable right now."));
  }, []);

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold text-tea-900">Prediction history & model status</h1>
      <section className="card">
        <h2 className="mb-2 font-semibold">Model server</h2>
        {health ? (
          <ul className="text-sm text-slate-700">
            <li>Status: <b>{health.status}</b></li>
            <li>Deployed model: <b>{health.model?.tag ?? "-"}</b> ({health.model?.arch ?? "-"})</li>
            <li>Classes: {health.classes.join(", ") || "-"}</li>
            <li>Grad-CAM: {health.explanation_available ? "available" : "not available for this model"}</li>
          </ul>
        ) : <p className="text-sm text-slate-500">{err || "Checking…"}</p>}
      </section>
      <section className="card">
        <h2 className="mb-2 font-semibold">Your recent predictions</h2>
        <ResultHistory items={items} onClear={() => { clearHistory(); setItems([]); }} />
      </section>
    </div>
  );
}
