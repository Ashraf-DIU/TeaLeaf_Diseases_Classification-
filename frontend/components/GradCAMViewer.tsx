"use client";
import { useState } from "react";
import { Explanation } from "@/lib/api";

const TABS = [
  { id: "heatmap_overlay", label: "Overlay" },
  { id: "original_image", label: "Original" },
  { id: "heatmap_only", label: "Heat map" },
] as const;

export default function GradCAMViewer({ data }: { data: Explanation }) {
  const [tab, setTab] = useState<(typeof TABS)[number]["id"]>("heatmap_overlay");
  return (
    <div className="card">
      <div className="flex items-center justify-between">
        <h3 className="font-semibold text-tea-900">Where the model looked ({data.method})</h3>
        <div className="flex gap-1">
          {TABS.map((t) => (
            <button key={t.id} onClick={() => setTab(t.id)} className={`rounded-lg px-2.5 py-1 text-xs font-medium ${tab === t.id ? "bg-tea-600 text-white" : "bg-tea-50 text-tea-800"}`}>{t.label}</button>
          ))}
        </div>
      </div>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={data[tab]} alt={`Grad-CAM view: ${tab}`} className="mx-auto mt-3 w-full max-w-sm rounded-xl" />
      <p className="mt-2 text-xs text-slate-500">
        Warm colours mark regions that influenced the prediction of &quot;{data.explained_class}&quot;. This shows what the model used, not a guarantee that it is right.
      </p>
    </div>
  );
}
