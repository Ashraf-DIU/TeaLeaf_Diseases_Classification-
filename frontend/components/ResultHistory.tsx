"use client";
import { HistoryItem } from "@/lib/history";

export default function ResultHistory({ items, onClear }: { items: HistoryItem[]; onClear: () => void }) {
  if (!items.length) return <p className="text-sm text-slate-500">No predictions yet. Results stay on this device only.</p>;
  return (
    <div>
      <ul className="divide-y divide-tea-100">
        {items.map((h) => (
          <li key={h.id} className="flex items-center gap-3 py-2">
            {h.thumb ? /* eslint-disable-next-line @next/next/no-img-element */ <img src={h.thumb} alt="" className="h-12 w-12 rounded-lg object-cover" /> : <div className="h-12 w-12 rounded-lg bg-tea-100" />}
            <div className="min-w-0 flex-1">
              <p className="truncate font-medium">{h.cls}{h.lowConfidence && <span className="ml-2 rounded bg-amber-100 px-1.5 text-xs text-amber-800">uncertain</span>}</p>
              <p className="text-xs text-slate-500">{new Date(h.ts).toLocaleString()} · {h.model}</p>
            </div>
            <span className="tabular-nums text-sm text-tea-700">{(h.confidence * 100).toFixed(1)}%</span>
          </li>
        ))}
      </ul>
      <button className="btn btn-ghost mt-3" onClick={onClear}>Clear history</button>
    </div>
  );
}
