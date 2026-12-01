import { ClassProbability } from "@/lib/api";

export default function ConfidenceChart({ items }: { items: ClassProbability[] }) {
  return (
    <div className="space-y-2" aria-label="Top predictions">
      {items.map((p, i) => (
        <div key={p.cls}>
          <div className="flex justify-between text-sm">
            <span className={i === 0 ? "font-semibold" : "text-slate-600"}>{p.cls}</span>
            <span className="tabular-nums text-slate-600">{(p.probability * 100).toFixed(1)}%</span>
          </div>
          <div className="h-2.5 overflow-hidden rounded-full bg-slate-100">
            <div className={`h-full rounded-full ${i === 0 ? "bg-tea-500" : "bg-tea-200"}`} style={{ width: `${Math.max(1, p.probability * 100)}%` }} />
          </div>
        </div>
      ))}
    </div>
  );
}
