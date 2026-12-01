import { diseaseInfo } from "@/lib/diseases";

export default function DiseaseInfo({ name }: { name: string }) {
  const info = diseaseInfo(name);
  if (!info) return null;
  return (
    <div className="card">
      <h3 className="font-semibold text-tea-900">About: {info.title}</h3>
      <dl className="mt-2 space-y-2 text-sm">
        <div><dt className="font-medium">Cause</dt><dd className="text-slate-600">{info.cause}</dd></div>
        <div><dt className="font-medium">Typical symptoms</dt><dd className="text-slate-600">{info.symptoms}</dd></div>
        <div>
          <dt className="font-medium">General management</dt>
          <dd><ul className="list-disc pl-5 text-slate-600">{info.management.map((m) => <li key={m}>{m}</li>)}</ul></dd>
        </div>
      </dl>
      <p className="mt-3 text-xs text-slate-500">Educational information only. Confirm the diagnosis and treatment with your local tea research institute or agricultural extension service.</p>
    </div>
  );
}
