"use client";
import { useCallback, useEffect, useRef, useState } from "react";

const MAX_MB = 8;
const OK_TYPES = ["image/jpeg", "image/png", "image/webp"];

interface Props {
  file: File | null;
  onSelect: (f: File | null) => void;
  disabled?: boolean;
}

export default function ImageUploader({ file, onSelect, disabled }: Props) {
  const [preview, setPreview] = useState<string>("");
  const [error, setError] = useState<string>("");
  const [drag, setDrag] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!file) { setPreview(""); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const accept = useCallback((f: File | undefined) => {
    if (!f) return;
    if (!OK_TYPES.includes(f.type)) { setError("Please choose a JPG, PNG or WEBP image."); return; }
    if (f.size > MAX_MB * 1024 * 1024) { setError(`The image is larger than ${MAX_MB} MB.`); return; }
    setError("");
    onSelect(f);
  }, [onSelect]);

  return (
    <div>
      <div
        onDragOver={(e) => { e.preventDefault(); if (!disabled) setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); if (!disabled) accept(e.dataTransfer.files?.[0]); }}
        onClick={() => !disabled && input.current?.click()}
        className={`flex min-h-[260px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-4 text-center transition ${drag ? "border-tea-500 bg-tea-100" : "border-tea-200 bg-tea-50 hover:bg-tea-100"} ${disabled ? "opacity-60" : ""}`}
      >
        {preview ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={preview} alt="Selected tea leaf" className="max-h-72 rounded-xl object-contain" />
        ) : (
          <>
            <div className="text-4xl">🍃</div>
            <p className="mt-2 font-semibold text-tea-800">Drop a tea-leaf photo here, or tap to choose</p>
            <p className="mt-1 text-xs text-slate-500">One leaf on a plain background works best · JPG, PNG, WEBP · max {MAX_MB} MB</p>
          </>
        )}
        <input ref={input} type="file" accept={OK_TYPES.join(",")} capture="environment" hidden onChange={(e) => accept(e.target.files?.[0])} />
      </div>
      {error && <p className="mt-2 text-sm text-red-600">{error}</p>}
      {file && (
        <button className="btn btn-ghost mt-3" disabled={disabled} onClick={() => { onSelect(null); setError(""); if (input.current) input.current.value = ""; }}>
          Remove image
        </button>
      )}
    </div>
  );
}
