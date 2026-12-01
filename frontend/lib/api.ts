export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");

export interface ClassProbability { cls: string; probability: number }
export interface ModelInfo { tag: string; arch: string }

export interface Prediction {
  predicted_class: string;
  confidence: number;
  low_confidence: boolean;
  predictions: ClassProbability[];
  all_probabilities: Record<string, number>;
  explanation_available: boolean;
  model: ModelInfo;
  inference_ms: number;
}

export interface Explanation {
  predicted_class: string;
  explained_class: string;
  confidence: number;
  original_image: string;
  heatmap_overlay: string;
  heatmap_only: string;
  method: string;
  model: ModelInfo;
  inference_ms: number;
}

export interface Health {
  status: string;
  model_loaded: boolean;
  model: ModelInfo | null;
  classes: string[];
  device: string;
  explanation_available: boolean;
}

export class ApiError extends Error {}

async function request<T>(path: string, init?: RequestInit, timeoutMs = 90000): Promise<T> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);   // generous: free-tier servers need time to wake up
  try {
    const res = await fetch(`${API_URL}${path}`, { ...init, signal: ctrl.signal });
    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try { const j = await res.json(); if (j?.detail) detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* ignore */ }
      throw new ApiError(detail);
    }
    return (await res.json()) as T;
  } catch (e) {
    if (e instanceof ApiError) throw e;
    if (e instanceof DOMException && e.name === "AbortError") throw new ApiError("The server took too long to respond. Please try again.");
    throw new ApiError("Cannot reach the server. Check your connection or try again in a minute.");
  } finally {
    clearTimeout(timer);
  }
}

function form(file: File, extra?: Record<string, string>) {
  const fd = new FormData();
  fd.append("file", file);
  Object.entries(extra ?? {}).forEach(([k, v]) => fd.append(k, v));
  return fd;
}

export const getHealth = () => request<Health>("/health", undefined, 60000);
export const predict = (file: File) => request<Prediction>("/predict", { method: "POST", body: form(file) });
export const explain = (file: File, target?: string) =>
  request<Explanation>("/explain", { method: "POST", body: form(file, target ? { target_class: target } : undefined) });
