export interface HistoryItem {
  id: string;
  ts: number;
  cls: string;
  confidence: number;
  lowConfidence: boolean;
  model: string;
  thumb: string;
}

const KEY = "teaguard.history.v1";
const MAX = 12;

export function loadHistory(): HistoryItem[] {
  if (typeof window === "undefined") return [];
  try { return JSON.parse(window.localStorage.getItem(KEY) || "[]") as HistoryItem[]; } catch { return []; }
}

export function saveHistory(items: HistoryItem[]) {
  try { window.localStorage.setItem(KEY, JSON.stringify(items.slice(0, MAX))); } catch { /* storage full or blocked */ }
}

export function clearHistory() {
  try { window.localStorage.removeItem(KEY); } catch { /* ignore */ }
}

export function makeThumb(file: File, size = 96): Promise<string> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = c.height = size;
      const ctx = c.getContext("2d");
      if (ctx) ctx.drawImage(img, 0, 0, size, size);
      URL.revokeObjectURL(url);
      resolve(c.toDataURL("image/jpeg", 0.7));
    };
    img.onerror = () => { URL.revokeObjectURL(url); resolve(""); };
    img.src = url;
  });
}
