import { useCallback, useEffect, useRef, useState } from "react";

/** fetch now, then every `ms` (0 = once); pauses while the tab is hidden; keeps the last data while reloading */
export function usePoll<T>(fn: () => Promise<T>, ms: number, deps: any[] = []): [T | null, () => void, string | null] {
  const [data, setData] = useState<T | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const tick = useRef(0);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const load = useCallback(() => {
    const t = ++tick.current;
    fn().then((d) => { if (t === tick.current) { setData(d); setErr(null); } })
      .catch((e) => { if (t === tick.current) setErr(String(e.message || e)); });
  }, deps);
  useEffect(() => {
    setData(null);
    load();
    if (!ms) return;
    const id = setInterval(() => { if (!document.hidden) load(); }, ms);
    return () => clearInterval(id);
  }, [load, ms]);
  return [data, load, err];
}

export function fmtDur(s?: number | null): string {
  if (s == null || !isFinite(s)) return "—";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h >= 24 ? `${(h / 24).toFixed(1)} d` : `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
}

export function fmtTime(ts?: number | null): string {
  if (!ts) return "—";
  const d = new Date(ts * 1000), now = new Date();
  const hm = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
  if (d.toDateString() === now.toDateString()) return hm;
  const y = new Date(now); y.setDate(now.getDate() - 1);
  if (d.toDateString() === y.toDateString()) return `yday ${hm}`;
  return `${d.getDate()} ${d.toLocaleString([], { month: "short" })} ${hm}`;
}

export const isToday = (ts?: number | null) => !!ts && new Date(ts * 1000).toDateString() === new Date().toDateString();

export function uid(prefix: string): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 7)}`;
}

export const STATUS_TEXT: Record<string, string> = {
  running: "running", run: "running", done: "done", failed: "failed", stopped: "stopped", notrun: "not run", new: "needs input", soon: "next version",
};
