import { createContext, useContext, type ReactNode, useId } from "react";
import type { Artifact, Config, Job, Progress } from "../api";
import { STATUS_TEXT } from "../util";

// ---------------------------------------------------------------- app context
export interface AppCtxT {
  cfg: Config | null; cat: Artifact[] | null; jobs: Job[] | null;
  reloadCat: () => void; reloadJobs: () => void; reloadCfg: () => void;
  toast: (msg: string, kind?: "ok" | "err" | "") => void;
  go: (hash: string) => void;
}
export const AppCtx = createContext<AppCtxT>(null as any);
export const useApp = () => useContext(AppCtx);

// ---------------------------------------------------------------- small pieces
export function Pill({ status }: { status: string }) {
  return <span className={`pill ${status}`}>{STATUS_TEXT[status] || status}</span>;
}

export function ProgressBar({ p, status }: { p: Progress | null | undefined; status?: string }) {
  if (!p) return null;
  const cls = status === "done" ? "done" : status === "stopped" || status === "failed" ? "gray" : "";
  return (
    <div>
      <div className={`prog ${cls}`}><div style={{ width: `${Math.min(100, Math.max(0, p.pct * 100)).toFixed(1)}%` }} /></div>
      <div className="mono muted">{p.text}</div>
    </div>
  );
}

/** a filled sparkline; pts = y values (or [x, y] pairs) */
export function Spark({ pts, color = "#3fd68f", max, min, height = 64, fill = true }: { pts: (number | [number, number])[]; color?: string; max?: number; min?: number; height?: number; fill?: boolean }) {
  const w = 300, h = height;
  const xy = pts.map((p, i) => (Array.isArray(p) ? p : [i, p])) as [number, number][];
  if (xy.length < 2) return <svg viewBox={`0 0 ${w} ${h}`} style={{ height }} preserveAspectRatio="none" />;
  const xs = xy.map((p) => p[0]), ys = xy.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = min ?? Math.min(0, ...ys), y1 = max ?? (Math.max(...ys) * 1.1 || 1);
  const X = (x: number) => ((x - x0) / (x1 - x0 || 1)) * w, Y = (y: number) => h - 3 - ((y - y0) / (y1 - y0 || 1)) * (h - 8);
  const d = xy.map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" style={{ height }}>
      {fill && <path d={`${d} L${w} ${h} L0 ${h}Z`} fill={color} opacity={0.12} />}
      <path d={d} fill="none" stroke={color} strokeWidth={1.6} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

export function Chart({ title, value, children }: { title: string; value?: ReactNode; children: ReactNode }) {
  return <div className="chart"><div className="ct"><span>{title}</span><b>{value}</b></div>{children}</div>;
}

export function Modal({ title, children, onClose, actions, wide, huge }: { title: string; children: ReactNode; onClose: () => void; actions?: ReactNode; wide?: boolean; huge?: boolean }) {
  return (
    <div className="scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className={`modal ${wide ? "wide" : ""} ${huge ? "huge" : ""}`}>
        <header>{title}</header>
        <div className="mb">{children}</div>
        <footer>{actions ?? <button className="btn" onClick={onClose}>Close</button>}</footer>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- inputs
export function TextIn({ value, onChange, placeholder, disabled }: { value: any; onChange: (v: string) => void; placeholder?: string; disabled?: boolean }) {
  return <input className="in" disabled={disabled} value={value ?? ""} placeholder={placeholder} onChange={(e) => onChange(e.target.value)} />;
}

export function NumIn({ value, onChange, float }: { value: any; onChange: (v: number | string) => void; float?: boolean }) {
  return (
    <input className="in" inputMode="decimal" value={value ?? ""} onChange={(e) => {
      const s = e.target.value;
      if (s === "" || s === "-" || /e-?$|\.$/.test(s)) return onChange(s);
      const n = float ? Number(s) : parseInt(s, 10);
      onChange(isNaN(n) ? s : n);
    }} />
  );
}

export function Select({ id, value, options, onChange }: { id?: string; value: any; options: (string | { value: string; label: string })[]; onChange: (v: string) => void }) {
  return (
    <select className="in" id={id} value={value ?? ""} onChange={(e) => onChange(e.target.value)}>
      {options.map((o) => typeof o === "string" ? <option key={o} value={o}>{o}</option> : <option key={o.value} value={o.value}>{o.label}</option>)}
    </select>
  );
}

/** catalog pickers: one (radio) or many (checkboxes) */
export function Picks({ items, value, onChange, multi, clear }: { items: Artifact[]; value: string[]; onChange: (v: string[]) => void; multi: boolean; clear?: boolean }) {
  if (!items.length) return <div className="picks"><span className="note" style={{ padding: 4 }}>nothing of this kind in config.yaml or outputs/</span></div>;
  return (
    <div className="picks">
      {items.map((a) => (
        <label key={a.id} title={a.path || a.detail}>
          <input type={multi ? "checkbox" : "radio"} checked={value.includes(a.id)}
            onClick={() => { if (!multi && clear && value.includes(a.id)) onChange([]); }}   // optional: a second click takes it back
            onChange={(e) => onChange(multi ? (e.target.checked ? [...value, a.id] : value.filter((x) => x !== a.id)) : [a.id])} />
          {a.ref}{a.exists === false && <span className="r"> · missing</span>}
          <span className="src">{a.source === "app" ? "app" : "config"}</span>
        </label>
      ))}
    </div>
  );
}

/** a text field with suggestions: type any value, or pick one */
export function ComboIn({ value, options, onChange }: { value: any; options: string[]; onChange: (v: string) => void }) {
  const id = useId();
  return <><input className="in" style={{ width: "100%" }} list={id} value={value ?? ""} spellCheck={false} onChange={(e) => onChange(e.target.value)} onFocus={(e) => e.target.select()} />
    <datalist id={id}>{options.map((o) => <option key={o} value={o} />)}</datalist></>;
}
