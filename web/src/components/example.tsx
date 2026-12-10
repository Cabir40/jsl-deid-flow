import { useMemo, useRef, useState, type ReactNode } from "react";
import { labelColor, Marked } from "./dataview";

/** a card whose header opens and closes it; remembered in this browser (by id) */
export function Fold({ id, title, meta, right, children }: { id: string; title: string; meta?: ReactNode; right?: ReactNode; children: ReactNode }) {
  const key = `deidflow.fold.${id}`;
  const [open, setOpen] = useState(() => { try { return localStorage.getItem(key) !== "0"; } catch { return true; } });
  const flip = () => { setOpen(!open); try { localStorage.setItem(key, open ? "0" : "1"); } catch { /* no storage */ } };
  return (
    <div className={`card mt fold ${open ? "" : "shut"}`}>
      <header onClick={flip} title={open ? "click: close" : "click: open"}><button className="tri" aria-expanded={open} aria-label={title}>{open ? "▾" : "▸"}</button><span className="t">{title}</span><span className="m">{meta}</span><span className="spacer" />
        {open && right && <span className="fr" onClick={(e) => e.stopPropagation()}>{right}</span>}</header>
      {open && children}
    </div>
  );
}

/** what a pipeline or model found in a text (a job's example.json): the text with its entities highlighted, and beside it the table */
export function ExampleResult({ ex, title = "Example note" }: { ex: any; title?: string }) {
  const [view, setView] = useState<"marked" | "masked" | "obfuscated">("marked");
  const [off, setOff] = useState<string[]>([]);                   // labels hidden by a click
  const [tall, setTall] = useState(false);
  const [at, setAt] = useState<number | null>(null);              // the entity under the mouse, by its place
  const box = useRef<HTMLDivElement>(null);
  const spans = useMemo(() => (ex.chunks || []).map((c: any) => ({ start: c.begin, end: c.end + 1, label: String(c.entity), text: c.chunk, conf: c.confidence, source: c.source })), [ex]) as any[];
  const shown = useMemo(() => spans.filter((s) => !off.includes(s.label)), [spans, off]);
  const counts = useMemo(() => { const n: Record<string, number> = {}; for (const s of spans) n[s.label] = (n[s.label] || 0) + 1; return Object.entries(n).sort(([a], [b]) => (a < b ? -1 : 1)); }, [spans]);
  const each = Object.entries(ex.rule_chunks || {}) as [string, any[]][], short = (s?: string) => (s || "").replace(/^entity_(rules_)?|_chunk$/g, "");
  const sources = spans.some((s) => s.source);
  const find = (start: number) => { setView("marked"); setTimeout(() => { const b = box.current, m = b?.querySelector<HTMLElement>(`mark[data-at="${start}"]`); if (b && m) b.scrollTo({ top: m.offsetTop - b.clientHeight / 2, behavior: "smooth" }); }, 30); };
  return (
    <Fold id="example" title={title} meta={`${spans.length} ${spans.length === 1 ? "entity" : "entities"}${ex.modernbert_chunks != null ? ` · ModernBERT found ${ex.modernbert_chunks}` : ""}`}
      right={<><span className="seg sm">{([["marked", "highlighted"], ["masked", "masked"], ...(ex.obfuscated ? [["obfuscated", "obfuscated"]] : [])] as [typeof view, string][]).map(([k, l]) => <a key={k} className={view === k ? "on" : ""} onClick={() => setView(k)}>{l}</a>)}</span>
        <button className="btn small" title={tall ? "back to the small size" : "the whole text and table"} onClick={() => setTall(!tall)}>{tall ? "⤡ smaller" : "⤢ larger"}</button></>}>
      <div className="exwrap"><div className={`exres ${tall ? "tall" : ""}`}>
        <div className="extext" ref={box}>{view === "marked" ? <Marked text={ex.text || ""} spans={shown} at={at} /> : <pre className="dv-text">{view === "masked" ? ex.masked : ex.obfuscated}</pre>}</div>
        <div className="exside">
          {counts.length > 1 && <div className="dv-leg">{counts.map(([l, n]) => <span key={l} className={`lg ${off.includes(l) ? "off" : ""}`} style={{ color: labelColor(l), borderColor: labelColor(l) }} title="click: hide / show" onClick={() => setOff(off.includes(l) ? off.filter((x) => x !== l) : [...off, l])}>{l} {n}</span>)}</div>}
          <div className="extab">{!spans.length ? <div className="empty">nothing found in this text</div> :
            <table><thead><tr><th>label</th><th>text</th>{sources && <th>found by</th>}<th>position</th></tr></thead>
              <tbody onMouseLeave={() => setAt(null)}>{shown.map((s, i) => <tr key={i} className="click" onMouseEnter={() => setAt(s.start)} onClick={() => find(s.start)} title="click: show it in the text">
                <td style={{ color: labelColor(s.label) }}>{s.label}</td><td className="tx">{s.text}</td>{sources && <td className="muted" title={s.source}>{short(s.source)}</td>}<td className="dim">{s.start}–{s.end}</td></tr>)}</tbody></table>}</div>
        </div></div>
        {each.length > 0 && <details className="exeach"><summary>what each model found, before merging · {each.length}</summary>
          <table><tbody>{each.map(([col, found]) => <tr key={col}><td title={col}>{short(col)}</td><td className="dim">{found.length}</td><td>{found.map((a, i) => <span key={i} style={{ color: labelColor(String(a.entity)) }} title={a.entity}>{a.chunk}{i < found.length - 1 && <i> · </i>}</span>)}{!found.length && <i>nothing</i>}</td></tr>)}</tbody></table></details>}
      </div>
    </Fold>
  );
}
