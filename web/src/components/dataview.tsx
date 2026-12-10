import { Fragment, useEffect, useMemo, useState } from "react";
import { api, type ViewSpan } from "../api";
import { KIND_LABEL } from "../stages";
import { usePoll } from "../util";
import { Modal } from "./ui";

/** kinds the data viewer shows */
export const VIEWABLE = ["notes", "conll", "preannotation"];

const PALETTE = ["#f2b441", "#5aa9f2", "#3fd68f", "#f2766b", "#a58bf5", "#4fd1c5", "#f59ad1", "#c3d64f", "#f29b52", "#8fb4ff", "#e3c86b", "#6be3a4"];
/** the usual PHI labels: colours that can be told apart where they stand together */
const USUAL: Record<string, string> = { NAME: "#3fd68f", PATIENT: "#3fd68f", DOCTOR: "#a3e05a", USERNAME: "#7fd6b4", DATE: "#f2b441", AGE: "#f2766b", PHONE: "#f59ad1", FAX: "#e07ad0", EMAIL: "#f2914a", URL: "#c99a6b",
  SSN: "#a58bf5", IDNUM: "#c3a6ff", ID: "#c3a6ff", MEDICALRECORD: "#8f7bea", ACCOUNT: "#d68bf5", LICENSE: "#9aa3ff", DLN: "#b59be0", VIN: "#8c9be8", PLATE: "#b0a0c8", IP: "#d9c55c", DEVICE: "#b8b090",
  HOSPITAL: "#5aa9f2", ORGANIZATION: "#7cc0ff", PROFESSION: "#e3c0a0", LOCATION: "#4fd1c5", STREET: "#4fd1c5", CITY: "#38b5c9", STATE: "#6fd8e0", COUNTRY: "#5fb8a8", ZIP: "#9be3e8" };
/** the same colour for a label everywhere */
export const labelColor = (l: string) => { if (USUAL[l]) return USUAL[l]; let h = 0; for (const c of l) h = (h * 31 + c.charCodeAt(0)) >>> 0; return PALETTE[h % PALETTE.length]; };

/** a notes file / CoNLL / pre-annotation in a large window: its notes on the left, one note's text and labels on the right */
export function DataViewer({ kind, refName, source, onClose }: { kind: string; refName: string; source: string; onClose: () => void }) {
  return (
    <Modal huge title={`View data · ${KIND_LABEL[kind] || kind} · ${refName}`} onClose={onClose}>
      <DataViewBody kind={kind} refName={refName} source={source} />
    </Modal>
  );
}

function DataViewBody({ kind, refName, source }: { kind: string; refName: string; source: string }) {
  const [q, setQ] = useState("");
  const [qd, setQd] = useState("");
  const [label, setLabel] = useState("");
  const [offset, setOffset] = useState(0);
  const [i, setI] = useState<number | null>(null);
  useEffect(() => { const t = setTimeout(() => { setQd(q); setOffset(0); }, 300); return () => clearTimeout(t); }, [q]);
  const [list, , err] = usePoll(() => api.view(kind, refName, source, { offset, q: qd, label }), 0, [kind, refName, source, offset, qd, label]);
  useEffect(() => { if (list?.rows.length && (i == null || !list.rows.some((r) => r.i === i))) setI(list.rows[0].i); }, [list]);   // eslint-disable-line react-hooks/exhaustive-deps
  const labels = Object.entries(list?.labels || {});
  const unit = kind === "conll" ? "tokens" : "chars";
  return (
    <div className="dv">
      <div className="dv-top">
        <input className="in" style={{ width: 260 }} placeholder={kind === "conll" ? "search: note id or a word…" : "search: note id or text…"} value={q} onChange={(e) => setQ(e.target.value)} />
        {labels.length > 0 && <select className="in" style={{ width: 210 }} value={label} onChange={(e) => { setLabel(e.target.value); setOffset(0); }}>
          <option value="">every note</option>
          {labels.map(([l, n]) => <option key={l} value={l}>with {l} ({n} notes)</option>)}</select>}
        <span className="m">{list ? (list.shown === list.total ? `${list.total.toLocaleString()} notes` : `${list.shown.toLocaleString()} of ${list.total.toLocaleString()} notes`) : "reading…"}</span>
        <span className="spacer" />
        {list && <span className="m mono" title={list.path} style={{ maxWidth: 520, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{list.path}</span>}
      </div>
      {err && !list && <div className="empty r">{err}</div>}
      <div className="dv-main">
        <div className="dv-list">
          {list && !list.rows.length && <div className="empty">no note matches</div>}
          {(list?.rows || []).map((r) => (
            <div key={r.i} className={`dv-row ${r.i === i ? "on" : ""}`} onClick={() => setI(r.i)}>
              <div className="row" style={{ gap: 8 }}><span className="id">{r.doc_id}</span><span className="spacer" />
                <span className="m">{(r.tokens ?? r.length ?? 0).toLocaleString()} {unit}{r.chunks != null ? ` · ${r.chunks} ${kind === "conll" ? "entities" : "chunks"}` : ""}</span></div>
              {r.preview && <div className="pv">{r.preview}</div>}
              {r.labels && Object.keys(r.labels).length > 0 && <div className="lb">{Object.entries(r.labels).slice(0, 5).map(([l, n]) =>
                <span key={l} style={{ color: labelColor(l) }}>{l} {n}</span>)}{Object.keys(r.labels).length > 5 ? " …" : ""}</div>}
            </div>))}
          {list && (offset > 0 || list.shown > offset + list.rows.length) && <div className="row" style={{ padding: 10, gap: 6 }}>
            {offset > 0 && <button className="btn small" onClick={() => setOffset(Math.max(0, offset - 100))}>← previous</button>}
            <span className="m">{offset + 1}–{offset + list.rows.length} of {list.shown.toLocaleString()}</span>
            {list.shown > offset + list.rows.length && <button className="btn small" onClick={() => setOffset(offset + 100)}>next 100 →</button>}</div>}
        </div>
        <div className="dv-doc">{i != null && <NoteView kind={kind} refName={refName} source={source} i={i} />}</div>
      </div>
    </div>
  );
}

function NoteView({ kind, refName, source, i }: { kind: string; refName: string; source: string; i: number }) {
  const [doc, , err] = usePoll(() => api.viewDoc(kind, refName, source, i), 0, [kind, refName, source, i]);
  const [off, setOff] = useState<Set<string>>(new Set());
  const [masked, setMasked] = useState(false);
  if (err && !doc) return <div className="empty r">{err}</div>;
  if (!doc || doc.i !== i) return <div className="empty">loading…</div>;
  const fields = Object.entries(doc.fields || {});
  const toggle = (l: string) => { const s = new Set(off); if (s.has(l)) s.delete(l); else s.add(l); setOff(s); };
  return (
    <>
      <div className="row" style={{ gap: 10, alignItems: "baseline" }}>
        <b className="mono" style={{ fontSize: 14 }}>{doc.doc_id}</b>
        <span className="m">{doc.length.toLocaleString()} chars · {doc.spans.length} {kind === "conll" ? "entities" : kind === "preannotation" ? "chunks (ner_chunk)" : "spans"}</span>
        <span className="spacer" />
        {doc.masked != null && <span className="seg"><a className={!masked ? "on" : ""} onClick={() => setMasked(false)}>text</a><a className={masked ? "on" : ""} onClick={() => setMasked(true)}>masked</a></span>}
      </div>
      {fields.length > 0 && <div className="kv mt" style={{ fontSize: 12 }}>{fields.map(([k, v]) => <Fragment key={k}><span>{k}</span><span className="mono">{v ?? "—"}</span></Fragment>)}</div>}
      {Object.keys(doc.labels).length > 0 && !masked && <div className="dv-leg mt">{Object.entries(doc.labels).map(([l, n]) => (
        <span key={l} className={`lg ${off.has(l) ? "off" : ""}`} style={{ color: labelColor(l), borderColor: labelColor(l) }} title="click: hide / show" onClick={() => toggle(l)}>{l} {n}</span>))}</div>}
      {masked ? <pre className="dv-text">{doc.masked}</pre> : <Marked text={doc.text} spans={doc.spans.filter((s) => !off.has(s.label))} />}
      {doc.text_rebuilt && <div className="note mt">CoNLL: the text is rebuilt from the tokens (a space between tokens, a line break between sentences)</div>}
    </>
  );
}

/** the text with its spans highlighted (overlapping spans: the first one is shown) */
export function Marked({ text, spans, at }: { text: string; spans: ViewSpan[]; at?: number | null }) {   // at: the span to point out, by its start
  const segs = useMemo(() => {
    const out: (string | JSX.Element)[] = [];
    let pos = 0;
    for (const s of [...spans].sort((a, b) => a.start - b.start || b.end - a.end)) {
      if (s.start < pos) continue;
      if (s.start > pos) out.push(text.slice(pos, s.start));
      const c = labelColor(s.label);
      out.push(<mark key={s.start} data-at={s.start} style={{ background: c + (s.start === at ? "88" : "30"), boxShadow: s.start === at ? `0 0 0 2px ${c}` : `inset 0 -2px 0 ${c}`, color: "var(--text)", borderRadius: 3, padding: "0 1px" }}
        title={`${s.label}${s.conf ? ` · confidence ${Number(s.conf).toFixed(2)}` : ""}${s.source ? ` · ${s.source}` : ""}`}>
        {text.slice(s.start, s.end)}<span className="dv-lab" style={{ color: c }}>{s.label}</span></mark>);
      pos = s.end;
    }
    out.push(text.slice(pos));
    return out;
  }, [text, spans, at]);
  return <pre className="dv-text">{segs}</pre>;
}
