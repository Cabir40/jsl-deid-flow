import { Fragment, useState } from "react";
import { api } from "../api";
import { usePoll } from "../util";

/** what the app keeps about a data file / model: facts + a small table (labels, columns, stages, document types) */
export function InfoPanel({ kind, refName, source, hideTable, wrap = true }: { kind: string; refName: string; source: string; hideTable?: boolean; wrap?: boolean }) {
  const [d, , err] = usePoll(() => api.info(kind, refName, source), 0, [kind, refName, source]);
  const [all, setAll] = useState(false);
  const body = !d ? <div className="note">{err || "reading… (once; the app keeps it)"}</div> : <>
    <div className="kv">{d.facts.map(([k, v]: [string, string]) => <Fragment key={k}><span>{k}</span>{chips(k, v) ?? <span className={k.startsWith("⚠") ? "y" : ""}>{v}</span>}</Fragment>)}</div>
    {!hideTable && d.table && /per label/.test(d.table.title) && d.table.rows.length > 0 && <div className="mt">
      <div className="note">{d.table.title}</div>
      <div className="row" style={{ gap: 4, marginTop: 4 }}>{d.table.rows.map(([l, n]: any[]) =>
        <span key={l} className="pill done" title={`${n} ${d.table!.title.split(" ")[0]}`}>{l} <span style={{ opacity: .7 }}>{Number(n).toLocaleString()}</span></span>)}</div>
    </div>}
    {!hideTable && d.table && !/per label/.test(d.table.title) && d.table.rows.length > 0 && <div className="mt">
      <div className="note">{d.table.title}</div>
      <table className="ctable"><tbody>{(all ? d.table.rows : d.table.rows.slice(0, 12)).map((r: any[], i: number) =>
        <tr key={i}>{r.map((c, j) => <td key={j} className="mono" style={{ textAlign: j === r.length - 1 && typeof c === "number" ? "right" : undefined }}>{typeof c === "number" ? c.toLocaleString() : c}</td>)}</tr>)}</tbody></table>
      {d.table.rows.length > 12 && <span className="link mono" onClick={() => setAll(!all)}>{all ? "show less" : `show all ${d.table.rows.length}`}</span>}
    </div>}
  </>;
  return wrap ? <div className="sec"><h4>info</h4>{body}</div> : body;
}

/** "labels: 28: A, B, ..." / "new labels: X, Y" -> one chip per label */
function chips(k: string, v: string) {
  if (k !== "labels" && k !== "new labels") return null;
  const m = /^(\d+):\s*(.*)$/.exec(v);
  const list = (m ? m[2] : v).split(",").map((x) => x.trim()).filter(Boolean);
  return (
    <span style={{ fontFamily: "var(--sans)" }}>
      {m && <span className="mono muted">{m[1]} · </span>}
      <span className="row" style={{ gap: 4, display: "inline-flex", flexWrap: "wrap" }}>
        {list.map((l) => <span key={l} className={`pill ${k === "new labels" ? "new" : "done"}`}>{l}</span>)}</span>
    </span>
  );
}
