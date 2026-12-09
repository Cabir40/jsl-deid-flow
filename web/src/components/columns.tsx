// a column of a data input (notes / pre-annotation), with its distinct values: the Data splitter's stratify picker
import { api } from "../api";
import { Select } from "./ui";
import { usePoll } from "../util";

export function ColumnSelect({ art, value, onChange }: { art: { kind: string; ref: string; source: string } | null; value: string; onChange: (v: string) => void }) {
  const ok = !!art && ["notes", "preannotation"].includes(art.kind);
  const [d, , err] = usePoll(() => (ok ? api.columns(art!.kind, art!.ref, art!.source) : Promise.resolve(null)), 0, [art?.kind, art?.ref, art?.source]);
  if (!art) return <div className="note">connect an input first: its columns are listed here</div>;
  if (!ok) return <div className="note">a CoNLL has no columns: split at random, by note</div>;
  if (!d) return <div className="note">{err || "reading its columns…"}</div>;
  const cols = d.columns, cur = cols.find((c) => c.name === value);
  const opts = [{ value: "", label: "none (a random split)" },
    ...cols.map((c) => ({ value: c.name, label: `${c.name} · ${c.distinct.toLocaleString()} value${c.distinct === 1 ? "" : "s"}${c.distinct > 50 ? " (too many to stratify well)" : ""}` })),
    ...(value && !cur ? [{ value, label: `${value} (not in ${art.ref})` }] : [])];
  return <>
    <Select value={value || ""} options={opts} onChange={onChange} />
    {cur && <div className="help">{cur.top.map(([v, n]) => `${v} (${n.toLocaleString()})`).join(" · ")}{cur.distinct > cur.top.length ? " · …" : ""}</div>}
  </>;
}
