import { useMemo, useState } from "react";
import { api, type FlowNode } from "../api";
import { Modal, useApp } from "../components/ui";
import { usePoll } from "../util";

/** a CoNLL node's labels: entity counts (kept by the app), which ones the model knows, and the label map */
export function LabelsPanel({ node, edit, model, onMap, onMove }: {
  node: FlowNode; edit: boolean; model: { ref: string; source: string } | null; onMap: (m: Record<string, string>) => void; onMove?: () => void;
}) {
  const { cat, toast, reloadCat } = useApp();
  const [st, , err] = usePoll(() => api.labels(node.ref!, node.source || "config"), 0, [node.ref, node.source]);
  const [pick, setPick] = useState<string>("");
  const cmp = model || (pick ? { ref: pick.split(":")[1], source: pick.split(":")[0] } : null);
  const [ml] = usePoll(() => (cmp ? api.modelLabels(cmp.ref, cmp.source) : Promise.resolve(null as any)), 0, [cmp?.ref, cmp?.source]);
  const [modal, setModal] = useState<any>(null);
  const map = node.label_map || {};
  const known = useMemo(() => new Set<string>(ml?.labels || []), [ml]);
  if (err) return <div className="sec"><h4>labels</h4><div className="note">{/no file/.test(err) ? "labels appear once the file exists (after the stage that makes it has run)" : err}</div></div>;
  if (!st) return <div className="sec"><h4>labels</h4><div className="note">reading the file… (once; the counts are kept)</div></div>;
  const labels = Object.entries(st.labels);
  const after: Record<string, number> = {};
  for (const [l, n] of labels) { const t = map[l] || l; if (t !== "O") after[t] = (after[t] || 0) + n; }
  const newAfter = ml ? Object.keys(after).filter((l) => !known.has(l)) : [];
  const write = () => {
    let out = `${node.ref}_mapped`;
    setModal(<Modal title="Write a mapped copy" onClose={() => setModal(null)}
      actions={<><button className="btn" onClick={() => setModal(null)}>Cancel</button>
        <button className="btn primary" onClick={() => api.writeMapped({ ref: node.ref!, source: node.source || "config", label_map: map, output: out })
          .then((r) => { setModal(null); reloadCat(); toast(`wrote data/conll/${out}.conll (${r.tags_changed} tags changed)`, "ok"); })
          .catch((e) => toast(e.message, "err"))}>Write</button></>}>
      A new CoNLL with this label map, in data/conll/ (the original stays as it is). Without it, a stage that reads this
      node gets the mapped data anyway.
      <div className="field mt"><label>name</label><input className="in" defaultValue={out} onChange={(e) => { out = e.target.value; }} /></div>
    </Modal>);
  };

  return (
    <div className="sec">
      <h4>labels <span className="a" style={{ cursor: "default", color: "var(--dim)" }}>{st.notes} notes · {st.tokens.toLocaleString()} tokens</span></h4>
      <div className="row" style={{ marginBottom: 8, gap: 6 }}>
        <span className="note">compare with</span>
        {model ? <span className="mono" title="the base model of the training stage this data feeds">{model.ref}</span>
          : <select className="in" style={{ flex: 1, padding: "3px 6px" }} value={pick} onChange={(e) => setPick(e.target.value)}>
            <option value="">— a ModernBERT model —</option>
            {(cat || []).filter((a) => a.kind === "bert" && a.exists !== false).map((a) => <option key={a.id} value={`${a.source}:${a.ref}`}>{a.ref}</option>)}
          </select>}
      </div>
      <table className="ctable lbl">
        <colgroup><col /><col style={{ width: 62 }} /><col style={{ width: 46 }} />{Object.keys(map).length > 0 && <col style={{ width: 84 }} />}</colgroup>
        <thead><tr><th>label</th><th>entities</th><th>{ml ? "model" : ""}</th>{Object.keys(map).length > 0 && <th>mapped</th>}</tr></thead>
        <tbody>{labels.map(([l, n]) => {
          const to = map[l];
          return (
            <tr key={l} className={to ? "chg" : ""}>
              <td className="mono">{l}</td><td className="mono">{n.toLocaleString()}</td>
              <td className="mono">{!ml ? "" : known.has(l) ? <span className="g">✓</span> : <span className="y" title="the model has no such label: it would get a new output row">new</span>}</td>
              {Object.keys(map).length > 0 && <td><span className={`mono ${to === "O" ? "r" : to ? "b" : "dim"}`}>{to ? (to === "O" ? "O (drop)" : `→ ${to}`) : "—"}</span></td>}
            </tr>);
        })}</tbody>
      </table>
      {Object.keys(map).length > 0 && <div className="note mt">after mapping: {Object.keys(after).length} labels
        {ml && <> · {newAfter.length ? <span className="y">new to the model: {newAfter.join(", ")}</span> : <span className="g">every label is known to the model</span>}</>}</div>}
      {!Object.keys(map).length && ml && labels.some(([l]) => !known.has(l)) &&
        <div className="note mt"><span className="y">new to the model: {labels.filter(([l]) => !known.has(l)).map(([l]) => l).join(", ")}</span> · map them in the training stage (label mapping)</div>}
      {Object.keys(map).length > 0 && <>
        <div className="note mt">this box has its own label map (applied to whatever reads it). Label mapping now lives in the training stage.</div>
        <div className="acts mt">
          {edit && onMove && <button className="btn small blue" onClick={onMove}>Move to training stage</button>}
          {edit && <button className="btn small" onClick={() => onMap({})}>Clear map</button>}
          <button className="btn small" onClick={write}>Write mapped copy…</button>
        </div></>}
      {modal}
    </div>
  );
}
