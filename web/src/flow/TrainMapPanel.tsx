import { useMemo, useState } from "react";
import { api, type FlowNode } from "../api";
import { usePoll } from "../util";

// obvious renames, used by "Suggest" only when the model / pipeline has the target label (NAME is left to the user)
const SYN: Record<string, string> = {
  OTHER_ID: "IDNUM", ID: "IDNUM", PATIENT_NAME: "PATIENT", DOCTOR_NAME: "DOCTOR", IP_ADDRESS: "IP", "LOCATION-OTHER": "LOCATION",
  LOCATION_OTHER: "LOCATION", MEDICAL_RECORD: "MEDICALRECORD", MRN: "MEDICALRECORD", PHONE_NUMBER: "PHONE", "E-MAIL": "EMAIL",
  ZIP_CODE: "ZIP", ZIPCODE: "ZIP", DEVICE_ID: "DEVICE", HEALTH_PLAN: "HEALTHPLAN", ACCOUNT_NUMBER: "ACCOUNT", DRIVER_LICENSE: "DLN",
  LICENSE_PLATE: "PLATE", STREET_ADDRESS: "STREET", PROVIDER: "DOCTOR", PHYSICIAN: "DOCTOR",
};
// notebook 04.5 B.5 LABEL_MAP: a coarse scheme, so different names for the same PHI don't count as errors (evaluation)
const COARSE: Record<string, string> = {
  ...Object.fromEntries(["PATIENT", "DOCTOR", "USERNAME"].map((k) => [k, "NAME"])),
  ...Object.fromEntries(["HOSPITAL", "ORGANIZATION", "STREET", "CITY", "STATE", "COUNTRY", "ZIP", "LOCATION_OTHER", "LOCATION-OTHER"].map((k) => [k, "LOCATION"])),
  ...Object.fromEntries(["IDNUM", "OTHER_ID", "MEDICALRECORD", "SSN", "ACCOUNT", "LICENSE", "DLN", "HEALTHPLAN", "VIN", "PLATE", "BIOID"].map((k) => [k, "ID"])),
  ...Object.fromEntries(["PHONE", "FAX", "EMAIL", "URL", "IP"].map((k) => [k, "CONTACT"])),
};
const NAME_RE = /^[A-Za-z0-9_.-]{1,60}$/;

/** a stage's label map: one table of the data's labels and the model's (training) or the pipeline's (evaluation).
 *  train: a data label mapped -> renamed in the training data; a model label mapped -> the model's output renamed / merged
 *  (mean of the merged rows) / dropped (O). eval: the map renames labels on both sides (ground truth and predictions)
 *  before scoring; O = not scored. Both into one custom name works too. Applied when the stage runs, on copies. */
export function TrainMapPanel({ inputs, base, bases, map, edit, onMap, mode = "train", ignore = [], noBase }: {
  inputs: { node: FlowNode; role: string }[]; base: FlowNode | null; map: Record<string, string>; edit: boolean;
  onMap: (m: Record<string, string>) => void; mode?: "train" | "eval"; ignore?: string[];
  noBase?: boolean;                                       // a stage without a base model (Train Spark NER): labels as in the data
  bases?: FlowNode[];                                     // eval with several pipelines: their labels together
}) {
  const ev = mode === "eval";
  const other = ev ? "pipeline" : "model";
  const key = inputs.map((i) => `${i.node.kind}:${i.node.source}:${i.node.ref}`).join("|");
  const [stats] = usePoll(() => Promise.all(inputs.map((i) => api.labels(i.node.ref!, i.node.source || "config", i.node.kind || "conll").then((s) => s, () => null))), 0, [key]);
  const pl = ev && bases && bases.length > 1 ? bases : null;
  const [ml] = usePoll<any>(() => (pl
    ? Promise.all(pl.map((b) => api.pipelineLabels(b.ref!, b.source || "config", b.kind || "pipeline").catch(() => null)))
      .then((rs) => ({ labels: [...new Set(rs.flatMap((r) => r?.labels || []))] }))
    : !base?.ref ? Promise.resolve(null)
      : ev ? api.pipelineLabels(base.ref, base.source || "config", base.kind || "pipeline") : api.modelLabels(base.ref, base.source || "config")),
  0, [base?.ref, base?.source, base?.kind, mode, (pl || []).map((b) => `${b.source}:${b.ref}`).join("|")]);
  const [modelOnly, setModelOnly] = useState(true);
  const known = useMemo(() => new Set<string>(ml?.labels || []), [ml]);
  const ign = useMemo(() => new Set(ignore), [ignore.join(",")]);

  // which labels the connected data has (counts are in each data box's info, not here)
  const { data, missing } = useMemo(() => {
    const r: Record<string, true> = {}, miss: string[] = [];
    inputs.forEach((inp, k) => {
      const st = stats?.[k];
      if (!st) { miss.push(inp.node.ref!); return; }
      for (const lab of Object.keys(st.labels)) {
        const l2 = inp.node.label_map?.[lab] || lab;
        if (l2 !== "O") r[l2] = true;
      }
    });
    return { data: r, missing: miss };
  }, [stats, inputs]);

  if (!inputs.length) return null;
  const dataLabels = Object.keys(data).sort();
  const modelLabels: string[] = [...(ml?.labels || [])].sort();
  const both = dataLabels.filter((l) => known.has(l)), dataOnly = dataLabels.filter((l) => !known.has(l));
  const mOnly = modelLabels.filter((l) => !(l in data));
  const rows = [...both, ...dataOnly, ...(modelOnly ? mOnly : [])];
  const targets = [...new Set([...dataLabels, ...modelLabels, ...Object.values(map).filter((v) => v !== "O")])].sort();

  // the labels after the map, and where each one comes from
  const after: Record<string, { model: string[]; data: string[] }> = {};
  for (const l of modelLabels) { const t = map[l] || l; if (t !== "O" && !ign.has(l) && !ign.has(t)) (after[t] ||= { model: [], data: [] }).model.push(l); }
  for (const l of dataLabels) { const t = map[l] || l; if (t !== "O" && !ign.has(l) && !ign.has(t)) (after[t] ||= { model: [], data: [] }).data.push(l); }
  const finalLabels = Object.keys(after).sort();

  const set = (l: string, v: string) => {
    if (v === "__custom") {
      const name = (prompt(`Map ${l} to a new label name (letters, digits, _ . -):`, "") || "").trim();
      if (!name) return;
      if (!NAME_RE.test(name)) { alert("letters, digits, _ . - only"); return; }
      v = name;
    }
    const m = { ...map };
    if (!v || v === l) delete m[l]; else m[l] = v;
    onMap(m);
  };
  const suggest = () => {
    const m = { ...map };
    for (const l of dataOnly) {
      if (m[l]) continue;
      const cand = [SYN[l], SYN[l.toUpperCase()], l.toUpperCase(), l.replace(/-/g, "_").toUpperCase()].find((c) => c && known.has(c));
      if (cand) m[l] = cand;
    }
    onMap(m);
  };
  // the coarse scheme on top of the current map: an unmapped label -> its group; a mapped one follows its target
  // (OTHER_ID → IDNUM becomes OTHER_ID → ID), so no label is left one step short. O and ignored labels stay as they are.
  const coarse = () => {
    const m = { ...map };
    for (const l of new Set([...dataLabels, ...modelLabels])) {
      if (ign.has(l) || m[l] === "O") continue;
      const t = COARSE[m[l] || l];
      if (t && t !== l) m[l] = t;
    }
    onMap(m);
  };

  return (
    <div className="sec">
      <h4>label mapping <span className="a" style={{ cursor: "default", color: "var(--dim)" }}>{ev ? "applied before scoring" : "applied when training starts"}</span></h4>
      {!base?.ref && !noBase && <div className="note y" style={{ marginBottom: 6 }}>connect the {ev ? "pipeline" : "base ModernBERT model"} to see its labels</div>}
      {missing.length > 0 && <div className="note y" style={{ marginBottom: 6 }}>labels of {missing.join(", ")} appear once the file exists</div>}
      {ev && ml?.note && <div className="note" style={{ marginBottom: 6 }}>{ml.note}</div>}
      <div className="mono dim" style={{ fontSize: 11, marginBottom: 4 }}>
        {dataLabels.length} labels in the data{ml ? ` · ${modelLabels.length} in the ${other} · ${both.length} in both` : ""}
        {mOnly.length > 0 && <> · <label style={{ cursor: "pointer" }}><input type="checkbox" checked={modelOnly} onChange={(e) => setModelOnly(e.target.checked)} style={{ verticalAlign: -2 }} /> {other}-only labels</label></>}
      </div>
      <div className="mapscroll">
        <table className="ctable lbl">
          <colgroup><col /><col style={{ width: 46 }} /><col style={{ width: ev ? 60 : 46 }} /><col style={{ width: edit ? 124 : 90 }} /></colgroup>
          <thead><tr><th>label</th><th>data</th><th>{other}</th><th>{edit ? "map to" : "mapped"}</th></tr></thead>
          <tbody>{rows.map((l) => {
            const to = map[l], inD = l in data, inM = known.has(l), ig = ign.has(l);
            return (
              <tr key={l} className={ig ? "modelonly" : to ? "chg" : !inD ? "modelonly" : ""}>
                <td className="mono">{l}</td>
                <td className="mono">{inD ? <span className="g">✓</span> : <span className="dim">–</span>}</td>
                <td className="mono" title={ev && inM && ml?.seen && !(l in ml.seen) ? "from the pipeline's NER models; not predicted here yet" : undefined}>
                  {inM ? <span className="g">✓</span> : <span className="dim">–</span>}</td>
                <td>{ig ? <span className="mono dim" title="in the stage's ignored labels: not scored">ignored</span>
                  : edit
                  ? <select className="in" value={to || ""} onChange={(e) => set(l, e.target.value)}>
                      <option value="">keep</option>
                      <option value="O">O ({ev ? "not scored" : "drop"})</option>
                      {targets.filter((t) => t !== l).map((t) => <option key={t} value={t}>{t}{!known.has(t) && !(t in data) ? " (custom)" : ""}</option>)}
                      <option value="__custom">custom…</option>
                    </select>
                  : <span className={`mono ${to === "O" ? "r" : to ? "b" : "dim"}`}>{to ? (to === "O" ? (ev ? "O (not scored)" : "O (drop)") : `→ ${to}`) : "keep"}</span>}</td>
              </tr>);
          })}</tbody>
        </table>
      </div>
      {ml && finalLabels.length > 0 && <div className="mt">
        <div className="note">{ev ? `scored labels after mapping: ${finalLabels.length}` : `after mapping the model predicts ${finalLabels.length} labels:`}</div>
        <div className="row" style={{ gap: 4, marginTop: 4 }}>{finalLabels.map((t) => {
          const a = after[t], fresh = !a.model.length, untrained = !a.data.length, merged = a.model.length > 1 || (a.model.length === 1 && a.model[0] !== t);
          const tip = `${t} ← ${a.data.length ? "data " + a.data.join(" + ") : "no data"} · ${a.model.length ? `${other} ` + a.model.join(" + ") : ev ? "the pipeline has no such label" : "no model row (new)"}`;
          const from = [...new Set([...a.data, ...a.model])];
          const shown = ev ? (from.length > 1 || from.some((x) => x !== t) ? ` ← ${from.join("+")}` : "") : merged ? ` ← ${a.model.join("+")}` : "";
          return <span key={t} title={tip} className={`pill ${fresh ? "new" : untrained ? "stopped" : "done"}`}>{t}{shown}</span>;
        })}</div>
        <div className="note mt">{ev
          ? <><span className="g">green</span> = in the data and the pipeline · <span className="y">amber</span> = only in the data: the pipeline never gives this label (masked chunks still count as found) · grey = only the pipeline: its chunks of this label never match</>
          : <><span className="g">green</span> = in the model and in the data · <span className="y">amber</span> = new output row, learned from the data only · grey = from the model, no training data here</>}</div>
      </div>}
      {edit && <div className="acts mt">
        {ml && <button className="btn small" onClick={suggest} title={`obvious renames of data labels to labels the ${other} has (OTHER_ID → IDNUM, ...)`}>Suggest</button>}
        {ev && <button className="btn small" onClick={coarse} title="a coarse label scheme (+ OTHER_ID → ID): PATIENT/DOCTOR → NAME, HOSPITAL/CITY/... → LOCATION, IDNUM/MEDICALRECORD/... → ID, PHONE/EMAIL/... → CONTACT; AGE, DATE kept">Coarse labels</button>}
        {Object.keys(map).length > 0 && <button className="btn small" onClick={() => onMap({})}>Reset map</button>}
      </div>}
      {edit && <div className="note mt">{ev
        ? <>the map renames a label on both sides (ground truth and the pipeline's chunks) before scoring; map two names into one to score them as the same PHI · O = not scored. Your files and the pipeline never change. <b style={{ color: "var(--text)" }}>Save</b> (top right) keeps the map.</>
        : <>map a data label → it is renamed in the training data · map a model label → the model's output is renamed, merged (the merged row starts as their mean) or dropped (O) · map both into one custom name. Applied to copies when training starts; your files and models never change. <b style={{ color: "var(--text)" }}>Save</b> (top right) keeps the map.</>}</div>}
    </div>
  );
}
