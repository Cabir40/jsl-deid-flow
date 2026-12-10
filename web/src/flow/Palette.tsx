import { useState } from "react";
import { api, type Artifact, type Config, type FlowNode } from "../api";
import { Modal, Select, TextIn, useApp } from "../components/ui";
import { KIND_BG, KIND_COLOR, KIND_IC, KIND_LABEL } from "../stages";
import { typeFor } from "../pipeline";

export const DND = "application/x-deidflow-item";
type Item = { ref: string; source: "config" | "app" };

// the left panel's groups: by what a thing is, wherever it comes from (Models Hub, imported, made by a stage)
const GROUPS: { key: string; label: string; kinds: string[]; box?: string; hub?: string }[] = [   // box: "+" adds an empty box of this kind, to upload into
  { key: "notes", label: "Notes", kinds: ["notes"], box: "notes" },
  { key: "conll", label: "CoNLLs", kinds: ["conll"], box: "conll" },
  { key: "pre", label: "Pre-annotations", kinds: ["preannotation"], box: "preannotation" },
  { key: "pipeline", label: "Pipelines", kinds: ["base_pipeline", "pipeline"], box: "pipeline", hub: "base_pipeline" },
  { key: "ner", label: "NER models", kinds: ["pretrained", "bert", "ner"], box: "bert", hub: "pretrained" },
  { key: "rules", label: "Rule-based models", kinds: ["rule_based", "pretrained"], hub: "pretrained" },
  { key: "decision", label: "Decision models", kinds: ["phi_guard", "guard"] },
];
/** the small tag on an item: what kind of model it is, where a group mixes them */
const tag = (a: Artifact) => a.kind === "base_pipeline" ? "JSL" : a.kind === "bert" ? "ModernBERT"
  : a.kind === "pretrained" || a.kind === "ner" ? (/zeroshot|zero-shot/i.test(a.detail) ? "zero-shot" : /flashbert/i.test(a.detail) ? "FlashBERT" : "medical") : a.kind === "guard" ? "nano" : a.kind === "phi_guard" ? (a.detail.startsWith("DecisionModel") ? "JSL" : "PHI Guard") : "";

/** the Flow's left panel in Edit mode: the inputs and outputs by name, and the stages; double-click or drag onto the canvas */
export function Palette({ cfg, defs, addStage, addData }: { cfg: Config; defs: Record<string, FlowNode>; addStage: (s: string) => void;
  addData: (k: string, at?: { x: number; y: number }, item?: Item) => void }) {
  const { toast, cat } = useApp();
  const [tab, setTab0] = useState(() => localStorage.getItem("palette_tab") || "data");
  const setTab = (t: string) => { setTab0(t); localStorage.setItem("palette_tab", t); };
  const [q, setQ] = useState("");
  const [shut, setShut] = useState<Record<string, boolean>>({});
  const [hub, setHub] = useState("");
  const drag = (type: "stage" | "data", key: string, item?: Item) => (e: React.DragEvent) => {
    e.dataTransfer.setData(DND, JSON.stringify({ type, key, item }));
    e.dataTransfer.effectAllowed = "copy";
  };
  const hint = () => toast("double-click to add it, or drag it onto the canvas");
  const inFlow = new Set(Object.values(defs).filter((d) => d.type === "data").map((d) => `${d.source}:${d.kind}:${d.ref}`));
  const find = (a: Artifact) => !q || a.ref.toLowerCase().includes(q.toLowerCase()) || a.detail.toLowerCase().includes(q.toLowerCase());
  return (
    <div className="palette">
      <div className="seg ptabs"><a className={tab === "data" ? "on" : ""} onClick={() => setTab("data")}>Inputs & outputs</a><a className={tab === "stages" ? "on" : ""} onClick={() => setTab("stages")}>Stages</a></div>
      {tab === "stages" ? (cfg.groups || []).map((g) => <div key={g.key} className="pgrp">
        <div className="pgl">{g.label}</div>
        {g.stages.map((k) => { const s = cfg.stages[k]; return <div key={k} className="pi" draggable onDragStart={drag("stage", k)}
          onClick={hint} onDoubleClick={() => addStage(k)} title="double-click to add · or drag onto the canvas"><i>{s.icon}</i>{s.label}</div>; })}
        {g.coming.map((k) => <div key={k} className="pi off" title="next version"><i>·</i>{cfg.coming[k]}<span className="soon">soon</span></div>)}
      </div>) : <>
        <input className="in" style={{ width: "100%", marginTop: 8 }} placeholder="find by name…" value={q} onChange={(e) => setQ(e.target.value)} />
        {GROUPS.map((g) => {
          const its = g.kinds.flatMap((k) => (cat || []).filter((a) => a.kind === k && a.exists !== false && find(a) && (k !== "pretrained" || (typeFor(cfg, a) === "rules") === (g.key === "rules"))));
          if (q && !its.length) return null;
          const closed = !q && (shut[g.key] ?? its.length > 12);
          return <div key={g.key} className="psec">
            <h6 className="click" onClick={() => setShut({ ...shut, [g.key]: !closed })}><span className="tri">{its.length ? (closed ? "▸" : "▾") : " "}</span>{g.label}<span className="cnt">{its.length}</span>
              <span className="acts2" onClick={(e) => e.stopPropagation()}>
                {g.hub && <span className="link" title="add one from the JSL Models Hub by name" onClick={() => setHub(g.hub!)}>hub</span>}
                {g.box && <span className="add" title={`an empty ${KIND_LABEL[g.box]} box: upload or pick one in the inspector`} onClick={() => addData(g.box!)}>+</span>}</span></h6>
            {!closed && its.map((a) => { const item: Item = { ref: a.ref, source: a.source }, used = inFlow.has(a.id), t = tag(a); return (
              <div key={a.id} className={`pi d ${used ? "used" : ""}`} draggable onDragStart={drag("data", a.kind, item)} onClick={hint} onDoubleClick={() => addData(a.kind, undefined, item)}
                title={`${a.ref}\n${KIND_LABEL[a.kind]} · ${a.detail}${used ? "\nin this flow" : ""}\ndouble-click to add · or drag onto the canvas`}>
                <i style={{ color: KIND_COLOR[a.kind], background: KIND_BG[a.kind] }}>{KIND_IC[a.kind][0]}</i><span className="nm">{a.ref}</span>{t && <span className="tag">{t}</span>}{used && <span className="dot" />}</div>); })}
          </div>; })}
        {q && !(cat || []).some((a) => a.exists !== false && GROUPS.some((g) => g.kinds.includes(a.kind)) && find(a)) && <div className="note" style={{ margin: 6 }}>nothing found</div>}
      </>}
      <div className="tip">double-click to add · or drag onto the canvas{tab === "data" ? " · ● = in this flow" : " · drag from a box's right ● onto a stage to connect · Ctrl+Z undo"}</div>
      {hub && <HubDialog kind0={hub} onClose={() => setHub("")} />}
    </div>
  );
}

const HUB = ["zeroshot_ner_deid_subentity_merged_medium", "zeroshot_ner_deid_subentity_merged_large", "zeroshot_ner_deid_subentity_docwise_medium", "zeroshot_ner_deid_subentity_docwise_large",
  "zeroshot_ner_deid_generic_docwise_medium", "zeroshot_ner_deid_generic_docwise_large", "zeroshot_ner_deid_subentity_nonMedical_medium", "zeroshot_ner_deid_subentity_nonMedical_large",
  "zeroshot_ner_clinical_medium", "zeroshot_ner_clinical_large", "zeroshot_ner_generic_medium", "zeroshot_ner_generic_large", "zeroshot_multitask_base", "zeroshot_multitask_generic",
  "zeroshot_multitask_deid_cda", "zeroshot_multitask_deid_cda_large", "ner_deid_subentity_docwise", "ner_deid_generic_docwise", "ner_deid_subentity_augmented_v2",
  "flashbert_token_classifier_ner_deid_subentity_v4", "flashbert_token_classifier_ner_deid_subentity_v3", "flashbert_token_classifier_ner_deid_subentity_v2"];

/** a pretrained model or pipeline of the JSL Models Hub, by name, into the library */
function HubDialog({ kind0, onClose }: { kind0: string; onClose: () => void }) {
  const { toast, reloadCat } = useApp();
  const [kind, setKind] = useState(kind0);
  const [ref, setRef] = useState("");
  const [name, setName] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const nm = name || ref.trim().replace(/^zeroshot_ner_/, "zeroshot_").replace(/^clinical_deidentification_/, "").slice(0, 80);
  const add = () => api.libImport({ kind, name: nm, source: { type: "jsl", ref: ref.trim() }, relink_bert: null })
    .then(() => { toast(`added ${nm}`, "ok"); reloadCat(); onClose(); }).catch((e) => setErr(e.message));
  return (
    <Modal title="Add from the JSL Models Hub" onClose={onClose}
      actions={<><button className="btn" onClick={onClose}>Cancel</button><button className="btn primary" disabled={!ref.trim()} onClick={add}>Add</button></>}>
      <div className="field"><label>what</label><Select value={kind} options={[{ value: "pretrained", label: "NER or rule model (connect to a pipeline stage)" }, { value: "base_pipeline", label: "de-identification pipeline" }]} onChange={setKind} /></div>
      <div className="field mt"><label>Models Hub name</label>
        <input className="in" style={{ width: "100%" }} list="hub-names" value={ref} onChange={(e) => { setRef(e.target.value); setErr(null); }}
          placeholder={kind === "pretrained" ? "zeroshot_ner_deid_subentity_merged_large" : "clinical_deidentification_docwise_benchmark_optimized_v2"} />
        {kind === "pretrained" && <datalist id="hub-names">{HUB.map((h) => <option key={h} value={h} />)}</datalist>}
        <div className="help">{kind === "pretrained" ? "zeroshot_ner… · zeroshot_multitask… · ner_… (clinical embeddings) · flashbert… · bert_token_classifier_ner… · rule models: …_parser, …_matcher" : "a pretrained de-identification pipeline"} · downloaded with the licence on first use</div></div>
      <div className="field mt"><label>name in the app</label><TextIn value={nm} onChange={setName} /></div>
      {err && <div className="errbox">{err}</div>}
    </Modal>
  );
}
