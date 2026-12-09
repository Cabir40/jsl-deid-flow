import type { Config, FlowEdge, FlowNode } from "./api";

// type column: a column of the stage's input (components/columns ColumnSelect)
export interface Field { key: string; label: string; type: "text" | "int" | "float" | "select" | "column"; options?: string[]; help?: string; def: (c: Config) => any;
  show?: (params: Record<string, any>) => boolean;                        // only shown when this is true
  optionLabels?: Record<string, string>; helpFn?: (params: Record<string, any>) => string }
/** a select field's options as {value, label}; an older value not in the list stays selectable */
export function selectOptions(f: Field, value: any) {
  const o = (f.options || []).map((v) => ({ value: v, label: f.optionLabels?.[v] || v }));
  if (value && !(f.options || []).includes(value)) o.push({ value: String(value), label: `${value} (older)` });
  return o;
}
export const fieldHelp = (f: Field, params: Record<string, any>) => (f.helpFn ? f.helpFn(params || {}) : f.help);
export const shown = (f: Field, params: Record<string, any>) => !f.show || f.show(params || {});

const D = (c: Config, sec: string) => (c.defaults && c.defaults[sec]) || {};

// the parameters of each stage type (inputs come from the flow's connections, or the pickers on a stage page)
const pct = (v: any, d: number) => (v === undefined || v === "" || isNaN(Number(v)) ? d : Number(v));
const shares = (p: Record<string, any>) => {
  const t = pct(p.test_pct, 20), d = pct(p.dev_pct, 0);
  return t <= 0 || t + d >= 100 ? "test above 0, test + dev below 100" : `train ${+(100 - t - d).toFixed(2)}% · test ${t}%${d ? ` · dev ${d}%` : ""}`;
};

export const FIELDS: Record<string, Field[]> = {
  split_data: [
    { key: "test_pct", label: "test %", type: "float", def: () => 20, helpFn: (p) => `${shares(p)} · train is the rest` },
    { key: "dev_pct", label: "dev % (0 = no dev part)", type: "float", def: () => 0, helpFn: (p) => shares(p) },
    { key: "stratify", label: "stratify by column (optional)", type: "column", def: () => "",
      help: "each value of the column keeps its share in every part (notes, pre-annotations); empty = a random split" },
    { key: "seed", label: "seed", type: "int", def: (c) => c.split?.random_state ?? 42, help: "the same input, shares and seed give the same parts" },
    { key: "existing", label: "outputs that exist", type: "select", options: ["stop", "replace"], optionLabels: { stop: "stop (keep them)", replace: "replace them" },
      def: () => "stop", help: "a run again writes the parts again only with replace" },
    { key: "output", label: "save as (empty = <input>_split)", type: "text", def: () => "",
      helpFn: (p) => `→ ${Object.values(splitOutputs(p.output || "<input>_split", pct(p.dev_pct, 0) > 0)).join(", ")} · the input's kind (notes, CoNLL or pre-annotation); identical note texts stay in one part` },
  ],
  // the rule set is picked from a list (components/rules RuleSetSelect); its name is the stage's output
  rule_based: [
    { key: "output", label: "rule set", type: "text", show: () => false, def: () => "name_cues" },
  ],
  build_pipeline: [
    { key: "mode", label: "with a ModernBERT model", type: "select", options: ["replace", "keep_zero_shot"],
      help: "replace: the base's NER block → ModernBERT · keep_zero_shot: ModernBERT + the base's zero-shot NER", def: () => "replace" },
    { key: "min_conf", label: "ModernBERT min confidence", type: "float", help: "drop ModernBERT spans below it; 0 = keep all", def: () => 0 },
    { key: "output", label: "save as (models/pipelines/…)", type: "text", def: () => "pipeline_new" },
  ],
  code_filter: [
    { key: "dedupe", label: "drop repeated note texts", type: "select", options: ["yes", "no"], help: "pre-annotations: each text once", def: () => "yes" },
    { key: "sample_n", label: "notes (0 = all)", type: "int", help: "a random sample: a quick look", def: () => 0 },
    { key: "output", label: "save as (data/conll/….conll)", type: "text", def: () => "silver_nocodes" },
  ],
  prediction: [
    { key: "mode", label: "mode", type: "select", options: ["predict", "eval"], optionLabels: { predict: "prediction only", eval: "prediction + evaluation" },
      helpFn: (p) => p.mode === "eval" ? "predictions, then scores against the input's labels: the input needs ground truth, so a CoNLL or a pre-annotation, not notes" : "the pipeline's predictions only; any input: notes, a CoNLL or a pre-annotation",
      def: () => "predict" },
    { key: "n_sample", label: "N sample, every dataset (0 = all)", type: "int", def: () => 0,
      helpFn: (p) => (Number(p.n_sample) > 0 ? `a random sample of ${p.n_sample} notes from each dataset, taken before the split; the same N gives the same notes`
        : "every note of each dataset") + " · in the Flow, the \"use\" line under a dataset sets its own part (25% or 300) and wins" },
    { key: "split", label: "split", type: "select", options: ["all", "test_train"], optionLabels: { all: "all", test_train: "test - train" },
      helpFn: (p) => p.split === "test_train" ? "the notes are split; both parts are pre-annotated, one after the other" : "every note, no split",
      def: () => "all" },
    { key: "test_size", label: "test size", type: "float", show: (p) => ["test_train", "test", "train"].includes(p.split),
      help: "share of the notes in the test part; train = the rest (0.25 → 25% test, 75% train)", def: (c) => c.split?.test_size ?? 0.25 },
    { key: "repartition", label: "partitions (0 = auto)", type: "int", def: () => 0,
      helpFn: (p) => Number(p.repartition) > 0 ? `${p.repartition} Spark partitions per batch` : "auto: config.yaml spark.repartition (2 × CPUs)" },
    { key: "output", label: "save as (data/preannotation/…)", type: "text", def: () => "pred_new",
      helpFn: (p) => (p.split === "test_train" ? `→ ${p.output || "…"}_test and ${p.output || "…"}_train` : `→ ${p.output || "…"}`)
        + ` · several datasets: one output each, ${p.output || "…"}_<dataset>${p.split === "test_train" ? "_test / _train" : ""}`
        + ` · several pipelines: each one over each dataset, ${p.output || "…"}_<pipeline>_…` },
  ],
  audit: [
    { key: "size", label: "window (chars)", type: "int", def: (c) => D(c, "audit").size ?? 1200 },
    { key: "overlap", label: "overlap (chars)", type: "int", def: (c) => D(c, "audit").overlap ?? 200 },
    { key: "threshold", label: "threshold P(leak)", type: "float", def: (c) => D(c, "audit").threshold ?? 0.5 },
    { key: "sample_n", label: "notes per dataset (0 = all)", type: "int", def: (c) => D(c, "audit").sample_n ?? 0 },
    { key: "threads", label: "guard threads (0 = auto)", type: "int", def: (c) => Number(c.threads.audit) || 0 },
    { key: "workers", label: "guard processes (0 = auto)", type: "int", def: (c) => Number(c.threads.audit_workers) || 0 },
  ],
  train_bert: [
    { key: "epochs", label: "epochs", type: "float", def: (c) => D(c, "train_bert").epochs ?? 3 },
    { key: "lr", label: "learning rate", type: "float", def: (c) => D(c, "train_bert").lr ?? 2e-5 },
    { key: "batch", label: "batch", type: "int", def: (c) => D(c, "train_bert").batch ?? 16 },
    { key: "max_len", label: "max length", type: "int", def: (c) => D(c, "train_bert").max_len ?? 512 },
    { key: "seed", label: "seed", type: "int", def: (c) => D(c, "train_bert").seed ?? 13 },
    { key: "threads", label: "CPU threads (0 = every vCPU)", type: "int", def: (c) => Number(c.threads.train) || 0 },
    { key: "output", label: "save as (models/bert/…)", type: "text", def: () => "bert_new_ft" },
  ],
};

/** a Prediction stage's output names per dataset (same rule as server/stages.py prediction_outputs): one dataset ->
 *  <out> (test - train: <out>_test, <out>_train); several -> <out>_<dataset> (+ _test / _train) */
/** a Data splitter's output names (same rule as server/stages.py split_outputs) */
export function splitOutputs(out: string, dev: boolean): Record<string, string> {
  return { train: `${out}_train`, test: `${out}_test`, ...(dev ? { dev: `${out}_dev` } : {}) };
}
/** a Prediction's output names (same rule as server/stages.py prediction_outputs); several pipelines: one list per
 *  pipeline and dataset, <out>_<pipeline>[_<dataset>][_test / _train] */
export function predictionOutputs(out: string, refs: string[], split?: string, pipes?: string[]): string[][] {
  const outs = (pipes || []).length <= 1 ? [out] : pipes!.map((p) => `${out}_${p}`);
  const bases = outs.flatMap((o) => (refs.length <= 1 ? [o] : refs.map((r) => `${o}_${r}`)));
  return bases.map((b) => (split === "test_train" ? [`${b}_test`, `${b}_train`] : [b]));
}
export const PREDICTION_INPUTS = ["notes", "conll", "preannotation"];

export const STAGE_ORDER = ["split_data", "rule_based", "build_pipeline", "prediction", "code_filter", "audit", "train_bert"];
export const STAGE_PAGE: Record<string, { title: string; n: string; blurb: string }> = {
  split_data: { title: "Data splitter", n: "1", blurb: "Notes, a CoNLL or a pre-annotation → train / test (/ dev) parts of the same kind, by percentage; optionally stratified by a column so each value keeps its share in every part. Identical note texts always stay in one part (no note in two parts); a CoNLL is split by note. The same input, shares and seed give the same parts." },
  rule_based: { title: "Rule-based models", n: "2", blurb: "A rule set (regex, contextual or phrases; models/rule_based/<name>/rules.yaml) built into its Spark NLP annotator: RegexMatcherInternal, ContextualParser or TextMatcherInternal. The fitted model is saved next to its rules and tried on an example note; in the Flow, connect its box to Build Pipeline to add it to a pipeline." },
  build_pipeline: { title: "Build Pipeline", n: "3", blurb: "A JSL de-id pipeline (or a saved one) as the base, + optionally a trained ModernBERT model as its NER stage, + rule sets as rule stages; saved as a pipeline and tested on an example note." },
  prediction: { title: "Prediction", n: "4", blurb: "A pipeline labels notes, a CoNLL (its text rebuilt from the tokens) or a pre-annotation, batch by batch. Every finished batch is saved at once; the same output name continues at the first missing batch. Mode prediction + evaluation also scores the predictions against a CoNLL's or pre-annotation's labels: found, recall, precision, F1 and leaked chunks per label, with every miss and false positive in its text. The label map is in the flow." },
  code_filter: { title: "Code filter", n: "5", blurb: "Label audit (vendor/code_filter.py): ID-labelled chunks that are clinical concept codes (SNOMED, CPT, ICD, LOINC, GUIDs) go back to O. Writes a cleaned CoNLL (gold format) for training, and codes_removed.csv." },
  audit: { title: "PHI leak check", n: "6", blurb: "Windowed PHI leak check with the guard (DM) model: masked text is cut into overlapping windows, each one is scored, and a note is flagged when any window has P(leak) ≥ the threshold." },
  train_bert: { title: "Training", n: "7", blurb: "Fine-tune a ModernBERT PHI NER model with vendor/finetune_phi.py on CoNLL files or pre-annotations (made a CoNLL first, as the Code filter stage does)." },
};

export function defaults(stage: string, c: Config | null): Record<string, any> {
  const out: Record<string, any> = {};
  if (!c) return out;
  for (const f of FIELDS[stage] || []) out[f.key] = f.def(c);
  return out;
}

export const KIND_LABEL: Record<string, string> = {
  notes: "notes", conll: "CoNLL", preannotation: "pre-annotation", pipeline: "pipeline", base_pipeline: "JSL pipeline", bert: "ModernBERT", guard: "guard model", rule_based: "rule set",
};
export const KIND_COLOR: Record<string, string> = {
  notes: "var(--blue)", preannotation: "var(--blue)", conll: "var(--orange)", pipeline: "var(--teal)", base_pipeline: "var(--teal)", bert: "var(--teal)", guard: "var(--violet)", rule_based: "var(--amber)",
};
export const KIND_BG: Record<string, string> = {
  notes: "#14283d", preannotation: "#14283d", conll: "#36210f", pipeline: "#0f2f2b", base_pipeline: "#0f2f2b", bert: "#0f2f2b", guard: "#251d3d", rule_based: "#33290f",
};
export const KIND_IC: Record<string, string> = { notes: "CSV", conll: "CNL", preannotation: "PQ", pipeline: "PPL", base_pipeline: "JSL", bert: "BRT", guard: "GRD", rule_based: "RUL" };
/** kinds a stage can make (data nodes of these kinds get an input handle) */
export const PRODUCED = new Set(["pipeline", "preannotation", "bert", "conll", "rule_based", "notes"]);

/** what a stage still needs, from the flow's edges (same rule as server/stages.py `missing`) */
export function missingInputs(c: Config | null, stage: string, nodeId: string, nodes: Record<string, FlowNode>, edges: FlowEdge[]): string[] {
  if (!c) return [];
  const spec = c.stages[stage];
  if (!spec) return [`'${c.coming[stage] || stage}' can't run yet (next version)`];
  const counts: Record<string, number> = {};
  for (const e of edges) {
    if (e.to !== nodeId) continue;
    const src = nodes[e.from];
    if (!src || src.type !== "data") continue;
    const inp = spec.inputs.find((i) => i.kinds.includes(src.kind!) && (i.role == null || (e.role || "train") === i.role));
    if (inp) counts[inp.key] = (counts[inp.key] || 0) + 1;
  }
  const out: string[] = [];
  if (stage === "prediction") {
    const data = edges.filter((e) => e.to === nodeId && nodes[e.from]?.type === "data" && PREDICTION_INPUTS.includes(nodes[e.from]?.kind || "")).map((e) => nodes[e.from]);
    if (nodes[nodeId]?.params?.mode === "eval" && data.some((d) => d.kind === "notes"))
      out.push("evaluation needs ground truth: notes have none, connect a CoNLL or a pre-annotation (or switch to prediction only)");
    const refs = data.map((d) => d.ref || ""), dup = [...new Set(refs.filter((r, i) => r && refs.indexOf(r) !== i))];
    if (dup.length) out.push(`two inputs are called ${dup.join(", ")}: their outputs would get the same name`);
  }
  for (const i of spec.inputs) {
    const n = counts[i.key] || 0, what = i.kinds.map((k) => KIND_LABEL[k] || k).join(" / ");
    if (n < i.min) out.push(`${i.key}: needs ${i.min === 1 ? "a" : i.min} ${what}${i.max > 1 ? " (or more)" : ""}`);
    if (n > i.max) out.push(`${i.key}: only ${i.max} ${what} allowed, ${n} connected`);
  }
  return out;
}

/** can `src` feed `dst`? -> null if yes, else the reason */
export function connectionProblem(c: Config | null, src?: FlowNode, dst?: FlowNode, hasProducer?: boolean): string | null {
  if (!c || !src || !dst) return "unknown node";
  if (src.id === dst.id) return "a node can't connect to itself";
  if (src.type === "data" && dst.type === "stage") {
    const spec = c.stages[dst.stage!];
    if (!spec) return `${c.coming[dst.stage!] || dst.stage} is not built yet`;
    const kinds = new Set(spec.inputs.flatMap((i) => i.kinds));
    return kinds.has(src.kind!) ? null : `${spec.label} doesn't take ${KIND_LABEL[src.kind!] || src.kind} (takes ${[...kinds].map((k) => KIND_LABEL[k]).join(", ")})`;
  }
  if (src.type === "stage" && dst.type === "data") {
    const spec = c.stages[src.stage!];
    if (!spec || !spec.out) return `${spec?.label || src.stage} makes no output file`;
    if (spec.out !== dst.kind) return `${spec.label} makes a ${KIND_LABEL[spec.out]}, not a ${KIND_LABEL[dst.kind!]}`;
    if (hasProducer) return `${dst.ref} is already made by another stage`;
    return null;
  }
  return src.type === "stage" ? "connect a stage to its output, then the output to the next stage" : "connect data to a stage";
}
