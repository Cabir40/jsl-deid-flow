import type { Artifact, Config, FlowEdge, FlowNode, StageField } from "./api";
import { pipelineProblems } from "./pipeline";

// type column: a column of the stage's input (components/columns ColumnSelect)
export interface Field { key: string; label: string; type: "text" | "int" | "float" | "select" | "column" | "textarea" | "combo" | "bool" | "pipeline" | "parts"; options?: string[]; rows?: number; help?: string; def: (c: Config) => any; placeholder?: string; showKinds?: string[];
  show?: (params: Record<string, any>) => boolean;                        // only shown when this is true
  optionLabels?: Record<string, string>; helpFn?: (params: Record<string, any>) => string }
/** a select field's options as {value, label}; an older value not in the list stays selectable */
export function selectOptions(f: Field, value: any) {
  const o = (f.options || []).map((v) => ({ value: v, label: f.optionLabels?.[v] || v }));
  if (value && !(f.options || []).includes(value)) o.push({ value: String(value), label: `${value} (older)` });
  return o;
}
export const fieldHelp = (f: Field, params: Record<string, any>) => (f.helpFn ? f.helpFn(params || {}) : f.help);
/** is a setting shown: its show_if, and (show_kinds) only while an input of one of these kinds is connected / picked */
export const shown = (f: Field, params: Record<string, any>, kinds: (string | undefined)[] = []) =>
  (!f.show || f.show(params || {})) && (!f.showKinds || f.showKinds.some((k) => kinds.includes(k)));

const D = (c: Config, sec: string) => (c.defaults && c.defaults[sec]) || {};

// the parameters of each stage type come from its stage.yaml (stages/<category>/<stage>/, via /api/config); the hooks
// below only add help texts that change with the other settings
const FIELD_HOOKS: Record<string, Record<string, Partial<Field>>> = {
  split_data: {
    output: { helpFn: (p) => `→ ${Object.values(splitOutputs(p.output || "<input>", splitParts(p))).join(", ")} · the input's kind (notes, CoNLL or pre-annotation); identical note texts stay in one part` },
  },
  prediction: {
    mode: { helpFn: (p) => p.mode === "eval" ? "predictions, then scores against the input's labels: the input needs ground truth, so a CoNLL or a pre-annotation, not notes" : "the pipeline's predictions only; any input: notes, a CoNLL or a pre-annotation" },
    n_sample: { helpFn: (p) => (Number(p.n_sample) > 0 ? `a random sample of ${p.n_sample} notes from each dataset, taken before the split; the same N gives the same notes`
      : "every note of each dataset") + " · in the Flow, the \"use\" line under a dataset sets its own part (25% or 300) and wins" },
    split: { helpFn: (p) => p.split === "test_train" ? "the notes are split; both parts are pre-annotated, one after the other" : "every note, no split" },
    repartition: { helpFn: (p) => Number(p.repartition) > 0 ? `${p.repartition} Spark partitions per batch` : "auto: config.yaml spark.repartition (2 × CPUs)" },
    output: { helpFn: (p) => (p.output ? "Custom name" : "Automatic name for each dataset and pipeline")
      + (p.split === "test_train" ? " with _test and _train suffixes" : "") },
  },
};

/** a stage's settings form: its stage.yaml fields (+ the hooks above) */
export const toField = (f: StageField): Field => ({
    key: f.key, label: f.label, type: f.type, options: f.options, optionLabels: f.option_labels, help: f.help, placeholder: f.placeholder, showKinds: f.show_kinds, rows: f.rows,
    helpFn: f.option_help ? (p) => [f.option_help![p[f.key]], f.help].filter(Boolean).join(" · ") : undefined,
    def: () => f.default ?? "",
    show: f.hide ? () => false : f.show_if ? (p) => Object.entries(f.show_if!).every(([k, vs]) => (vs || []).includes(p[k])) : undefined,
});
export const stageFields = (c: Config | null, stage: string): Field[] =>
  (c?.stages[stage]?.fields || []).map((f) => ({ ...toField(f), ...(FIELD_HOOKS[stage]?.[f.key] || {}) }));

/** a training stage: its inputs have the train / eval role (stage.yaml inputs role), so its label map and "use" lines apply */
export const isTraining = (c: Config | null, stage?: string) => !!c?.stages[stage || ""]?.inputs.some((i) => i.role);

/** the stage type a job is of: stages can share one job (the three rule-based ones, the pretrained NER ones, the two PHI leak
 *  checks), so its params tell them apart */
export function stageOfJob(c: Config | null, j: { step: string; params?: any }): string {
  const p = j.params || {}, ks = Object.entries(c?.stages || {}).filter(([, s]) => s.step === j.step && !s.hidden).map(([k]) => k);
  if (ks.length < 2) return ks[0] || j.step;
  if (j.step === "rule_based") return ks.find((k) => c!.stages[k].rule_type === p.rule_set?.type) || ks[0];
  if (j.step === "pretrained_ner") return /^zeroshot/.test(p.hub || "") ? "zero_shot_ner" : /^flashbert/.test(p.hub || "") ? "flashbert" : "medical_ner";
  if (j.step === "audit") return p.phi_guard ? "phi_guard_check" : "audit";
  return ks[0];
}

/** a stage page's title and text (stage.yaml title, blurb) */
export function stagePage(c: Config | null, stage: string): { title: string; blurb: string } | null {
  const s = c?.stages[stage];
  return s ? { title: s.title || s.label, blurb: s.blurb } : null;
}

export type SplitPart = { name: string; pct: number | string };
/** a Data splitter's parts (same rule as stages/data/split_data/build.py parts_of): older settings have test % and dev % */
export function splitParts(p: Record<string, any>): SplitPart[] {
  if (Array.isArray(p.parts) && p.parts.length) return p.parts;
  const n = (v: any, d: number) => (v === undefined || v === "" || isNaN(Number(v)) ? d : Number(v));
  const t = n(p.test_pct, 20), d = n(p.dev_pct, 0);
  return [{ name: "train", pct: +(100 - t - d).toFixed(6) }, { name: "test", pct: t }, ...(d ? [{ name: "dev", pct: d }] : [])];
}
/** a Data splitter's output names (same rule as build.py split_outputs): <out>_train / _test / _dev, any other part <out>_part_<name> */
export function splitOutputs(out: string, parts: SplitPart[]): Record<string, string> {
  return Object.fromEntries(parts.filter((x) => String(x.name).trim()).map((x) => {
    const n = String(x.name).trim();
    return [n, ["train", "test", "dev"].includes(n) ? `${out}_${n}` : `${out}_part_${n}`];
  }));
}
/** Match stages/pipeline/prediction/build.py, in pipeline then dataset order. */
export function predictionOutputs(out: string, refs: string[], split?: string, pipes: string[] = []): string[][] {
  if (!out && (!refs.length || !pipes.length || [...refs, ...pipes].some((v) => !v))) return [];
  const bases = (pipes.length ? pipes : [""]).flatMap((pipe) => {
    const prefix = pipes.length > 1 ? `${out}_${pipe}` : out;
    return (refs.length ? refs : [""]).map((ref) =>
      !out ? `${ref}_pred_${pipe}` : refs.length > 1 ? `${prefix}_${ref}` : prefix);
  });
  return bases.map((b) => (split === "test_train" ? [`${b}_test`, `${b}_train`] : [b]));
}
export const PREDICTION_INPUTS = ["notes", "conll", "preannotation"];

export function predictionField(f: Field, params: Record<string, any>, inputs: { kind?: string; ref?: string }[]): Field {
  const refs = inputs.filter((a) => PREDICTION_INPUTS.includes(a.kind || "")).map((a) => a.ref || "");
  const pipes = inputs.filter((a) => ["pipeline", "base_pipeline"].includes(a.kind || "")).map((a) => a.ref || "");
  const names = predictionOutputs((params.output || "").trim(), refs, params.split, pipes).flat();
  if (!names.length) return f;
  const placeholder = refs.length === 1 && pipes.length === 1 ? `${refs[0]}_pred_${pipes[0]}` : f.placeholder;
  return { ...f, placeholder, helpFn: () => "→ " + names.slice(0, 4).join(", ") + (names.length > 4 ? ` + ${names.length - 4} more` : "") };
}

export const conllName = (file: string) => (file.trim().split("/").pop() || "").replace(/\.json$/i, "");

export function defaults(stage: string, c: Config | null): Record<string, any> {
  const out: Record<string, any> = {};
  if (!c) return out;
  for (const f of stageFields(c, stage)) out[f.key] = structuredClone(f.def(c));
  return out;
}

export const KIND_LABEL: Record<string, string> = {
  alab: "Annotation Lab JSON",
  notes: "notes", conll: "CoNLL", preannotation: "pre-annotation", pipeline: "pipeline", base_pipeline: "JSL pipeline", pretrained: "pretrained model", bert: "ModernBERT", ner: "NER model", guard: "nano guard", phi_guard: "PHI Guard", rule_based: "rule-based model",
};
export const KIND_COLOR: Record<string, string> = {
  alab: "var(--blue)",
  notes: "var(--blue)", preannotation: "var(--blue)", conll: "var(--orange)", pipeline: "var(--teal)", base_pipeline: "var(--teal)", pretrained: "var(--violet)", bert: "var(--teal)", ner: "var(--teal)", guard: "var(--violet)", phi_guard: "var(--violet)", rule_based: "var(--amber)",
};
export const KIND_BG: Record<string, string> = {
  alab: "#14283d",
  notes: "#14283d", preannotation: "#14283d", conll: "#36210f", pipeline: "#0f2f2b", base_pipeline: "#0f2f2b", pretrained: "#251d3d", bert: "#0f2f2b", ner: "#0f2f2b", guard: "#251d3d", phi_guard: "#251d3d", rule_based: "#33290f",
};
export const KIND_IC: Record<string, string> = { alab: "JSON", notes: "CSV", conll: "CNL", preannotation: "PQ", pipeline: "PPL", base_pipeline: "JSL", pretrained: "HUB", bert: "BRT", ner: "NER", guard: "NANO", phi_guard: "GRD", rule_based: "RUL" };
/** kinds a stage can make (data nodes of these kinds get an input handle) */
export const PRODUCED = new Set(["pipeline", "preannotation", "bert", "conll", "rule_based", "notes", "ner", "phi_guard"]);

/** what a stage still needs, from the flow's edges (same rule as server/stages.py `missing`) */
export function missingInputs(c: Config | null, stage: string, nodeId: string, nodes: Record<string, FlowNode>, edges: FlowEdge[], cat?: Artifact[] | null): string[] {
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
  if (stage === "custom_pipeline") {
    const boxes = edges.filter((e) => e.to === nodeId && nodes[e.from]?.type === "data").map((e) => nodes[e.from]);
    out.push(...pipelineProblems(c, nodes[nodeId]?.params?.stages || [], boxes.map((b) => ({ kind: b.kind!, ref: b.ref || "" })), cat));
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
