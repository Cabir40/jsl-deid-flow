// the list of stages of a Custom Pipeline: which columns a stage can read, what is wrong, insert / delete / move / rename
import type { AnnField, Annotator, Artifact, Config, PStage } from "./api";

export type Model = Pick<Artifact, "kind" | "ref" | "source" | "detail">;
type Role = NonNullable<Annotator["reads"]>[number];
export const annotators = (c: Config | null) => c?.stages.custom_pipeline?.annotators || {};
export const modelKey = (m?: { kind: string; ref: string }) => (m ? `${m.kind}:${m.ref}` : "");
const list = (v: any): string[] => (Array.isArray(v) ? v : v ? [v] : []);
export const readsOf = (s: PStage) => Object.values(s.in || {}).flatMap(list);

/** what a Models Hub name is, as deidflow/pretrained.py TYPES; null: not a model the app can add */
export const hubType = (name: string): string | null => /^zeroshot_multitask/.test(name) ? "multitask" : /^zeroshot_ner/.test(name) ? "zero_shot" : /^flashbert_token_classifier_ner/.test(name) ? "flashbert"
  : /^(bert_token_classifier_ner|ner_)/.test(name) ? "ner" : /^clinical_deidentification_[a-z0-9_]+:\w+$/.test(name) ? "hub_stage" : /^(email|url|ip|date)_matcher$/.test(name) ? "hub_regex" : /^[a-z0-9_]+_(matcher|parser)$/.test(name) ? "hub_rules" : null;
/** the Models Hub name behind a pretrained model's name in the app */
export const hubName = (m: { ref: string; detail?: string }) => (m.detail || "").split(" · ")[0] || m.ref;
const HUB_RULES = ["hub_regex", "hub_rules", "hub_stage"];
/** can a stage of this type (ner, rules) use the model: the Models Hub has both kinds */
export const fits = (c: Config | null, type: string, m: { kind: string; ref: string; detail?: string }) =>
  !!annotators(c)[type]?.kinds?.includes(m.kind) && (m.kind !== "pretrained" || HUB_RULES.includes(hubType(hubName(m)) || "") === (type === "rules"));
export const typeFor = (c: Config | null, m: { kind: string; ref: string; detail?: string }) => (fits(c, "rules", m) ? "rules" : "ner");

/** the kind of a stage's model: bert, ner, zero_shot, multitask, flashbert; rules, regex, hub_rules, hub_regex */
export const modelType = (c: Config | null, m?: { kind: string; ref: string }, cat?: Model[] | null): string => {
  const x = cat?.find((y) => modelKey(y) === modelKey(m)), d = x?.detail || "";
  if (m?.kind === "bert") return "bert";
  if (m?.kind === "rule_based") return d.startsWith("regex") ? "regex" : "rules";
  return (m?.kind === "pretrained" && hubType(hubName(x || m))) || "ner";
};
/** it reads a text and its tokens: they have to belong together */
const both = (t: Annotator) => !!t.reads?.some((r) => r.key === "text") && !!t.reads?.some((r) => r.key === "token");
/** models that read the text alone, no tokens */
const TEXT_ONLY = ["bert", "flashbert", "multitask", "regex", "hub_regex"];

export const settings = (t: Annotator, s: PStage) => Object.fromEntries((t.fields || []).map((f) => [f.key, s.set?.[f.key] ?? f.default ?? ""]));
const on = (x: { show_if?: Record<string, any[]> }, v: Record<string, any>) => Object.entries(x.show_if || {}).every(([k, vs]) => vs.includes(v[k]));
export const fieldsOf = (t: Annotator, s: PStage, mt: string): AnnField[] => { const v = settings(t, s); return (t.fields || []).filter((f) => on(f, v) && (!f.for || f.for.includes(mt))); };
export const rolesOf = (t: Annotator, s: PStage, mt: string): Role[] => { const v = settings(t, s); return (t.reads || []).filter((r) => on(r, v) && !(t.kinds && r.key === "token" && TEXT_ONLY.includes(mt))); };

/** the columns made by the stages above stage i: {col, type, of: the text a token column is made from} */
export function columnsAbove(c: Config | null, stages: PStage[], i: number) {
  const T = annotators(c);
  return stages.slice(0, i).map((s) => ({ col: s.out, type: T[s.type]?.makes || "", of: String(s.in?.text || "") }));
}

/** what is wrong with stage i (same rules as stages/pipeline/custom_pipeline/build.py check) */
export function stageProblems(c: Config | null, stages: PStage[], i: number, cat?: Model[] | null): string[] {
  const s = stages[i], t = annotators(c)[s.type], out: string[] = [];
  if (!t) return [`unknown annotator ${s.type}`];
  const above = columnsAbove(c, stages, i), mt = modelType(c, s.model, cat);
  if (t.kinds) {
    if (!s.model?.ref) out.push("choose a model");
    else if (s.model.kind === "rule_based" && cat && !cat.some((m) => modelKey(m) === modelKey(s.model)))
      out.push(`Missing rule ${s.model.ref}. Import it or select a rule for this stage.`);
    else if (stages.slice(0, i).some((x) => modelKey(x.model) === modelKey(s.model))) out.push(`${s.model.ref} is used twice`);
    else if (s.model.kind === "bert" && stages.slice(0, i).some((x) => x.model?.kind === "bert")) out.push("only one ModernBERT model fits in a pipeline");
  }
  for (const r of rolesOf(t, s, mt)) {
    const cols = list(s.in?.[r.key]);
    if (!cols.length) out.push(r.many ? "no inputs yet: insert a model above, or delete this stage" : `choose a ${r.type} column as input`);
    for (const x of cols) {
      const a = above.find((y) => y.col === x);
      if (!a) out.push(stages.slice(i + 1).some((y) => y.out === x) ? `input ${x} is made further down: move this stage below it` : `input ${x}: no stage makes it`);
      else if (a.type !== r.type) out.push(`input ${x} is a ${a.type} column, not ${r.type}`);
      else if (r.key === "token" && both(t) && a.of !== s.in?.text) out.push(`${x} holds the tokens of ${a.of}, not of ${s.in?.text}`);
    }
  }
  if (!/^[A-Za-z_]\w{0,99}$/.test(s.out || "") || s.out === "text") out.push("the output needs a name: letters, digits, _");
  else if (above.some((x) => x.col === s.out)) out.push(`output ${s.out}: a stage above makes it already`);
  return out;
}
/** a chunk column nobody reads: its chunks are lost */
export const unread = (c: Config | null, stages: PStage[], i: number) =>
  annotators(c)[stages[i].type]?.makes === "chunk" && stages[i].out !== "ner_chunk" && !stages.slice(i + 1).some((s) => readsOf(s).includes(stages[i].out));

/** the whole list; boxes: in the Flow, the models connected to the stage */
export function pipelineProblems(c: Config | null, stages: PStage[], boxes?: { kind: string; ref: string }[], cat?: Model[] | null): string[] {
  const T = annotators(c);
  const out = stages.flatMap((s, i) => stageProblems(c, stages, i, cat).map((p) => `stage ${i + 1} · ${T[s.type]?.title || s.type}: ${p}`));
  if (!stages.some((s) => s.out === "ner_chunk" && T[s.type]?.makes === "chunk")) out.push("no stage makes the chunk column ner_chunk: Prediction and evaluation read it");
  for (const b of boxes || []) if (!stages.some((s) => modelKey(s.model) === modelKey(b))) out.push(`${b.ref} is connected, but no stage uses it`);
  for (const s of boxes ? stages : []) if (s.model?.ref && !boxes!.some((b) => modelKey(b) === modelKey(s.model))) out.push(`${s.model.ref} is not connected`);
  return out;
}

const clean = (s: string) => s.replace(/[^A-Za-z0-9_]/g, "_");
const outName = (t: Annotator, m?: { kind: string; ref: string; detail?: string }) => !m ? t.out || "column" : m.kind === "bert" ? "ner_deid_modernbert" : m.kind === "rule_based" ? `entity_rules_${clean(m.ref)}` : HUB_RULES.includes(hubType(hubName(m)) || "") ? `entity_${clean(m.ref)}` : `${/^ner_/.test(m.ref) ? "" : "ner_"}${clean(m.ref)}_chunk`;

/** the columns a new stage reads at place i: the usual ones, else the nearest above */
function wire(c: Config | null, stages: PStage[], i: number, s: PStage, mt: string): PStage {
  const above = columnsAbove(c, stages, i), used = new Set(stages.slice(0, i).flatMap(readsOf)), inp: Record<string, string | string[]> = {};
  for (const r of annotators(c)[s.type].reads || []) {
    const ok = above.filter((x) => x.type === r.type);
    if (r.many) { inp[r.key] = ok.filter((x) => !used.has(x.col)).map((x) => x.col); continue; }   // the chunks nobody merged yet
    let prefer = r.prefer || [];
    if (r.key === "text" && ["flashbert", "multitask"].includes(mt)) prefer = ["document"];           // they read the whole note
    if (r.key === "text" && s.out === "token_doc") prefer = ["document"];
    if (r.key === "text" && s.type === "rules" && !TEXT_ONLY.includes(mt)) {                                   // it needs tokens of the same text: the whole note's, else the pieces'
      const tok = above.filter((x) => x.type === "token");
      if (!tok.some((x) => x.of === "document") && tok.length) prefer = [tok[tok.length - 1].of, ...prefer];
    }
    const same = r.key === "token" && both(annotators(c)[s.type]) ? ok.filter((x) => x.of === inp.text) : ok;
    inp[r.key] = prefer.map((p) => same.find((x) => x.col === p)?.col).find(Boolean) || same[same.length - 1]?.col || "";
  }
  return { ...s, in: inp };
}

/** the merger below i that should read a new model's chunks: one that reads the same kind of model, else an empty one, else the first */
function mergerFor(stages: PStage[], i: number, type: string): number {
  const ms = stages.map((s, k) => ({ s, k })).filter(({ s, k }) => k >= i && s.type === "ChunkMergeModel");
  const made = (t: string) => new Set(stages.filter((s) => s.type === t || (t === "ner" && s.type === "NerConverterInternal")).map((s) => s.out));
  const mine = made(type), other = made(type === "ner" ? "rules" : "ner");
  return (ms.find(({ s }) => readsOf(s).some((x) => mine.has(x))) || ms.find(({ s }) => !readsOf(s).length && /rule/.test(s.out) === (type === "rules"))
    || ms.find(({ s }) => !readsOf(s).some((x) => other.has(x))) || ms[0])?.k ?? -1;
}

/** a new stage at place i, its columns chosen; a model's chunks also go into a merger below */
export function insertStage(c: Config | null, stages: PStage[], i: number, type: string, model?: Model, cat?: Model[] | null): PStage[] {
  const T = annotators(c), t = T[type], taken = new Set(stages.map((s) => s.out));
  // a column stages below wait for (its stage was deleted): the new stage makes it
  const wanted = model ? undefined : stages.slice(i).flatMap((s) => (T[s.type]?.reads || []).filter((r) => r.type === t.makes).flatMap((r) => list(s.in?.[r.key]))).find((x) => x && !taken.has(x));
  const base = wanted || (type === "SentenceDetector" && taken.has("splitter") ? "sentence" : outName(t, model));
  let out = base;
  for (let k = 2; taken.has(out); k++) out = `${base}_${k}`;
  const set = !model && type === "LightDeIdentification" && (taken.has("masked") || wanted === "obfuscated") ? { mode: "obfuscate" } : undefined;
  if (set && out.startsWith("masked") && !taken.has("obfuscated")) out = "obfuscated";
  const s = wire(c, stages, i, { type, out, ...(set ? { set } : {}), ...(model ? { model: { kind: model.kind, ref: model.ref, source: model.source } } : {}) }, modelType(c, model, cat));
  const next = [...stages.slice(0, i), s, ...stages.slice(i)];
  if (!t.kinds && type !== "NerConverterInternal") return next;
  const k = mergerFor(next, i + 1, type === "rules" ? "rules" : "ner");
  return next.map((x, n) => (n === k ? { ...x, in: { ...x.in, chunks: [...list(x.in?.chunks), out] } } : x));
}

/** where a model goes without a place given: behind the last one of its kind, else before the first merger */
export function placeFor(stages: PStage[], type: string): number {
  const last = stages.map((s) => s.type).lastIndexOf(type);
  if (last >= 0) return last + 1;
  const k = stages.findIndex((s) => s.type === "ChunkMergeModel" && (type === "ner" || /rule/.test(s.out)));
  const first = stages.findIndex((s) => s.type === "ChunkMergeModel");
  return k >= 0 ? k : first >= 0 ? first : stages.length;
}

/** the default list: its model stages (pick) get the first model of their kind the app has; null: nothing to fill in */
export function fillPicks(c: Config | null, stages: PStage[], cat: Model[]): PStage[] | null {
  let out = stages;
  stages.forEach((s, i) => {
    const m = s.pick && !s.model && cat.find((x) => (s.pick === "bert" ? x.kind === "bert" : x.kind === "rule_based" && x.detail.startsWith(s.pick!)) && !out.some((y) => modelKey(y.model) === modelKey(x)));
    if (m) out = changeModel(c, out, i, m, cat).map((x, k) => { if (k !== i) return x; const { pick, ...rest } = x; return rest; });
  });
  return out === stages ? null : out;
}

/** without stage i: mergers no longer read its column (a deleted merger: they read what it read); other stages keep the name, so a stage inserted in its place fits */
export const removeStage = (stages: PStage[], i: number): PStage[] => {
  const gone = stages[i].out, instead = list(stages[i].in?.chunks);
  return stages.filter((_, k) => k !== i).map((s) => (Array.isArray(s.in?.chunks) ? { ...s, in: { ...s.in, chunks: [...new Set((s.in!.chunks as string[]).flatMap((x) => (x === gone ? instead : [x])))] } } : s));
};
export const moveStage = (stages: PStage[], i: number, by: number): PStage[] => {
  const n = [...stages], [s] = n.splice(i, 1);
  n.splice(i + by, 0, s);
  return n;
};
/** another column name for stage i: the stages below that read it follow */
export const renameOut = (stages: PStage[], i: number, name: string): PStage[] => {
  const old = stages[i].out, sole = old && stages.filter((s) => s.out === old).length === 1;
  const swap = (v: string | string[]) => (Array.isArray(v) ? v.map((x) => (x === old ? name : x)) : v === old ? name : v);
  return stages.map((s, k) => (k === i ? { ...s, out: name } : k > i && sole && s.in ? { ...s, in: Object.fromEntries(Object.entries(s.in).map(([r, v]) => [r, swap(v)])) } : s));
};
/** stage i with a changed setting: an input it needs now (splitMode sentence) is chosen, if a stage above makes one */
export function changeSetting(c: Config | null, stages: PStage[], i: number, key: string, v: any): PStage[] {
  const s = { ...stages[i], set: { ...stages[i].set, [key]: v } }, t = annotators(c)[s.type], inp = { ...s.in };
  for (const r of rolesOf(t, s, "")) if (!r.many && !inp[r.key]) {
    const ok = columnsAbove(c, stages, i).filter((x) => x.type === r.type && !Object.values(inp).includes(x.col));
    inp[r.key] = r.prefer?.find((p) => ok.some((x) => x.col === p)) || ok[ok.length - 1]?.col || "";
  }
  return stages.map((x, k) => (k === i ? { ...s, in: inp } : x));
}
/** another model in stage i: its column gets the new model's name */
export function changeModel(c: Config | null, stages: PStage[], i: number, m: Model, cat?: Model[] | null): PStage[] {
  const s = stages[i], t = annotators(c)[s.type], auto = !s.model || s.out === outName(t, cat?.find((x) => modelKey(x) === modelKey(s.model)) || s.model);
  const next = auto && !stages.some((x, k) => k !== i && x.out === outName(t, m)) ? renameOut(stages, i, outName(t, m)) : stages;
  return next.map((x, k) => (k === i ? { ...wire(c, next, i, x, modelType(c, m, cat)), set: {}, model: { kind: m.kind, ref: m.ref, source: m.source } } : x));
}

export const stageTitle = (t: Annotator | undefined, s: PStage) => s.model?.ref || (t?.name_by && settings(t, s)[t.name_by]) || t?.title || s.type;

/** a stage's settings in a few words: the usual ones (stage.yaml brief) and those that are not the default */
export function brief(t: Annotator, s: PStage, mt: string): string[] {
  const v = settings(t, s);
  return [...fieldsOf(t, s, mt).filter((f) => f.key !== t.name_by).filter((f) => t.brief?.includes(f.key) || String(v[f.key]) !== String(f.default ?? "")).map((f) => {
    const x = v[f.key];
    if (f.type === "select") return String(x);
    if (f.key === "zs_labels") return String(x).split("\n").map((l) => l.split(":")[0].trim()).filter(Boolean).join(", ");
    return `${f.key} ${f.type === "bool" ? (x ? "True" : "False") : String(x).split("\n").join(", ")}`;
  }), ...String(s.more || "").split("\n").map((x) => x.trim()).filter(Boolean)];
}

// ---------------------------------------------------------------- as a graph

/** the columns a stage really uses as input, by its settings and model: {role, col, type, many} */
export function inputsOf(c: Config | null, s: PStage, cat?: Model[] | null) {
  const t = annotators(c)[s.type];
  return t ? rolesOf(t, s, modelType(c, s.model, cat)).flatMap((r) => list(s.in?.[r.key]).map((col) => ({ role: r.key, col, type: r.type, many: !!r.many }))) : [];
}
/** the lines of the graph: stage `to` has the column of stage `from` (above it) as an input */
export function links(c: Config | null, stages: PStage[], cat?: Model[] | null) {
  return stages.flatMap((s, to) => inputsOf(c, s, cat).map((x) => ({ from: stages.slice(0, to).findIndex((y) => y.out === x.col), to, ...x }))).filter((l) => l.from >= 0);
}

export const NODE_W = 172, NODE_H = 40;
const GAP_X = 14, GAP_Y = 38, STACK = 10, LANES = 44;
/** a place for every stage: the text stages on top; then a lane per merger, its models stacked above it (NER, rules side by side);
 *  then what reads the mergers. Every stage is below what it reads */
export function graphLayout(c: Config | null, stages: PStage[], cat?: Model[] | null): { x: number; y: number }[] {
  const T = annotators(c), L = links(c, stages, cat), n = stages.length, pos: { x: number; y: number }[] = Array(n);
  const isText = (i: number) => ["document", "token", "embeddings"].includes(T[stages[i].type]?.makes || ""), isModel = (i: number) => !!stages[i].model || !!T[stages[i].type]?.kinds || stages[i].type === "NerConverterInternal";
  const up = (i: number) => L.filter((l) => l.to === i).map((l) => l.from);
  const depths = (ok: (i: number) => boolean) => { const d: number[] = Array(n).fill(0); stages.forEach((_, i) => { if (ok(i)) for (const k of up(i)) if (ok(k)) d[i] = Math.max(d[i], d[k] + 1); }); return d; };
  let y = 0;
  const rows = (ids: number[], d: number[]) => {                    // a centred row per depth, each stage near what it reads
    for (const k of [...new Set(ids.map((i) => d[i]))].sort((a, b) => a - b)) {
      const row = ids.filter((i) => d[i] === k), w = row.length * NODE_W + (row.length - 1) * GAP_X * 2;
      row.forEach((i, j) => { pos[i] = { x: -w / 2 + j * (NODE_W + GAP_X * 2), y }; });
      y += NODE_H + GAP_Y;
    }
  };
  const all = stages.map((_, i) => i);
  rows(all.filter(isText), depths(isText));
  // lanes: the mergers that read only models (or nothing yet), and the models no such merger reads
  const heads = all.filter((i) => stages[i].type === "ChunkMergeModel" && up(i).every(isModel)), taken = new Set<number>();
  const lanes = heads.map((h) => { const m = up(h).filter((i) => !taken.has(i)); m.forEach((i) => taken.add(i)); return { head: h as number | null, m }; });
  const alone = all.filter((i) => isModel(i) && !taken.has(i));
  if (alone.length) lanes.push({ head: null, m: alone });
  // a converter's MedicalNerModel stands on its left
  const tagger = (i: number) => (stages[i].type === "NerConverterInternal" ? up(i).find((k) => stages[k].type === "MedicalNerModel") : undefined), placed = new Set<number>();
  const size = lanes.map((l) => {
    const pair = l.m.some((i) => tagger(i) != null), n = l.m.length, cols = pair ? 1 : lanes.length === 1 ? Math.max(1, Math.min(3, n)) : n > 10 ? 3 : n > 4 ? 2 : 1;
    return { pair, cols, rows: Math.ceil(n / cols), w: (pair ? 2 : cols) * NODE_W + ((pair ? 2 : cols) - 1) * (pair ? GAP_X * 2 : GAP_X) };
  });
  const tall = Math.max(0, ...size.map((z) => z.rows)), low = y + (tall ? tall * (NODE_H + STACK) - STACK + GAP_Y : 0);
  let x = -(size.reduce((a, z) => a + z.w, 0) + LANES * (lanes.length - 1)) / 2;
  lanes.forEach((l, k) => {
    const z = size[k];
    l.m.forEach((i, j) => {
      const t = tagger(i), top = y + (tall - z.rows + Math.floor(j / z.cols)) * (NODE_H + STACK);
      if (!z.pair) return;
      pos[i] = { x: x + NODE_W + GAP_X * 2, y: top };
      if (t != null && !placed.has(t)) { pos[t] = { x, y: top }; placed.add(t); }
    });
    if (!z.pair) l.m.forEach((i, j) => { pos[i] = { x: x + (j % z.cols) * (NODE_W + GAP_X), y: y + (tall - z.rows + Math.floor(j / z.cols)) * (NODE_H + STACK) }; });
    if (l.head != null) pos[l.head] = { x: z.pair ? x + NODE_W + GAP_X * 2 : x + (z.w - NODE_W) / 2, y: low };
    x += z.w + LANES;
  });
  if (lanes.length) y = heads.length ? low + NODE_H + GAP_Y : low;
  const rest = all.filter((i) => !pos[i]);
  rows(rest, depths((i) => rest.includes(i)));
  return pos;
}

/** a line drawn from stage `from` to stage `to`: `to` reads its column -> the new list, or why not */
export function connectStages(c: Config | null, stages: PStage[], from: number, to: number, cat?: Model[] | null): PStage[] | string {
  const T = annotators(c), a = stages[from], b = stages[to], ta = T[a.type], tb = T[b.type];
  const roles = rolesOf(tb, b, modelType(c, b.model, cat)).filter((r) => r.type === ta.makes);
  if (from === to) return "a stage can't use its own output";
  if (!roles.length) return `${stageTitle(tb, b)} takes no ${ta.makes} column`;
  if (from > to) return `${a.out} is made further down: move ${stageTitle(tb, b)} below stage ${from + 1} first`;
  const r = roles.find((x) => x.prefer?.includes(a.out)) || roles.find((x) => !list(b.in?.[x.key]).length) || roles[roles.length - 1];
  const inp = { ...b.in, [r.key]: r.many ? [...new Set([...list(b.in?.[r.key]), a.out])] : a.out };
  if (both(tb) && r.key === "text") inp.token = columnsAbove(c, stages, to).find((x) => x.type === "token" && x.of === a.out)?.col || inp.token;   // its tokens follow
  return stages.map((s, i) => (i === to ? { ...s, in: inp } : s));
}
/** a column taken out of a stage's inputs */
export const dropInput = (stages: PStage[], i: number, col: string): PStage[] =>
  stages.map((s, k) => (k === i ? { ...s, in: Object.fromEntries(Object.entries(s.in || {}).map(([r, v]) => [r, Array.isArray(v) ? v.filter((x) => x !== col) : v === col ? "" : v])) } : s));
