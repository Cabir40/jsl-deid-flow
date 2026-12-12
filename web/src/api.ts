// Typed client for the FastAPI backend (server/main.py)

export type JobStatus = "running" | "done" | "failed" | "stopped";
export interface Progress { done: number; total: number; pct: number; text: string }
export interface Res { t: number; cpu_pct: number; ram_used_gb: number; ram_total_gb: number; job_cores: number; job_cpu_pct: number; job_ram_gb: number; job_procs: number }
export interface RenamePlan {
  kind: string; old: string; new: string; source: string; move: [string, string] | null; library: boolean; done?: boolean;
  flows: { flow: string; boxes: number; save_as: string[]; feeds: string[] }[]; relink: { pipeline: string }[];
}
export interface NbSummary {
  name: string; flow: string | null; made: number | null; suffix: string; cells: number; ran: number; error: boolean; size: number;
  stages: { node: string; name: string; step: string; outputs: string[] }[]; skipped: { name: string; why: string }[];
  run?: { job: string; status: string; started: number; finished?: number } | null; job?: string | null; broken?: boolean;
}
export interface NbOutput { output_type: string; name?: string; text?: string | string[]; data?: Record<string, any>; ename?: string; evalue?: string; traceback?: string[] }
export interface NbCell { cell_type: "markdown" | "code" | "raw"; source: string | string[]; metadata?: any; outputs?: NbOutput[]; execution_count?: number | null }
export interface Notebook { cells: NbCell[]; metadata: any }
export interface Job {
  name: string; step: string; label: string; params: any; status: JobStatus; started: number | null; duration: number;
  progress: Progress | null; result: string | null; error: string | null; flow?: { flow: string; node: string } | null;
  metrics?: { loss: [number, number][]; eval_f1: [number, number][]; total_steps: number | null } | null;
  log?: string; resources?: Res[]; example?: any; audit?: any[];
  /** a favourite: listed first, can't be deleted */
  pinned?: boolean;
}
export interface Commit { hash: string; time: number; author: string; subject: string }
/** this install's git state (server/appupdate.py) */
export interface AppVersion { git: boolean; docker?: boolean; why?: string; branch?: string; head?: Commit; upstream?: string | null; behind?: number; ahead?: number;
  new?: Commit[]; files?: string[]; dirty?: string[]; running?: string[]; fetched?: number; error?: string | null }
/** the De-identification page (server/deidsetup.py) */
export interface DeidTableInfo {
  updated: number;
  tables: Record<string, { columns?: number | null; source_only?: string[]; mapping_only?: string[]; rows?: number | null; bytes?: number | null; error?: string }>;
}
export interface DeidEnv { name: string; method: string; python: string; java_home: string; jsl_version: string; public_version: string; built: number; job: string; ok: boolean; exists: boolean }
export interface DeidMapSummary { tables: number; columns: number; actions: Record<string, number>; free_text_tables: string[]; unknown: Record<string, string[]> }
export interface DeidMapping { name: string; database: string; schema: string; source?: string | null; saved?: number; tables: Record<string, Record<string, string>>; summary: DeidMapSummary }
export interface DeidConn { name: string; type: "snowflake" | "local"; account?: string; user?: string; role?: string; warehouse?: string; path?: string; has_token: boolean; saved: number }
export interface DeidPreview { table: string; from: string; rows: number; unmapped: string[]; columns: { column: string; action: string; out: string; outputs?: { obfuscated: string; masked: string } }[]; before: Record<string, string | null>[]; after: Record<string, string | null>[] }
export interface DeidState { envs: DeidEnv[]; connections: DeidConn[];
  mappings: ({ name: string; database: string; schema: string; source?: string | null; saved?: number } & DeidMapSummary)[]; actions: string[]; ca: { ca_bundle: string; truststore: string } }
/** what deleting a job does: why it can't be (problem), and the flow boxes that show it (again: Run flow would run the box again) */
export interface JobDelete { name: string; label: string; step: string; size: number; problem: string | null; report: string | null; flows: { flow: string; box: string; again: boolean }[] }
export interface Artifact { id: string; kind: string; ref: string; source: "config" | "app"; origin: "config" | "library" | "app"; path: string | null; exists: boolean | null; detail: string; size?: number | null; from?: string | null }
export interface InputSpec { key: string; kinds: string[]; min: number; max: number; role: string | null }
/** a stage's setting, from its stage.yaml (default: already from config.yaml where it says default_from) */
export interface StageField { key: string; label: string; type: "text" | "int" | "float" | "select" | "column" | "textarea" | "combo" | "bool" | "pipeline" | "parts"; options?: string[];
  option_labels?: Record<string, string>; option_help?: Record<string, string>; rows?: number; help?: string; default?: any; hide?: boolean; show_if?: Record<string, any[]>; show_kinds?: string[]; placeholder?: string }
export interface StageSpec { label: string; title: string; group: string; step: string; icon: string; out: string | null; blurb: string; hidden: boolean;
  inputs: InputSpec[]; fields: StageField[]; rule_type?: string; uploads?: string[];
  /** Custom Pipeline: the annotators its list of stages can hold */
  annotators?: Record<string, Annotator> }
/** a list of stages to start a custom pipeline from; hub: name in the app -> Models Hub name; yours: saved by you */
export interface PTemplate { key: string; label: string; description: string; example?: string; hub?: Record<string, string>; stages: PStage[]; yours: boolean }
export interface AnnField extends StageField { for?: string[]; side?: string }
export interface Annotator { title?: string; group: string; makes: string; out?: string; note?: string; name_by?: string; brief?: string[]; more?: string; hub?: string[]; kinds?: string[]; fields?: AnnField[];
  reads?: { key: string; type: string; prefer?: string[]; many?: boolean; show_if?: Record<string, any[]> }[] }
/** a custom pipeline of the app (server/pipelines.py): its definition, and how it stands to what was built */
export interface PipeInfo { name: string; description: string; stages: number; models: { kind: string; ref: string; rule: boolean }[]; state: "new" | "built" | "edited" | "older"; busy: "building" | "queued" | null; changed: string[];
  problems: string[]; built: number | null; labels: string[]; flows: string[]; job: { name: string; status: string } | null; saved: number | null;
  score: { f1: number | null; found: number | null; dataset: string; notes: number; job: string; time: number } | null }
/** a stage of a saved custom pipeline, with the files of its model */
export interface PipePart { n: number; title: string; annotator: string; inputs: string[]; output: string; kind: string | null; settings: string; config: { file: string; text: string } | null; size: number | null; note: string }
export interface PipeDef { name: string; description: string; stages: PStage[]; example: string }
/** a stage of a Custom Pipeline: the columns it reads, the one it makes, its settings, its model */
export interface PStage { type: string; in?: Record<string, string | string[]>; out: string; set?: Record<string, any>; more?: string; pick?: string; model?: { kind: string; ref: string; source: "config" | "app" } }
export interface StageGroup { key: string; label: string; stages: string[]; coming: string[] }
export interface Config {
  path: string; work_dir: string; models_dir: string; data_dir: string; runs_dir: string; python: string;
  check: { group: string; name: string; value: string; exists: boolean | null }[]; ok: number; total: number;
  defaults: any; split: any; threads: Record<string, any>; onnx_threads: string; repartition: number; spark: Record<string, string>;
  cpus: number; raw: string; stages: Record<string, StageSpec>; coming: Record<string, string>; kinds: string[]; groups: StageGroup[];
  home: string; license: LicenseStatus;
}
export interface LicenseStatus { path: string; present: boolean; managed: boolean; jsl_version?: string; public_version?: string; ok?: boolean; aws?: boolean; error?: string;
  /** the Spark NLP versions the jobs use ([jsl, public]) and whether they are the licence's */
  libs?: { licence: [string, string] | null; installed: [string, string] | null; ok: boolean; where: "image" | "volume" } }
export interface Settings { home: string; license: LicenseStatus; aws: { present: boolean; key: string | null; region: string | null; session: boolean }; hf: { present: boolean } }
export interface LibItem { kind: string; name: string; path?: string; ref?: string; size?: number; source: any; added: string; note?: string; exists: boolean; abs_path: string | null; relinked?: any }
export interface ConfigState { path: string; raw: string; mtime: number; values: any; backups: { name: string; time: number; size: number }[] }
export interface EvalScore { label: string; support: number; found: number | null; R: number | null; P: number | null; F1: number | null;
  F1_exact: number | null; n_pred: number; leaked_chunks: number; leaked_tokens: number; leaked_chars: number;
  /** share of the chunks with every letter and digit masked · chunks masked in part · words of the ground-truth chunks */
  masked: number | null; partial_chunks: number; tokens: number;
  /** token level, the row ALL: macro average and "PHI or not" */
  macro_F1?: number | null; PHI_P?: number | null; PHI_R?: number | null; PHI_F1?: number | null }
type Avg = { P: number | null; R: number | null; F1: number | null; support: number };
/** one classification report of sklearn: the labels' rows and the averages (accuracy: the micro average is the accuracy) */
export interface TokenReport { rows: { label: string; support: number; n_pred: number; P: number | null; R: number | null; F1: number | null; leaked_tokens: number | null }[];
  averages: Partial<Record<"micro" | "macro" | "weighted", Avg>>; accuracy: boolean }
/** how the evaluation report counts: tokens or chunks; tokens: with the label O in the metrics, with the B- / I- tags as separate labels */
export interface EvalOpts { level: "token" | "chunk"; o: boolean; bio: boolean }
export interface EvalDataset { k: number; name: string; kind: string; path: string; output?: string; notes: number; text_rebuilt: boolean; seconds: number;
  gold_chunks: number; pred_chunks: number; raw_gold: Record<string, number>; raw_pred: Record<string, number>; neutral?: number; /** a pre-annotation: the pipeline whose predictions are the ground truth */ truth_by?: string | null; scores: EvalScore[];
  errors: Record<string, number>; stem: string;
  pipeline?: string; dataset?: string;                    // several pipelines: which one made this entry
  averages?: Record<"macro" | "weighted", { P: number | null; R: number | null; F1: number | null; support: number }>;
  confusion?: { labels: string[]; matrix: number[][] };
  level: "token" | "chunk"; all_tokens?: number; reports?: Record<"labels" | "phi" | "raw", TokenReport> }
export interface EvalReport { pipeline?: { kind: string; name: string }; pipelines?: { kind: string; name: string }[]; chunk_col?: string; label_map?: Record<string, string>; ignore?: string[];
  datasets: EvalDataset[]; pending?: boolean; level?: "token" | "chunk" }
export interface EvalError { status: string; doc_id: string; start: number; end: number; label: string; raw_label: string; text: string;
  source: string; other: string; left: string; right: string }
export interface TrainingReport {
  output: string; dir: string; evals: { step: number; epoch: number | null; loss: number | null; p: number | null; r: number | null; f1: number | null }[];
  loss: [number, number][]; train: { runtime_s?: number; train_loss?: number; steps?: number }; meta: any;
  report: { label: string; support: string; found: string; r: string; p: string; f1: string }[]; last_report?: TrainingReport["report"]; eval_files: string[];
  model: { path: string; ready: boolean; size_mb: number; entities: string[]; new_labels: string[] };
  /** the last epoch's model, saved as its own ModernBERT model <output>_last (the output keeps the best epoch) */
  last: { name: string; path: string; ready: boolean; epoch: number | null; dev_f1: number | null } | null;
  label_map: { map: Record<string, string>; files: { role: string; file: string; tags_changed: number; labels: Record<string, number> }[];
    model?: { labels_before: number; labels_after: number; merged: Record<string, string[]>; renamed: Record<string, string>; dropped: string[] } | null } | null;
}
export interface Library { home: string; kinds: Record<string, { label: string; hint: string }>; items: LibItem[] }
export interface System { host: string; cpus: number; cpu_pct: number; ram_used_gb: number; ram_total_gb: number; hist: [number, number, number][]; time: number }
export interface FlowNode { id: string; x: number; y: number; type: "data" | "stage"; kind?: string; source?: "config" | "app"; ref?: string; stage?: string; name?: string; params?: Record<string, any>; label_map?: Record<string, string>;
  /** a stage's place in the run order (the stage list's ▲ ▼) */ order?: number }
export interface FlowEdge { from: string; to: string; role?: string }
export interface Derived {
  status?: string; job?: string; progress?: Progress | null; result?: string | null; error?: string | null; duration?: number; runs?: number;
  missing?: string[]; exists?: boolean; path?: string | null; detail?: string; state?: string;
}
export interface PlanItem { node: string; name: string; status: string; action: string }
export interface FlowView { flow: { name: string; nodes: FlowNode[]; edges: FlowEdge[]; saved: number }; derived: Record<string, Derived>; plan: PlanItem[]; runner: string | null }
export interface FlowSummary { name: string; stages: number; saved: number }

// rule sets: Build Pipeline's rule stages (server/rules.py)
export interface RuleSetInfo { name: string; label: string; labels: string[]; type: string; description: string; size: number; unit: string; uploaded: boolean; error: string | null;
  state: "built" | "edited" | "new" | "uploaded" | "error"; uses?: { flows: string[]; pipelines: { name: string; older: boolean }[] } }
export interface RuleDict { content: string; delimiter?: string; orientation?: string }
/** a model's content as the editor shows it */
export interface RuleEdit { format: string; content: string; label: string; options: Record<string, boolean>; description: string; dictionary: RuleDict | null; note: string | null }
export interface RuleSet extends RuleSetInfo { yaml: string; edit: RuleEdit; example: string }
export interface RuleCheck { format: string; yaml: string | null; rows: { line: number; name: string; text: string; label: string; error: string | null }[]; labels: string[]; errors: string[]; notes: string[];
  /** the content was a notebook cell: the same as clean content, with its options */ clean?: { content: string; format: string; options: Record<string, boolean> } }

// the data viewer (server/dataview.py)
export interface ViewRow { i: number; doc_id: string; length?: number; tokens?: number; preview?: string; chunks?: number; labels?: Record<string, number> }
export interface ViewList { kind: string; path: string; total: number; shown: number; columns: string[]; labels: Record<string, number>; rows: ViewRow[] }
export interface ViewSpan { start: number; end: number; label: string; text: string; conf?: string | null; source?: string | null }
export interface ViewDoc { i: number; doc_id: string; kind: string; text: string; length: number; spans: ViewSpan[]; fields: Record<string, string | null>;
  masked: string | null; text_rebuilt: boolean; labels: Record<string, number> }

async function req<T>(url: string, opts?: RequestInit): Promise<T> {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* not json */ }
    throw new Error(msg);
  }
  const ct = r.headers.get("content-type") || "";
  return (ct.includes("json") ? r.json() : r.text()) as Promise<T>;
}
const send = (method: string, body?: any): RequestInit => ({ method, headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });
const e = encodeURIComponent;

export const api = {
  system: () => req<System>("/api/system"),
  config: () => req<Config>("/api/config"),
  catalog: () => req<Artifact[]>("/api/catalog"),
  jobs: (step?: string) => req<Job[]>("/api/jobs" + (step ? `?step=${e(step)}` : "")),
  job: (name: string, lines = 200) => req<Job>(`/api/jobs/${e(name)}?lines=${lines}`),
  appVersion: (fetch = false) => req<AppVersion>(`/api/app/version?fetch=${fetch}`),
  appUpdate: () => req<{ pulled: number; from?: string; to: string; web: boolean; notes: string[] }>("/api/app/update", send("POST", {})),
  deid: () => req<DeidState>("/api/deid"),
  deidEnvBuild: (b: { name: string; method: string; ca_bundle: string; truststore: string; rebuild: boolean }) => req<Job>("/api/deid/envs", send("POST", b)),
  deidEnvDelete: (name: string) => req<any>(`/api/deid/envs/${e(name)}`, send("DELETE")),
  deidConnSave: (b: Record<string, string>) => req<any>("/api/deid/connections", send("POST", b)),
  deidConnDelete: (name: string) => req<any>(`/api/deid/connections/${e(name)}`, send("DELETE")),
  deidConnTest: (name: string, env: string) => req<{ user: string; role: string; warehouse: string; version: string; databases: string[] }>(`/api/deid/connections/${e(name)}/test`, send("POST", { env })),
  deidMapSave: (b: Record<string, any>) => req<DeidMapping>("/api/deid/mappings", send("POST", b)),
  deidMap: (name: string) => req<DeidMapping>(`/api/deid/mappings/${e(name)}`),
  deidMapDelete: (name: string) => req<any>(`/api/deid/mappings/${e(name)}`, send("DELETE")),
  deidTableInfo: (name: string, connection: string, env: string) => req<DeidTableInfo>(`/api/deid/mappings/${e(name)}/table-info`, send("POST", { connection, env })),
  deidMapCheck: (name: string, connection: string, env: string) => req<{ tables: { table: string; in_snowflake: boolean; unmapped: string[]; not_in_snowflake: string[]; columns: number }[]; only_in_snowflake: string[] }>(`/api/deid/mappings/${e(name)}/check`, send("POST", { connection, env })),
  deidRun: (b: Record<string, any>) => req<Job>("/api/deid/runs", send("POST", b)),
  deidTry: (b: Record<string, any>) => req<Job>("/api/deid/try", send("POST", b)),
  deidBundle: (b: Record<string, any>) => req<Job>("/api/deid/bundle", send("POST", b)),
  deidPreview: (job: string) => req<DeidPreview | null>(`/api/jobs/${e(job)}/preview`),
  deidBundleUrl: (job: string) => `/api/jobs/${e(job)}/bundle.zip`,
  pinJob: (name: string, on: boolean) => req<{ name: string; pinned: boolean }>(`/api/jobs/${e(name)}/pin`, send("POST", { on })),
  jobsDeleteCheck: (names: string[]) => req<{ jobs: JobDelete[] }>("/api/jobs/delete", send("POST", { names, check: true })),
  jobsDelete: (names: string[]) => req<{ deleted: string[]; size: number }>("/api/jobs/delete", send("POST", { names })),
  stop: (name: string) => req<Job>(`/api/jobs/${e(name)}/stop`, send("POST")),
  version: () => req<{ build: string | null }>("/api/version"),
  columns: (kind: string, ref: string, source: string) =>
    req<{ columns: { name: string; distinct: number; top: [string, number][] }[] }>(`/api/columns?kind=${e(kind)}&ref=${e(ref)}&source=${e(source)}`),
  rename: (b: { kind: string; ref: string; source: string; new: string; dry?: boolean }) => req<RenamePlan>("/api/library/rename", send("POST", b)),
  // notebooks of a flow (server/notebook.py), and JupyterLab next to the app (Docker)
  jupyter: () => req<{ up: boolean; port: number; token: string | null; root: string }>("/api/jupyter"),
  notebooks: (flow?: string) => req<NbSummary[]>(`/api/notebooks${flow ? `?flow=${e(flow)}` : ""}`),
  notebook: (name: string) => req<{ summary: NbSummary; notebook: Notebook }>(`/api/notebooks/${e(name)}`),
  makeNotebook: (flow: string, suffix: string) => req<NbSummary>(`/api/flows/${e(flow)}/notebook`, send("POST", { suffix })),
  runNotebook: (name: string) => req<Job>(`/api/notebooks/${e(name)}/run`, send("POST")),
  deleteNotebook: (name: string) => req<{ ok: boolean }>(`/api/notebooks/${e(name)}`, send("DELETE")),
  notebookFileUrl: (name: string) => `/api/notebooks/${e(name)}/file`,
  startStage: (stage: string, body: { inputs: Record<string, string[]>; params: any; label?: string }) => req<Job>(`/api/stages/${e(stage)}/start`, send("POST", body)),
  auditWindows: (job: string, ds: string, offset = 0, limit = 200) =>
    req<{ total: number; docs?: number; rows: { i: number; doc_id: string; p_leak: number; start: number; end: number; window: string }[] }>(`/api/jobs/${e(job)}/audit/${e(ds)}/windows?offset=${offset}&limit=${limit}`),
  preannotation: (name: string, offset = 0, limit = 100) =>
    req<{ batches: number; notes: number; rows: { doc_id: string; batch: number; length: number; chunks: number | null; masked: string }[] }>(`/api/preannotation/${e(name)}?offset=${offset}&limit=${limit}`),
  preDoc: (name: string, doc: string) => req<{ doc_id: string; masked: string; chunks: { begin: number; end: number; chunk: string; entity: string; confidence: string }[] }>(`/api/preannotation/${e(name)}/doc/${e(doc)}`),
  flows: () => req<FlowSummary[]>("/api/flows"),
  flow: (name: string) => req<FlowView>(`/api/flows/${e(name)}`),
  flowStatus: (name: string) => req<Pick<FlowView, "derived" | "plan" | "runner">>(`/api/flows/${e(name)}/status`),
  saveFlow: (name: string, body: { nodes: FlowNode[]; edges: FlowEdge[] }) => req<FlowView>(`/api/flows/${e(name)}`, send("PUT", body)),
  createFlow: (name: string, template: boolean) => req<FlowView>("/api/flows", send("POST", { name, template })),
  flowYaml: (name: string) => req<string>(`/api/flows/${e(name)}/yaml`),
  runNode: (name: string, nid: string, existing?: "continue" | "replace") =>
    req<Job>(`/api/flows/${e(name)}/nodes/${e(nid)}/run${existing ? `?existing=${existing}` : ""}`, send("POST")),
  runFlow: (name: string) => req<Job>(`/api/flows/${e(name)}/run`, send("POST")),
  library: () => req<Library>("/api/library"),
  downloads: () => req<{ items: { name: string; kind: string; source: any; description: string; relink_bert?: string | null; added: boolean; error: string | null }[]; file: string; error?: string }>("/api/downloads"),
  uploadStatus: (token: string) => req<{ files: Record<string, number> }>(`/api/library/upload/${e(token)}`),
  libImport: (body: { kind: string; name: string; source: any; relink_bert?: string | null; rule_type?: string }) => req<any>("/api/library/import", send("POST", body)),
  dataDeleteCheck: (kind: string, ref: string) => req<{ kind: string; ref: string; path: string; size: number; problem: string | null; flows: { flow: string; made_by: string[] }[]; pipelines: string[] }>("/api/data/delete", send("POST", { kind, ref, check: true })),
  dataDelete: (kind: string, ref: string) => req<{ deleted: string; size: number }>("/api/data/delete", send("POST", { kind, ref })),
  libRemove: (kind: string, name: string) => req<any>(`/api/library/${e(kind)}/${e(name)}`, send("DELETE")),
  pipelineBert: (name: string) => req<{ pipeline: string; stages: { stage: string; model_dir?: string; utils_dir?: string; ok?: boolean; error?: string }[] }>(`/api/library/pipeline/${e(name)}/bert`),
  relink: (name: string, bert: string) => req<any>(`/api/library/pipeline/${e(name)}/relink`, send("POST", { bert })),
  codes: (job: string) => req<{ summary: any; total: number; rows: { doc_id: string; start: string; end: string; label: string; surface: string; context: string }[] }>(`/api/jobs/${e(job)}/codes`),
  training: (job: string) => req<TrainingReport>(`/api/jobs/${e(job)}/training`),
  conllNotes: (job: string, offset = 0, limit = 200, codesOnly = false) =>
    req<{ path: string; size: number; notes: number; shown: number; list: { doc_id: string; tokens: number; entities: number }[] }>(`/api/jobs/${e(job)}/conll?offset=${offset}&limit=${limit}&codes_only=${codesOnly}`),
  conllNote: (job: string, doc: string) => req<{ doc_id: string; sentences: [string, string][][] }>(`/api/jobs/${e(job)}/conll?doc=${e(doc)}`),
  conllFileUrl: (job: string) => `/api/jobs/${e(job)}/conll/file`,
  rules: () => req<{ rules: RuleSetInfo[]; home: string; options: Record<string, Record<string, boolean>>; example: string }>("/api/rules"),
  ruleConvert: (b: any) => req<RuleCheck>("/api/rules/convert", send("POST", b)),
  ruleFormat: (yaml: string, to: string) => req<RuleEdit>("/api/rules/convert", send("POST", { yaml, to })),
  ruleGet: (name: string) => req<RuleSet>(`/api/rules/${e(name)}`),
  rulePut: (name: string, yaml: string, isNew = false, rename?: string, example?: string) => req<RuleSet>(`/api/rules/${e(name)}`, send("PUT", { yaml, new: isNew, rename, example })),
  ruleExample: (name: string, text: string) => req<{ example: string }>(`/api/rules/${e(name)}/example`, send("PUT", { text })),
  ruleNotebook: (name: string) => req<{ cells: NbCell[] }>(`/api/rules/${e(name)}/notebook`),
  ruleDownloadUrl: (name: string, what: "model" | "notebook" | "zip") => `/api/rules/${e(name)}/download/${what}`,
  pipes: () => req<{ pipelines: PipeInfo[]; home: string }>("/api/pipelines"),
  templates: () => req<{ templates: PTemplate[] }>("/api/pipeline-templates"),
  templateSave: (b: { label: string; description: string; replace?: boolean; from?: string; stages?: PStage[]; example?: string }) => req<PTemplate>("/api/pipeline-templates", send("POST", b)),
  templateDelete: (key: string) => req<{ deleted: string }>(`/api/pipeline-templates/${e(key)}`, { method: "DELETE" }),
  pipeGet: (name: string) => req<PipeDef>(`/api/pipelines/${e(name)}`),
  pipeSave: (d: PipeDef, was: string | null) => req<PipeDef>(`/api/pipelines/${e(d.name)}`, send("PUT", { ...d, was })),
  pipeDelete: (name: string) => req<{ deleted: string; built: boolean }>(`/api/pipelines/${e(name)}`, { method: "DELETE" }),
  pipeBuild: (names: string[]) => req<Job>("/api/pipelines/build", send("POST", { names })),
  pipeNotebook: (name: string, kind: "use" | "build") => req<{ notebook?: { cells: NbCell[] }; job?: string }>(`/api/pipelines/${e(name)}/notebook`, send("POST", { kind })),
  pipeDownloadUrl: (name: string, what: "pipeline" | "notebook" | "zip" | "build_notebook" | "build_zip") => `/api/pipelines/${e(name)}/download/${what}`,
  pipeParts: (name: string) => req<{ parts: PipePart[] }>(`/api/pipelines/${e(name)}/parts`),
  pipePartUrl: (name: string, n: number, what: "config" | "model") => `/api/pipelines/${e(name)}/parts/${n}/${what}`,
  pipeTest: (name: string, text: string) => req<Job>(`/api/pipelines/${e(name)}/test`, send("POST", { text })),
  ruleDelete: (name: string) => req<{ deleted: boolean }>(`/api/rules/${e(name)}`, { method: "DELETE" }),
  ruleTest: (b: { yaml?: string; name?: string; text: string }) => req<{ spans: ViewSpan[]; seconds: number }>("/api/rules/test", send("POST", b)),
  view: (kind: string, ref: string, source: string, f: { offset?: number; q?: string; label?: string }) =>
    req<ViewList>(`/api/view?kind=${e(kind)}&ref=${e(ref)}&source=${e(source)}&offset=${f.offset || 0}&q=${e(f.q || "")}&label=${e(f.label || "")}`),
  viewDoc: (kind: string, ref: string, source: string, i: number) => req<ViewDoc>(`/api/view/doc?kind=${e(kind)}&ref=${e(ref)}&source=${e(source)}&i=${i}`),
  info: (kind: string, ref: string, source: string) => req<{ kind: string; path: string | null; facts: [string, string][]; table: { title: string; columns: string[]; rows: any[][] } | null }>(`/api/info?kind=${e(kind)}&ref=${e(ref)}&source=${e(source)}`),
  labels: (ref: string, source: string, kind = "conll") => req<{ notes: number; tokens: number; labels: Record<string, number> }>(`/api/labels?ref=${e(ref)}&source=${e(source)}&kind=${e(kind)}`),
  pipelineLabels: (ref: string, source: string, kind: string) => req<{ ref: string; labels: string[]; seen: Record<string, number>; static: string[]; rules: number; note: string }>(`/api/pipeline-labels?ref=${e(ref)}&source=${e(source)}&kind=${e(kind)}`),
  evalReport: (job: string, v: EvalOpts = { level: "token", o: false, bio: false }) => req<EvalReport>(`/api/jobs/${e(job)}/eval?level=${v.level}&o=${v.o}&bio=${v.bio}`),
  evalTokensCsvUrl: (job: string, k: number) => `/api/jobs/${e(job)}/eval/${k}/tokens.csv`,
  evalErrors: (job: string, k: number, f: { status?: string; label?: string; q?: string; offset?: number; limit?: number }) =>
    req<{ total: number; counts: { status: Record<string, number>; label: Record<string, number> }; rows: EvalError[] }>(
      `/api/jobs/${e(job)}/eval/${k}/errors?status=${e(f.status || "")}&label=${e(f.label || "")}&q=${e(f.q || "")}&offset=${f.offset || 0}&limit=${f.limit || 200}`),
  evalErrorsCsvUrl: (job: string, k: number) => `/api/jobs/${e(job)}/eval/${k}/errors.csv`,
  jobReport: (job: string, offset = 0, limit = 300) => req<{ columns: string[]; total: number; rows: string[][] }>(`/api/jobs/${e(job)}/report?offset=${offset}&limit=${limit}`),
  evalXlsxUrl: (job: string, v: EvalOpts) => `/api/jobs/${e(job)}/eval.xlsx?o=${v.o}&bio=${v.bio}`,
  modelLabels: (ref: string, source: string) => req<{ ref: string; labels: string[] }>(`/api/model-labels?ref=${e(ref)}&source=${e(source)}`),
  writeMapped: (body: { ref: string; source: string; label_map: Record<string, string>; output: string }) => req<{ tags_changed: number; path: string }>("/api/labels/write", send("POST", body)),
  configEdit: () => req<ConfigState>("/api/config/edit"),
  configApply: (changes: any[], mtime: number) => req<ConfigState>("/api/config/edit", send("PUT", { changes, mtime })),
  configRaw: (text: string, mtime: number) => req<ConfigState>("/api/config/raw", send("PUT", { text, mtime })),
  configRestore: (name: string) => req<ConfigState>("/api/config/restore", send("POST", { name })),
  checkPaths: (paths: string[]) => req<{ path: string; resolved: string | null; exists: boolean }[]>("/api/config/check-paths", send("POST", { paths })),
  settings: () => req<Settings>("/api/settings"),
  updateLibs: () => req<Job>("/api/settings/update-libs", send("POST", {})),
  putLicense: (lic: any) => req<any>("/api/settings/license", send("PUT", lic)),
  putAws: (body: any) => req<Settings>("/api/settings/aws", send("PUT", body)),
  putHf: (token: string) => req<Settings>("/api/settings/hf", send("PUT", { token })),
  dropSecret: (which: "aws" | "hf") => req<Settings>(`/api/settings/${which}`, send("DELETE")),
};

/** one file as the raw request body (streams to disk on the server), with upload progress. Once every byte is sent
 *  it also asks the server how much arrived: a port forward / proxy can drop the reply to a long upload, and the file
 *  is complete on the server all the same (onWaiting: everything sent, waiting for the server to confirm) */
export function uploadFile(token: string, path: string, file: Blob, onProgress: (sent: number) => void, onWaiting?: () => void): Promise<void> {
  return new Promise((resolve, reject) => {
    let finished = false, timer: ReturnType<typeof setInterval> | undefined;
    const finish = (err?: Error) => {
      if (finished) return;
      finished = true;
      if (timer) clearInterval(timer);
      if (err) reject(err); else resolve();
    };
    const arrived = () => api.uploadStatus(token).then((r) => (r.files[path] ?? -1) >= file.size).catch(() => false);
    const x = new XMLHttpRequest();
    x.open("PUT", `/api/library/upload/${e(token)}?path=${e(path)}`);
    x.upload.onprogress = (ev) => onProgress(ev.loaded);
    x.upload.onload = () => {                            // every byte handed over: watch the server side too
      onWaiting?.();
      timer = setInterval(() => { arrived().then((ok) => { if (ok) finish(); }); }, 3000);
    };
    x.onload = () => (x.status < 300 ? finish() : finish(new Error(`${path}: ${x.status} ${x.responseText.slice(0, 200)}`)));
    x.onerror = () => { arrived().then((ok) => finish(ok ? undefined : new Error(`${path}: upload failed (network)`))); };
    x.send(file);
  });
}
