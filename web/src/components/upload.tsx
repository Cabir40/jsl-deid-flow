import { useRef, useState } from "react";
import { api, uploadFile, type StageSpec } from "../api";
import { KIND_LABEL } from "../stages";
import { uid } from "../util";
import { useApp } from "./ui";

/** kinds a file upload can bring in, and the files the picker offers (archives unpack; the import finds the file /
 *  model folder inside: config.json + weights for a ModernBERT model, metadata/ + stages/ for a pipeline) */
export const UPLOADABLE: Record<string, { accept: string; what: string }> = {
  notes: { accept: ".csv,.tsv,.parquet,.zip", what: "CSV / parquet with a text column (or a zip of it)" },
  conll: { accept: ".conll,.txt,.zip", what: ".conll file (or a zip of it)" },
  alab: { accept: ".json", what: "Annotation Lab JSON export" },
  preannotation: { accept: ".parquet,.zip,.tar,.gz,.tgz", what: "parquet file, or a zip of a parquet folder" },
  bert: { accept: ".zip,.tar,.gz,.tgz,.json,.safetensors,.bin,.txt,.model", what: "zip / tar.gz of the model folder, or its files" },
  pipeline: { accept: ".zip,.tar,.gz,.tgz", what: "zip / tar.gz of the pipeline folder" },
  ner: { accept: ".zip,.tar,.gz,.tgz", what: "zip / tar.gz of a saved MedicalNerModel (or MedicalBertForTokenClassifier) folder, or of a models/ner folder" },
  rule_based: { accept: ".zip,.tar,.gz,.tgz,.yaml,.yml,.json,.txt,.csv,.tsv", what: "a zip of a saved Spark model (used as it is), or a rule file: .json, .csv, .txt, .yaml (opens in the editor)" },
  guard: { accept: ".zip,.tar,.gz,.tgz", what: "zip / tar.gz of the nano guard folder (questions.json, code/, encoder/, tokenizer/, model.safetensors)" },
  phi_guard: { accept: ".zip,.tar,.gz,.tgz", what: "zip / tar.gz of a phi-guard-…-onnx folder (model.onnx, score.py, config.json, note.json, tokenizer.json)" },
};

const fmtBytes = (n: number) => (n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(2)} GB` : n >= 2 ** 20 ? `${(n / 2 ** 20).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);
const ARCHIVE = /\.(tar\.gz|tgz|zip|tar|gz|csv|tsv|parquet|conll|txt|json|safetensors|bin|model)$/i;
const cleanName = (s: string) => s.replace(ARCHIVE, "").replace(/[^A-Za-z0-9_.-]+/g, "_").replace(/^[._-]+/, "").slice(0, 80);

/** ⬆ Upload: pick files, send them (streamed to disk), import them into models/ or data/ as `name`; onDone(name)
 *  once the import job is done (it is then in the catalog as config:<kind>:<name>) */
export function UploadButton({ kind, onDone, small = false, label, ruleType, onText }: { kind: string; onDone?: (name: string) => void; small?: boolean; label?: string; ruleType?: string;
  /** a text file (not an archive) goes here instead of being imported: the rule editor opens it */
  onText?: (name: string, text: string) => void }) {
  const { toast, reloadJobs, reloadCat } = useApp();
  const inp = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const u = UPLOADABLE[kind];
  if (!u) return null;
  const run = async (list: FileList | null) => {
    if (!list || !list.length) return;
    const files = Array.from(list);
    if (onText && files.length === 1 && /\.(ya?ml|json|txt|csv|tsv)$/i.test(files[0].name)) {
      const f = files[0]; if (inp.current) inp.current.value = "";
      f.text().then((t) => onText(cleanName(f.name.replace(/\.ya?ml$/i, "")), t)); return;
    }
    const first = files.length > 1 && kind === "bert" ? "my_model" : cleanName(files[0].name) || kind;
    const name = cleanName(window.prompt(`Name of this ${KIND_LABEL[kind]} in the app (letters, digits, _ . -)`, first) || "");
    if (inp.current) inp.current.value = "";
    if (!name) return;
    const total = files.reduce((a, f) => a + f.size, 0);
    try {
      const token = uid("up").replace("_", "");
      let sent = 0, warn = "", made = name, real = kind;
      for (const [i, f] of files.entries()) {
        await uploadFile(token, f.name, f, (n) => setBusy(`uploading ${files.length > 1 ? `${i + 1}/${files.length} · ` : ""}${fmtBytes(sent + n)} / ${fmtBytes(total)}`),
          () => setBusy(`sent ${fmtBytes(sent + f.size)} · waiting for the server to confirm…`));
        sent += f.size;
      }
      setBusy("importing…");
      const job = await api.libImport({ kind, name, source: { type: "upload", token }, rule_type: ruleType });
      reloadJobs();
      for (let t = 0; t < 3600; t++) {                     // the import job: unpack, find the file / model, register
        await new Promise((r) => setTimeout(r, 2000));
        const j = await api.job(job.name, 5);
        if (j.status === "running") { setBusy(`importing… ${j.progress?.text || ""}`); continue; }
        if (j.status !== "done") throw new Error(`import ${name}: ${j.error || j.status} (see job ${job.name})`);
        // a rule list with several labels becomes one set per label (<name>_<LABEL>): pick the first
        if (kind === "rule_based") made = j.result?.split(" -> ")[1]?.split(" in ")[0].split(", ")[0] || name;
        if (kind === "guard" || kind === "phi_guard") real = j.result?.startsWith("phi_guard ") ? "phi_guard" : "guard";
        if (j.result?.includes("⚠")) warn = j.result.split("⚠")[1].trim();
        break;
      }
      reloadCat();
      toast(warn ? `${name} is imported, but ${warn} (Data & models)` : `${KIND_LABEL[kind]} ${name} is ready`, warn ? "err" : "ok");
      if (real !== kind) toast(`${name} is a ${KIND_LABEL[real]} model: use it in PHI leak check · ${real === "guard" ? "nano" : "PHI Guard"}`, "ok");
      else onDone?.(made);
    } catch (e: any) {
      toast(e.message, "err");
    } finally {
      setBusy(null);
    }
  };
  return (
    <>
      <input ref={inp} type="file" accept={u.accept} multiple={kind === "bert"} style={{ display: "none" }} onChange={(e) => run(e.target.files)} />
      <button className={`btn ${small ? "small" : ""}`} disabled={!!busy} title={`${u.what}; it goes to the app home's models/ or data/ folder`}
        onClick={() => inp.current?.click()}>{busy || label || `⬆ Upload ${KIND_LABEL[kind]}`}</button>
    </>
  );
}

/** some of a stage's upload buttons (stage.yaml uploads): those of `kinds`, e.g. at the upper right of the list they fill */
export function StageUploads({ stage, kinds, onDone }: { stage: string; kinds: string[]; onDone: (kind: string, name: string) => void }) {
  const { cfg } = useApp();
  const spec = cfg?.stages[stage], ks = (spec?.uploads || []).filter((k) => kinds.includes(k));
  if (!ks.length) return null;
  return <span className="uploads">{ks.map((k) => <UploadButton key={k} kind={k} small ruleType={spec?.rule_type} onDone={(n) => onDone(k, n)} />)}</span>;
}

/** the uploads that fill none of the stage's input lists (a guard model, a trained NER model); rule sets have their own list */
export const otherUploads = (spec?: StageSpec) => (spec?.uploads || []).filter((k) => !spec!.inputs.some((i) => i.kinds.includes(k)) && spec!.step !== "rule_based");

/** which guard model the PHI leak check uses */
export function GuardNote() {
  const { cat } = useApp();
  const used = (cat || []).find((a) => a.kind === "guard" && a.exists !== false && a.detail.includes("in use"));
  return <div className={used ? "note" : "need"} style={{ margin: "0 0 10px" }}>{used ? `without a guard picked here: ${used.ref}`
    : "no nano guard model yet: upload a zip of its folder (questions.json, code/, encoder/, tokenizer/, model.safetensors)"}</div>;
}
