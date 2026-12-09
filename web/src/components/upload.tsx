import { useRef, useState } from "react";
import { api, uploadFile } from "../api";
import { KIND_LABEL } from "../stages";
import { uid } from "../util";
import { useApp } from "./ui";

/** kinds a file upload can bring in, and the files the picker offers (archives unpack; the import finds the file /
 *  model folder inside: config.json + weights for a ModernBERT model, metadata/ + stages/ for a pipeline) */
export const UPLOADABLE: Record<string, { accept: string; what: string }> = {
  notes: { accept: ".csv,.tsv,.parquet,.zip", what: "CSV / parquet with a text column (or a zip of it)" },
  conll: { accept: ".conll,.txt,.zip", what: ".conll file (or a zip of it)" },
  preannotation: { accept: ".parquet,.zip,.tar,.gz,.tgz", what: "parquet file, or a zip of a parquet folder" },
  bert: { accept: ".zip,.tar,.gz,.tgz,.json,.safetensors,.bin,.txt,.model", what: "zip / tar.gz of the model folder, or its files" },
  pipeline: { accept: ".zip,.tar,.gz,.tgz", what: "zip / tar.gz of the pipeline folder" },
  guard: { accept: ".zip,.tar,.gz,.tgz", what: "zip / tar.gz of the guard model folder" },
};

const fmtBytes = (n: number) => (n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(2)} GB` : n >= 2 ** 20 ? `${(n / 2 ** 20).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);
const ARCHIVE = /\.(tar\.gz|tgz|zip|tar|gz|csv|tsv|parquet|conll|txt|json|safetensors|bin|model)$/i;
const cleanName = (s: string) => s.replace(ARCHIVE, "").replace(/[^A-Za-z0-9_.-]+/g, "_").replace(/^[._-]+/, "").slice(0, 80);

/** ⬆ Upload: pick files, send them (streamed to disk), import them into models/ or data/ as `name`; onDone(name)
 *  once the import job is done (it is then in the catalog as config:<kind>:<name>) */
export function UploadButton({ kind, onDone, small = false, label }: { kind: string; onDone?: (name: string) => void; small?: boolean; label?: string }) {
  const { toast, reloadJobs, reloadCat } = useApp();
  const inp = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const u = UPLOADABLE[kind];
  if (!u) return null;
  const run = async (list: FileList | null) => {
    if (!list || !list.length) return;
    const files = Array.from(list);
    const first = files.length > 1 && kind === "bert" ? "my_model" : cleanName(files[0].name) || kind;
    const name = cleanName(window.prompt(`Name of this ${KIND_LABEL[kind]} in the app (letters, digits, _ . -)`, first) || "");
    if (inp.current) inp.current.value = "";
    if (!name) return;
    const total = files.reduce((a, f) => a + f.size, 0);
    try {
      const token = uid("up").replace("_", "");
      let sent = 0;
      for (const [i, f] of files.entries()) {
        await uploadFile(token, f.name, f, (n) => setBusy(`uploading ${files.length > 1 ? `${i + 1}/${files.length} · ` : ""}${fmtBytes(sent + n)} / ${fmtBytes(total)}`),
          () => setBusy(`sent ${fmtBytes(sent + f.size)} · waiting for the server to confirm…`));
        sent += f.size;
      }
      setBusy("importing…");
      const job = await api.libImport({ kind, name, source: { type: "upload", token } });
      reloadJobs();
      for (let t = 0; t < 3600; t++) {                     // the import job: unpack, find the file / model, register
        await new Promise((r) => setTimeout(r, 2000));
        const j = await api.job(job.name, 5);
        if (j.status === "running") { setBusy(`importing… ${j.progress?.text || ""}`); continue; }
        if (j.status !== "done") throw new Error(`import ${name}: ${j.error || j.status} (see job ${job.name})`);
        break;
      }
      reloadCat();
      toast(`${KIND_LABEL[kind]} ${name} is ready`, "ok");
      onDone?.(name);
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
