import { useEffect, useMemo, useRef, useState } from "react";
import { api, uploadFile, type Artifact, type Job, type Settings } from "../api";
import { InfoPanel } from "../components/info";
import { DataViewer, VIEWABLE } from "../components/dataview";
import { UploadButton, UPLOADABLE } from "../components/upload";
import { JobsTable } from "../components/jobs";
import { Modal, Select, TextIn, useApp } from "../components/ui";
import { KIND_COLOR, KIND_LABEL } from "../stages";
import { uid, usePoll } from "../util";

const KIND_ORDER = ["notes", "conll", "preannotation", "alab", "bert", "pipeline", "phi_guard", "guard", "base_pipeline", "pretrained", "ner", "rule_based"];
const BY_NAME = ["base_pipeline", "pretrained"];        // JSL Models Hub names, nothing to upload
type Src = "upload" | "url" | "s3" | "hf" | "path";
const SRC_LABEL: Record<Src, string> = { upload: "Upload", url: "URL", s3: "S3", hf: "Hugging Face", path: "Path on this machine" };

export const fmtBytes = (n?: number | null) =>
  n == null ? "—" : n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(2)} GB` : n >= 2 ** 20 ? `${(n / 2 ** 20).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`;
const cleanName = (s: string) => s.replace(/\.(zip|tar|tgz|tar\.gz|csv|tsv|parquet|conll|txt)$/i, "").replace(/[^A-Za-z0-9_.-]+/g, "_").replace(/^[_.]+|_+$/g, "").slice(0, 80);

// ---------------------------------------------------------------- add
function AddPanel({ settings, onDone }: { settings: Settings | null; onDone: () => void }) {
  const { cat, toast, reloadJobs, reloadCat, go } = useApp();
  const [kind, setKind] = useState("conll");
  const [name, setName] = useState("");
  const [src, setSrc] = useState<Src>("upload");
  const [files, setFiles] = useState<{ file: File; path: string }[]>([]);
  const [urls, setUrls] = useState("");
  const [s3, setS3] = useState("s3://");
  const [repo, setRepo] = useState("");
  const [rev, setRev] = useState("");
  const [path, setPath] = useState("");
  const [mode, setMode] = useState("copy");
  const [jsl, setJsl] = useState("");
  const [relink, setRelink] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const fileIn = useRef<HTMLInputElement>(null), dirIn = useRef<HTMLInputElement>(null);
  const berts = (cat || []).filter((a) => a.kind === "bert" && a.exists !== false);
  const total = files.reduce((a, f) => a + f.file.size, 0);
  const suggest = (s: string) => { if (!name) setName(cleanName(s)); };

  const pick = (list: FileList | null, folder: boolean) => {
    if (!list || !list.length) return;
    const fs = Array.from(list).map((f) => ({ file: f, path: (folder && (f as any).webkitRelativePath) || f.name }));
    setFiles(fs);
    suggest(folder ? fs[0].path.split("/")[0] : fs[0].file.name);
  };
  const submit = async () => {
    try {
      let source: any;
      if (BY_NAME.includes(kind)) source = { type: "jsl", ref: jsl.trim() };
      else if (src === "upload") {
        if (!files.length) throw new Error("choose files or a folder first");
        const token = uid("up").replace("_", "");
        let sent = 0;
        for (const [i, f] of files.entries()) {
          await uploadFile(token, f.path, f.file, (n) => setBusy(`uploading ${i + 1}/${files.length} · ${fmtBytes(sent + n)} / ${fmtBytes(total)}`));
          sent += f.file.size;
        }
        source = { type: "upload", token };
      } else if (src === "url") source = { type: "url", urls: urls.split("\n").map((u) => u.trim()).filter(Boolean) };
      else if (src === "s3") source = { type: "s3", uri: s3.trim() };
      else if (src === "hf") source = { type: "hf", repo: repo.trim(), revision: rev.trim() || undefined };
      else source = { type: "path", path: path.trim(), mode };
      setBusy("starting the import…");
      const r = await api.libImport({ kind, name: name.trim(), source, relink_bert: kind === "pipeline" && relink ? relink : null });
      if (r.registered) toast(`added ${KIND_LABEL[kind]} ${name}`, "ok");
      else toast(`importing ${name}: job ${r.name}`, "ok");
      setFiles([]); setName(""); setUrls(""); setPath(""); setJsl("");
      reloadJobs(); reloadCat(); onDone();
    } catch (e: any) {
      toast(e.message, "err");
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="card">
      <header><span className="t">+ Add data or a model</span><span className="m">it goes to the app's library; imports run as jobs (see below)</span></header>
      <div className="body">
        <div className="form" style={{ gridTemplateColumns: "220px minmax(0, 1fr) minmax(0, 1fr)" }}>
          <div className="field"><label>what</label>
            <Select value={kind} options={KIND_ORDER.map((k) => ({ value: k, label: KIND_LABEL[k] }))} onChange={setKind} /></div>
          <div className="field"><label>name in the app (letters, digits, _ . -)</label><TextIn value={name} onChange={(v) => setName(cleanName(v) === v ? v : v.replace(/[^A-Za-z0-9_.-]/g, "_"))} placeholder="e.g. gold_v1" /></div>
          <div className="field"><label>expected</label><div className="note" style={{ paddingTop: 6 }}>{
            { notes: "CSV or parquet with a text column", conll: ".conll file (gold format, or token + label)", alab: ".json export with completed Annotation Lab text annotations", preannotation: "parquet file / folder with ner_chunk and masked columns",
              bert: "folder: config.json, tokenizer files, model.safetensors", pipeline: "saved Spark PipelineModel folder (metadata/ + stages/)",
              phi_guard: "zip of a phi-guard-…-onnx folder: model.onnx, score.py, config.json, note.json, tokenizer.json", guard: "folder: questions.json, code/inference.py, encoder/, tokenizer/, model.safetensors", base_pipeline: "a JSL pretrained pipeline name", ner: "zip of a saved MedicalNerModel folder", rule_based: "rules.yaml, a ContextualParser .json, regex~LABEL / phrase#LABEL lines, or a saved rule model",
              pretrained: "an NER model name: zeroshot_ner…, zeroshot_multitask…, ner_…, bert_token_classifier_ner…" }[kind]}
            {!BY_NAME.includes(kind) && " · zip / tar.gz archives unpack by themselves"}</div></div>
        </div>

        {BY_NAME.includes(kind) ? (
          <div className="field mt"><label>JSL Models Hub name (downloaded with the licence on first use)</label>
            <TextIn value={jsl} onChange={(v) => { setJsl(v); suggest(v.replace(/^clinical_deidentification_/, "")); }} placeholder={kind === "pretrained" ? "zeroshot_ner_deid_subentity_merged_large" : "clinical_deidentification_docwise_benchmark_optimized_v2"} /></div>
        ) : (<>
          <div className="seg mt">{(Object.keys(SRC_LABEL) as Src[]).map((s) => <a key={s} className={src === s ? "on" : ""} onClick={() => setSrc(s)}>{SRC_LABEL[s]}</a>)}</div>
          <div className="mt">
            {src === "upload" && (
              <div onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
                onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files, false); }}
                style={{ border: `1.5px dashed ${drag ? "var(--blue)" : "var(--line2)"}`, borderRadius: 6, padding: 16, background: drag ? "#132030" : "var(--panel2)" }}>
                <div className="row">
                  <button className="btn" onClick={() => fileIn.current?.click()}>Choose files…</button>
                  <button className="btn" onClick={() => dirIn.current?.click()}>Choose a folder…</button>
                  <span className="note">or drop files here · a model folder: choose the folder, or drop its .zip</span>
                </div>
                <input ref={fileIn} type="file" multiple hidden onChange={(e) => pick(e.target.files, false)} />
                <input ref={dirIn} type="file" hidden {...({ webkitdirectory: "", directory: "" } as any)} onChange={(e) => pick(e.target.files, true)} />
                {files.length > 0 && <div className="mono mt">{files.length} file{files.length > 1 ? "s" : ""} · {fmtBytes(total)} · {files.slice(0, 4).map((f) => f.path).join(", ")}{files.length > 4 ? ", …" : ""}</div>}
              </div>)}
            {src === "url" && (<div className="field"><label>URL(s), one per line · a folder: every file's URL (the folder layout is kept) · e.g. public S3 https links</label>
              <textarea className="in" rows={4} value={urls} onChange={(e) => { setUrls(e.target.value); suggest(e.target.value.trim().split("\n")[0].split("/").filter(Boolean).slice(-1)[0] || ""); }}
                placeholder="https://s3.us-east-1.amazonaws.com/bucket/folder/model.safetensors" /></div>)}
            {src === "s3" && (<div className="field"><label>s3://bucket/prefix (a file, or everything under a folder)</label>
              <TextIn value={s3} onChange={(v) => { setS3(v); suggest(v.replace(/\/$/, "").split("/").slice(-1)[0]); }} />
              <div className="help">{settings?.aws.present ? `AWS keys ${settings.aws.key} (Config → Credentials)` : "no AWS keys in the app: the machine's AWS profile / role is used, or add keys in Config → Credentials"}</div></div>)}
            {src === "hf" && (<div className="form" style={{ gridTemplateColumns: "minmax(0, 2fr) minmax(0, 1fr)" }}>
              <div className="field"><label>Hugging Face repo id</label><TextIn value={repo} onChange={(v) => { setRepo(v); suggest(v.split("/").slice(-1)[0]); }} placeholder="organisation/model-name" />
                <div className="help">{settings?.hf.present ? "token: set (private repos work)" : "no token: public repos only (Config → Credentials)"}</div></div>
              <div className="field"><label>revision (optional)</label><TextIn value={rev} onChange={setRev} placeholder="main" /></div></div>)}
            {src === "path" && (<div className="form" style={{ gridTemplateColumns: "minmax(0, 2fr) minmax(0, 1fr)" }}>
              <div className="field"><label>file or folder on this machine (in Docker: a mounted folder)</label><TextIn value={path} onChange={(v) => { setPath(v); suggest(v.replace(/\/$/, "").split("/").slice(-1)[0]); }} placeholder="/mnt/models/my_model" /></div>
              <div className="field"><label>how</label><Select value={mode} options={[{ value: "copy", label: "copy into the library" }, { value: "link", label: "use it where it is (link)" }]} onChange={setMode} /></div></div>)}
          </div>
          {kind === "pipeline" && <div className="field mt" style={{ maxWidth: 520 }}><label>ModernBERT model for its ModernBERT stage (pipelines with a ModernBERT stage)</label>
            <Select value={relink} options={[{ value: "", label: "— none / keep as it is —" }, ...berts.map((b) => ({ value: b.ref, label: `${b.ref} (${b.origin})` }))]} onChange={setRelink} />
            <div className="help">the stage keeps the path of the machine it was built on; the app points it at this model (add the model first)</div></div>}
        </>)}

        <div className="row mt">
          <button className="btn primary" disabled={!!busy || !name.trim()} onClick={submit}>{BY_NAME.includes(kind) ? "Add" : "▶ Import"}</button>
          {busy && <span className="mono y">{busy}</span>}
          <span className="spacer" />
          <span className="link mono" onClick={() => go("#/config")}>credentials →</span>
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- list
/** downloads.yaml: models and data the repo links to, one click to import (a fetch job each) */
function DownloadsCard({ onDone }: { onDone: () => void }) {
  const { toast } = useApp();
  const [d, reload] = usePoll(api.downloads, 0);
  if (!d || (!d.items.length && !d.error)) return null;
  const where = (s: any) => s.type === "hf" ? `Hugging Face ${s.repo}` : s.type === "jsl" ? `JSL ${s.ref}` : s.type === "s3" ? s.uri
    : (s.urls || []).map((u: string) => { try { return new URL(u).host; } catch { return u; } }).join(", ");
  const get = (it: any) => api.libImport({ kind: it.kind, name: it.name, source: it.source, relink_bert: it.relink_bert || null })
    .then(() => { toast(`importing ${it.name}: see Imports`, "ok"); reload(); onDone(); }).catch((e) => toast(e.message, "err"));
  return (
    <div className="card mt">
      <header><span className="t">Downloads</span><span className="m">listed in downloads.yaml · one click to import</span></header>
      {d.error && <div className="errbox">{d.error}</div>}
      <table><tbody>{d.items.map((it) => (
        <tr key={it.kind + it.name}><td className="mono">{it.name}</td><td style={{ color: KIND_COLOR[it.kind] }}>{KIND_LABEL[it.kind] || it.kind}</td>
          <td className="muted">{it.description}</td><td className="mono muted">{where(it.source)}</td>
          <td className="nw">{it.error ? <span className="r">{it.error}</span> : it.added ? <span className="pill done">added</span>
            : <button className="btn small primary" onClick={() => get(it)}>⬇ Import</button>}</td></tr>))}</tbody></table>
    </div>
  );
}

export function LibraryPage() {
  const { cat, cfg, toast, reloadCat, go } = useApp();
  const [lib, reloadLib] = usePoll(api.library, 15000);
  const [settings] = usePoll(api.settings, 0);
  const [imports] = usePoll(() => api.jobs("fetch"), 3000);
  const [modal, setModal] = useState<any>(null);
  const reload = () => { reloadLib(); reloadCat(); };
  const libItem = (a: Artifact) => lib?.items.find((i) => i.kind === a.kind && i.name === a.ref);
  const groups = useMemo(() => KIND_ORDER.map((k) => [k, (cat || []).filter((a) => a.kind === k)] as [string, Artifact[]]), [cat]);   // rule sets: listed, not imported

  const remove = (a: Artifact) => {
    const it = libItem(a);
    const linked = it?.source?.mode === "link" || (it?.path || "").startsWith("/");
    setModal(<Modal title={`Remove ${KIND_LABEL[a.kind]} "${a.ref}"?`} onClose={() => setModal(null)}
      actions={<><button className="btn" onClick={() => setModal(null)}>Cancel</button>
        <button className="btn dangerfill" onClick={() => api.libRemove(a.kind, a.ref).then((r) => { setModal(null); reload(); toast(`removed ${a.ref}${r.files_deleted ? " and its files" : ""}`); }).catch((e) => toast(e.message, "err"))}>Remove</button></>}>
      {linked ? <>It is <b>linked</b>: the app forgets it, the files at <b>{it?.abs_path}</b> stay.</>
        : <>Its files in the library (<b>{fmtBytes(it?.size)}</b>) are deleted.</>}
      <div className="note mt">Flows that use it will show it as missing.</div>
    </Modal>);
  };
  const del = (a: Artifact) => api.dataDeleteCheck(a.kind, a.ref).then((c) => setModal(
    <Modal title={`Delete ${KIND_LABEL[a.kind]} "${a.ref}"?`} onClose={() => setModal(null)}
      actions={<><button className="btn" onClick={() => setModal(null)}>Cancel</button>
        {a.kind === "pipeline" && c.problem?.startsWith("a custom pipeline") ? <button className="btn primary" onClick={() => { setModal(null); go(`#/stage/custom_pipeline/${encodeURIComponent(a.ref)}`); }}>Open it on Custom Pipeline</button>
          : <button className="btn dangerfill" disabled={!!c.problem} onClick={() => api.dataDelete(a.kind, a.ref).then((r) => { setModal(null); reload(); toast(`deleted ${r.deleted} · ${fmtBytes(r.size)} freed`, "ok"); }).catch((e) => toast(e.message, "err"))}>Delete</button>}</>}>
      {c.problem ? <div className="need">{c.problem}</div> : <>
        <p>Deletes <b className="mono">{c.path}</b> ({fmtBytes(c.size)}) for good.</p>
        {c.pipelines.length > 0 && <div className="need mt">⚠ these pipelines use this model in their ModernBERT stage and stop working without it: <b>{c.pipelines.join(", ")}</b></div>}
        {c.flows.length > 0 && <div className="note mt">In {c.flows.map((f) => f.flow).join(", ")}: its box {c.flows.some((f) => f.made_by.length) ? `shows it as not made yet (▶ Run flow makes it again with ${[...new Set(c.flows.flatMap((f) => f.made_by))].join(", ")})` : "shows it as missing"}.</div>}</>}
    </Modal>)).catch((e) => toast(e.message, "err"));
  const relink = (a: Artifact) => {
    let bert = "";
    const berts = (cat || []).filter((b) => b.kind === "bert" && b.exists !== false);
    api.pipelineBert(a.ref).then((info) => setModal(
      <Modal title={`Relink the ModernBERT stage of "${a.ref}"`} onClose={() => setModal(null)}
        actions={<><button className="btn" onClick={() => setModal(null)}>Cancel</button>
          <button className="btn primary" onClick={() => { if (!bert) return toast("pick a model", "err"); api.relink(a.ref, bert).then((r) => { setModal(null); reload(); toast(`relinked ${r.stages} stage(s) → ${bert}`, "ok"); }).catch((e) => toast(e.message, "err")); }}>Relink</button></>}>
        {info.stages.length ? info.stages.map((s) => <div key={s.stage} className="note">{s.stage}: model <b>{s.model_dir}</b> {s.ok ? <span className="g">✓ found here</span> : <span className="r">✗ not on this machine</span>}</div>)
          : <div className="note">this pipeline has no ModernBERT stage</div>}
        <div className="field mt"><label>use this ModernBERT model</label>
          <select className="in" defaultValue="" onChange={(e) => { bert = e.target.value; }}>
            <option value="">— pick —</option>{berts.map((b) => <option key={b.id} value={b.ref}>{b.ref} ({b.origin})</option>)}</select></div>
        <div className="note mt">The stage keeps its settings (threads, batch, max length); only the model folder and the predict_phi.py folder change.</div>
      </Modal>)).catch((e) => toast(e.message, "err"));
  };

  const empty = (cat || []).filter((a) => a.origin !== "app" && !BY_NAME.includes(a.kind)).length === 0;
  return (
    <div className="scroll">
      <div className="head"><h1>Data &amp; models</h1><span className="sub">app home {lib?.home || cfg?.home} · the library + config.yaml entries + what the app made</span></div>
      {settings && !settings.license.present && <div className="need" style={{ marginBottom: 12 }}>No Spark NLP for Healthcare licence yet: Spark stages (Build Pipeline, Prediction, CoNLL audits) need it. <span className="link" onClick={() => go("#/config")}>Add it on the Config page →</span></div>}
      {empty && <div className="note" style={{ marginBottom: 10 }}>Nothing here yet. Add notes, CoNLL files, a ModernBERT model and the guard model; JSL pipelines (large_v2, optimized_v2) download with the licence.</div>}
      <AddPanel settings={settings} onDone={reloadLib} />
      <DownloadsCard onDone={reload} />
      {imports && imports.length > 0 && <div className="card mt"><header><span className="t">Imports</span><span className="m">fetch jobs · newest first</span></header>
        <JobsTable jobs={imports.slice(0, 6)} onPick={(n) => go(`#/jobs/${n}`)} /></div>}
      {groups.map(([k, items]) => (
        <div className="card mt" key={k}>
          <header><span className="t" style={{ color: KIND_COLOR[k] }}>{KIND_LABEL[k]}</span><span className="m">{items.length}</span>
            <span className="spacer" />{UPLOADABLE[k] && <UploadButton kind={k} small onDone={reload} />}</header>
          {!items.length ? <div className="empty">none yet</div> :
            <table><thead><tr><th>name</th><th>from</th><th>found</th><th>size</th><th>detail</th><th>path</th><th></th></tr></thead>
              <tbody>{items.map((a) => (
                <tr key={a.id}>
                  <td className="mono nw">{a.ref}</td>
                  <td className="nw">{a.origin === "app" ? "models/ · data/" : a.origin === "library" ? `imported · ${a.from || ""}` : "config.yaml"}</td>
                  <td>{a.exists === false ? <span className="r">✗ missing</span> : <span className="g">✓</span>}</td>
                  <td className="mono nw">{fmtBytes(a.size)}</td>
                  <td className={a.detail?.startsWith("⚠") ? "y" : "muted"}><div className="ell" style={{ maxWidth: 300 }} title={a.detail}>{a.detail}</div></td>
                  <td className="mono muted"><div className="ell" style={{ maxWidth: 380 }} title={a.path || ""}>{a.path || "—"}</div></td>
                  <td className="nw"><button className="btn small" title="what the app knows about it" onClick={() => setModal(
                    <Modal wide title={`${KIND_LABEL[a.kind]} · ${a.ref}`} onClose={() => setModal(null)}><InfoPanel kind={a.kind} refName={a.ref} source={a.source} wrap={false} /></Modal>)}>ⓘ</button>{" "}
                  {VIEWABLE.includes(a.kind) && a.exists !== false && <><button className="btn small" title="look at its notes and labels" onClick={() => setModal(
                    <DataViewer kind={a.kind} refName={a.ref} source={a.source} onClose={() => setModal(null)} />)}>View</button>{" "}</>}
                    {a.kind === "pipeline" && (a.origin === "library" || a.source === "app") && <><button className="btn small" title="point its ModernBERT stage at a model here (after copying a pipeline from another machine)" onClick={() => relink(a)}>Relink</button>{" "}</>}
                    {a.origin === "library" && <button className="btn small danger" onClick={() => remove(a)}>Remove</button>}
                    {a.origin === "app" && a.exists !== false && !["rule_based", "base_pipeline"].includes(a.kind) && <button className="btn small danger" title="delete this file or folder (made by the app)" onClick={() => del(a)}>Delete</button>}</td>
                </tr>))}</tbody></table>}
        </div>))}
      {modal}
    </div>
  );
}

// ---------------------------------------------------------------- credentials (Config page)
export function Credentials() {
  const { toast, reloadCat, reloadCfg, reloadJobs, go } = useApp();
  const [s, reload] = usePoll(api.settings, 0);
  const [upd, setUpd] = useState<Job | null>(null);
  useEffect(() => {                                        // an update started here: follow its job
    if (!upd || upd.status !== "running") return;
    const t = setTimeout(() => api.job(upd.name, 5).then((j) => { setUpd(j); if (j.status !== "running") { reload(); reloadCfg(); toast(j.status === "done" ? j.result || "libraries updated" : `update: ${j.error || j.status}`, j.status === "done" ? "ok" : "err"); } })
      .catch(() => setUpd({ ...upd })), 2000);
    return () => clearTimeout(t);
  }, [upd]);   // eslint-disable-line react-hooks/exhaustive-deps
  const [aws, setAws] = useState({ access_key_id: "", secret_access_key: "", session_token: "", region: "" });
  const [hf, setHf] = useState("");
  const licIn = useRef<HTMLInputElement>(null);
  if (!s) return <div className="card"><div className="empty">loading…</div></div>;
  const lic = s.license;
  const upLicense = (f?: File) => f && f.text().then((t) => api.putLicense(JSON.parse(t))).then(() => { toast("licence saved on this machine", "ok"); reload(); reloadCat(); reloadCfg(); })
    .catch((e) => toast(e instanceof SyntaxError ? "not a JSON file" : e.message, "err"));
  return (
    <div className="card">
      <header><span className="t">Credentials</span><span className="m">stored in {s.home}/secrets on this machine (owner-only files); never shown again</span></header>
      <div className="body grid2e" style={{ gridTemplateColumns: "repeat(3, minmax(0, 1fr))" }}>
        <div>
          <h4 className="note" style={{ margin: "0 0 6px" }}>JSL LICENCE (Spark NLP for Healthcare)</h4>
          {lic.present ? <div className="mono g">✓ {lic.ok === false ? <span className="r">unreadable</span> : `version ${lic.jsl_version} (public ${lic.public_version})`}</div> : <div className="mono r">✗ none</div>}
          <div className="note">{lic.path}</div>
          {lic.managed ? <>
            <input ref={licIn} type="file" accept=".json,application/json" hidden onChange={(e) => upLicense(e.target.files?.[0])} />
            <button className="btn mt" onClick={() => licIn.current?.click()}>{lic.present ? "Replace" : "Upload"} licence JSON…</button></>
            : <div className="note mt">config.yaml sets this path: replace the file there, or remove the license line to keep it in secrets/</div>}
          {lic.present && lic.libs && <div style={{ marginTop: 12 }}>
            <div className={`mono ${lic.libs.ok ? "g" : "y"}`}>{lic.libs.ok ? "✓" : "⚠"} installed libraries: {lic.libs.installed ? `${lic.libs.installed[0]} (public ${lic.libs.installed[1]})` : "none"}</div>
            {!lic.libs.ok && <div className="note">the licence only opens version {lic.libs.licence?.[0]}: Spark jobs fail until the libraries are updated</div>}
            {upd?.status === "running" ? <div className="mono mt">{upd.progress?.text || "starting…"} <span className="link" onClick={() => go(`#/jobs/${upd.name}`)}>log →</span></div>
              : <button className={`btn mt ${lic.libs.ok ? "" : "primary"}`} title="installs the licence's Spark NLP versions on the data volume (once: they stay after a restart or a Docker rebuild), and checks them with a Spark start"
                onClick={() => api.updateLibs().then((j) => { setUpd(j); reloadJobs(); }).catch((e) => toast(e.message, "err"))}>{lic.libs.ok ? "Reinstall libraries" : `Update libraries to ${lic.libs.licence?.[0]}`}</button>}
            {upd && upd.status !== "running" && upd.status !== "done" && <div className="errbox">{upd.error || upd.status} <span className="link" onClick={() => go(`#/jobs/${upd.name}`)}>log →</span></div>}
          </div>}
        </div>
        <div>
          <h4 className="note" style={{ margin: "0 0 6px" }}>AWS (S3 imports)</h4>
          {s.aws.present ? <div className="mono g">✓ key {s.aws.key}{s.aws.region ? ` · ${s.aws.region}` : ""}{s.aws.session ? " · session token" : ""}</div> : <div className="mono muted">none: the machine's profile / role is used</div>}
          <div className="form mt" style={{ gridTemplateColumns: "1fr 1fr", gap: 6 }}>
            <input className="in" placeholder="access key id" value={aws.access_key_id} onChange={(e) => setAws({ ...aws, access_key_id: e.target.value })} />
            <input className="in" placeholder="secret access key" type="password" value={aws.secret_access_key} onChange={(e) => setAws({ ...aws, secret_access_key: e.target.value })} />
            <input className="in" placeholder="session token (optional)" type="password" value={aws.session_token} onChange={(e) => setAws({ ...aws, session_token: e.target.value })} />
            <input className="in" placeholder="region (optional)" value={aws.region} onChange={(e) => setAws({ ...aws, region: e.target.value })} />
          </div>
          <div className="row mt"><button className="btn" onClick={() => api.putAws(aws).then(() => { toast("AWS keys saved", "ok"); setAws({ access_key_id: "", secret_access_key: "", session_token: "", region: "" }); reload(); }).catch((e) => toast(e.message, "err"))}>Save</button>
            {s.aws.present && <button className="btn danger" onClick={() => api.dropSecret("aws").then(reload)}>Remove</button>}</div>
        </div>
        <div>
          <h4 className="note" style={{ margin: "0 0 6px" }}>HUGGING FACE TOKEN (private repos)</h4>
          {s.hf.present ? <div className="mono g">✓ set</div> : <div className="mono muted">none: public repos only</div>}
          <input className="in mt" type="password" placeholder="hf_…" value={hf} onChange={(e) => setHf(e.target.value)} />
          <div className="row mt"><button className="btn" onClick={() => api.putHf(hf).then(() => { toast("token saved", "ok"); setHf(""); reload(); }).catch((e) => toast(e.message, "err"))}>Save</button>
            {s.hf.present && <button className="btn danger" onClick={() => api.dropSecret("hf").then(reload)}>Remove</button>}</div>
        </div>
      </div>
    </div>
  );
}
