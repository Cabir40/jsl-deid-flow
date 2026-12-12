import { useMemo, useState } from "react";
import { api, type DeidMapping, type DeidState, type DeidTableInfo, type Job } from "../api";
import { DeidPreviewResult } from "../components/deidPreview";
import { JobDetail, JobsTable } from "../components/jobs";
import { Modal, NumIn, Select, TextIn, useApp } from "../components/ui";
import { UploadButton } from "../components/upload";
import { fmtTime, usePoll } from "../util";

/** the run settings both pages send (server/deidsetup.run_params) */
type RunForm = Record<string, any>;
const DEF: RunForm = { extract: "keep", extract_method: "unload", deidentify: true, files_per_batch: 0, seed: 10, days: 14, seconds: 1209600,
  ref_source: "faker", unnormalized_date_mode: "mask", text_col: "both", blob_to_text: true, target: "" };
const TEXT_OUTPUTS = [{ value: "both", label: "Obfuscated and masked" }, { value: "obfuscated", label: "Obfuscated only" }, { value: "masked", label: "Masked only" }];

function useDeid() { return usePoll(() => api.deid(), 0); }

function useNlpPipelines() {
  const { cat } = useApp();
  return useMemo(() => {
    const byName = new Map<string, NonNullable<typeof cat>[number]>();
    for (const item of cat || []) {
      if (item.kind !== "pipeline" || item.exists === false) continue;
      if (!byName.has(item.ref) || item.source === "app") byName.set(item.ref, item);
    }
    return [...byName.values()];
  }, [cat]);
}

function Sec({ title, meta, add, children }: { title: string; meta?: string; add?: React.ReactNode; children: React.ReactNode }) {
  return <div className="card dsec"><header><span className="t">{title}</span>{meta && <span className="m">{meta}</span>}<span className="spacer" />{add}</header>{children}</div>;
}

// ================================================================ page 1: setup + try
export function DeidSetupPage() {
  const [st, reload] = useDeid();
  const [modal, setModal] = useState<React.ReactNode>(null);
  if (!st) return <div className="scroll"><div className="empty">loading…</div></div>;
  return <DeidSetup st={st} reload={reload} modal={modal} setModal={setModal} />;
}

function DeidSetup({ st, reload, modal, setModal }: { st: DeidState; reload: () => void; modal: React.ReactNode; setModal: (modal: React.ReactNode) => void }) {
  const [f, set] = useRunForm(st);
  const pipes = useNlpPipelines();
  const close = () => { setModal(null); reload(); };
  const setup = { st, open: setModal, close };
  return (
    <div className="scroll deid-workspace">
      <div className="head deid-page-head">
        <h1>De-identification</h1>
        <a className="btn small" href="#/deid-runs">Batch runs</a>
      </div>
      <section id="deid-setup" aria-label="De-identification setup">
        <Envs {...setup} selected={f.env} onSelect={(name) => set("env", name)} />
        <Conns {...setup} selected={f.source} onSelect={(name) => set("source", name)} />
        <Maps {...setup} selected={f.mapping} onSelect={(name) => set("mapping", name)} />
        <Pipes pipes={pipes} open={setModal} close={close} selected={f.pipeline} onSelect={(name) => set("pipeline", name)} />
      </section>
      <Try st={st} f={f} set={set} pipes={pipes} open={setModal} />
      {modal}
    </div>
  );
}

type SecP = { st: DeidState; open: (m: React.ReactNode) => void; close: () => void;
  selected: string; onSelect: (name: string) => void };

function SetupChoice({ name, selected, onSelect, disabled }: Pick<SecP, "selected" | "onSelect"> & { name: string; disabled?: boolean }) {
  return <button className="deid-setup-choice" type="button" disabled={disabled} aria-pressed={name === selected} onClick={() => onSelect(name)}>{name}</button>;
}

function Envs({ st, open, close, selected, onSelect }: SecP) {
  const { toast, reloadJobs } = useApp();
  const [jobs] = usePoll(() => api.jobs("deid_env"), 4000);
  const building = (jobs || []).filter((j) => j.status === "running");
  const build = (name: string, rebuild: boolean) => open(<EnvModal st={st} name={name} rebuild={rebuild} close={close} onDone={(n, j) => { toast(`building ${n} · ${j} (5–10 min)`, "ok"); reloadJobs(); close(); }} />);
  return <Sec title="Environments" meta="each run uses one: its own Python, Java and Spark NLP" add={<button className="btn small" onClick={() => build("deid", false)}>+ Build</button>}>
    {!st.envs.length && !building.length ? <div className="empty">none yet</div> :
      <table className="dt"><tbody>
        {st.envs.map((x) => <tr key={x.name}><td className="mono b"><SetupChoice name={x.name} selected={selected} onSelect={onSelect} disabled={!x.exists} /></td><td>{x.method} · Python {(x as any).python_version || "3.10"} · Java {(x as any).java_version || "?"} · JSL {x.jsl_version}</td><td className="mono muted"><div className="ell" title={x.python}>{x.python}</div></td>
          <td className="nw">{x.exists ? <span className="g">ready</span> : <span className="r">missing</span>} · {fmtTime(x.built)}</td>
          <td className="nw r-acts"><button className="btn small" title="build it again (the Spark start at the end is the test)" onClick={() => build(x.name, true)}>Rebuild</button>
            <button className="jdel" title="delete it" onClick={() => open(<Modal title={`Delete the environment ${x.name}?`} onClose={close} actions={<><button className="btn" onClick={close}>Cancel</button>
              <button className="btn dangerfill" onClick={() => api.deidEnvDelete(x.name).then(() => { toast(`deleted ${x.name}`); close(); }).catch((e) => toast(e.message, "err"))}>Delete</button></>}>Its folder (Python, Java, libraries) goes. Runs made with it, and their data, stay.</Modal>)}>✕</button></td></tr>)}
        {building.map((j) => <tr key={j.name}><td className="mono b">{j.params?.name}</td><td colSpan={3} className="y">building · {j.progress?.text || "starting…"}</td><td /></tr>)}
      </tbody></table>}
  </Sec>;
}

function EnvModal({ st, name, rebuild, close, onDone }: { st: DeidState; name: string; rebuild: boolean; close: () => void; onDone: (name: string, job: string) => void }) {
  const { toast } = useApp();
  const old = st.envs.find((x: any) => x.name === name) as any;
  const [f, setF] = useState({ name, method: old?.method || "auto", python: old?.python_version || "3.10", java: String(old?.java_version || "11").replace(/^1\.8.*/, "8").split(".")[0], ca_bundle: st.ca.ca_bundle, truststore: st.ca.truststore, rebuild });
  const set = (k: string, v: string) => setF((x) => ({ ...x, [k]: v }));
  return <Modal title={rebuild ? `Build ${name} again` : "Build an environment"} onClose={close} actions={<><button className="btn" onClick={close}>Cancel</button>
    <button className="btn primary" onClick={() => api.deidEnvBuild(f).then((j) => onDone(f.name, j.name)).catch((e) => toast(e.message, "err"))}>▶ Build</button></>}>
    <div className="form">
      <div className="field"><label>name</label><TextIn value={f.name} disabled={rebuild} onChange={(v) => set("name", v)} /></div>
      <div className="field"><label>how</label><Select value={f.method} options={[{ value: "auto", label: "auto (conda if found)" }, { value: "conda", label: "conda (brings its own Java)" }, { value: "venv", label: "venv (this machine's Java)" }]} onChange={(v) => set("method", v)} /></div>
      <div className="field"><label>Python</label><Select value={f.python} options={[{ value: "3.10", label: "3.10 (tested)" }, { value: "3.11", label: "3.11" }, { value: "3.12", label: "3.12" }]} onChange={(v) => set("python", v)} /></div>
      <div className="field"><label>Java {f.method === "venv" ? "(venv: this machine's)" : ""}</label><Select value={f.java} options={[{ value: "8", label: "8" }, { value: "11", label: "11 (tested)" }, { value: "17", label: "17" }]} onChange={(v) => set("java", v)} /></div>
      <div className="field"><label>CA bundle (pip, conda)</label><TextIn value={f.ca_bundle} placeholder="none" onChange={(v) => set("ca_bundle", v)} /></div>
      <div className="field"><label>Java truststore</label><TextIn value={f.truststore} placeholder="none" onChange={(v) => set("truststore", v)} /></div>
    </div>
    <div className="note mt">Python and Java (with conda; a venv uses this machine's Java), torch (CPU), the app's tested packages, the Snowflake connector, and Spark NLP for Healthcare in the licence's version; then a Spark start as a test. The CA files are this machine's own (for a company proxy that inspects HTTPS); empty them if not needed.</div>
  </Modal>;
}

function ConnModal({ type, c, close }: { type: "snowflake" | "local"; c?: any; close: () => void }) {
  const { toast } = useApp();
  const [f, setF] = useState<Record<string, string>>({ type, name: c?.name || "", account: c?.account || "", user: c?.user || "", role: c?.role || "", warehouse: c?.warehouse || "", token: "", path: c?.path || "" });
  const set = (k: string, v: string) => setF((x) => ({ ...x, [k]: v }));
  return <Modal title={`${c ? "Edit" : "New"} ${type === "local" ? "local folder" : "Snowflake connection"}`} onClose={close} actions={<><button className="btn" onClick={close}>Cancel</button>
    <button className="btn primary" onClick={() => api.deidConnSave(f).then((r) => { toast(`saved ${r.name}`, "ok"); close(); }).catch((e) => toast(e.message, "err"))}>Save</button></>}>
    <div className="form">
      <div className="field"><label>name</label><TextIn value={f.name} disabled={!!c} onChange={(v) => set("name", v)} /></div>
      {type === "local" ? <div className="field" style={{ gridColumn: "span 2" }}><label>folder on this machine (one sub-folder of parquet per table)</label><TextIn value={f.path} placeholder="/home/…/data/base_tables" onChange={(v) => set("path", v)} /></div>
        : <>{(["account", "user", "role", "warehouse"] as const).map((k) => <div key={k} className="field"><label>{k}</label><TextIn value={f[k]} onChange={(v) => set(k, v)} /></div>)}
          <div className="field"><label>token (password)</label><input className="in" type="password" autoComplete="new-password" value={f.token} placeholder={c ? "empty: keep the saved one" : ""} onChange={(e) => set("token", e.target.value)} /></div></>}
    </div>
    {type === "snowflake" && <div className="note mt">Read-only access is enough. The token is kept in secrets/ (only this app can read it) and never shown again; bundles never contain it.</div>}
  </Modal>;
}

function Conns({ st, open, close, selected, onSelect }: SecP) {
  const { toast } = useApp();
  const [test, setTest] = useState<Record<string, string>>({});
  const env = st.envs[0]?.name || "";
  const edit = (type: "snowflake" | "local", c?: any) => open(<ConnModal type={type} c={c} close={close} />);
  const run = (n: string) => { setTest((t) => ({ ...t, [n]: "connecting…" })); api.deidConnTest(n, env).then((r: any) => setTest((t) => ({ ...t, [n]: r.version === "local folder" ? `✓ ${r.tables.length} table folder(s)` : `✓ ${r.user} · ${r.role} · ${r.warehouse} · ${r.databases.length} databases` })))
    .catch((e) => setTest((t) => ({ ...t, [n]: `✕ ${e.message}` }))); };
  return <Sec title="Connections" meta="where the tables come from" add={<><button className="btn small" onClick={() => edit("snowflake")}>+ Snowflake</button><button className="btn small" onClick={() => edit("local")}>+ Local folder</button>
    <button className="btn small" disabled title="next: S3, Azure Blob, GCS">+ S3 / Blob / GCS</button></>}>
    {!st.connections.length ? <div className="empty">none yet</div> :
      <table className="dt"><tbody>{st.connections.map((c) => <tr key={c.name}><td className="mono b"><SetupChoice name={c.name} selected={selected} onSelect={onSelect} /></td><td>{c.type === "local" ? "local folder" : "Snowflake"}</td>
        <td className="mono muted"><div className="ell">{c.type === "local" ? c.path : `${c.account} · ${c.user} · ${c.role} · ${c.warehouse}`}</div></td>
        <td className={`nw ${test[c.name]?.startsWith("✕") ? "r" : test[c.name]?.startsWith("✓") ? "g" : "dim"}`} style={{ maxWidth: 420, whiteSpace: "normal", fontSize: 12 }}>{test[c.name] || ""}</td>
        <td className="nw r-acts"><button className="btn small" disabled={!env && c.type !== "local"} title={env ? `test it (environment ${env})` : "build an environment first"} onClick={() => run(c.name)}>Test</button>
          <button className="btn small" onClick={() => edit(c.type, c)}>Edit</button>
          <button className="jdel" title="delete it" onClick={() => api.deidConnDelete(c.name).then(close).catch((e) => toast(e.message, "err"))}>✕</button></td></tr>)}</tbody></table>}
  </Sec>;
}

function Maps({ st, open, close, selected, onSelect }: SecP) {
  const { toast } = useApp();
  const [chk, setChk] = useState<{ name: string; r: any } | null>(null);
  const snow = st.connections.find((c) => c.type === "snowflake")?.name || "", env = st.envs[0]?.name || "";
  const add = () => {
    let f: Record<string, string> = { name: "", database: "", schema: "", how: "upload", text: "", file: "", path: "", url: "" };
    const Body = () => { const [g, setG] = useState(f); const set = (k: string, v: string) => { f = { ...f, [k]: v }; setG(f); };
      return <><div className="form">
        <div className="field"><label>name</label><TextIn value={g.name} placeholder="e.g. cerner_deid_map" onChange={(v) => set("name", v)} /></div>
        <div className="field"><label>database</label><TextIn value={g.database} placeholder="e.g. RAW_STG" onChange={(v) => set("database", v)} /></div>
        <div className="field"><label>schema</label><TextIn value={g.schema} placeholder="e.g. CERNER" onChange={(v) => set("schema", v)} /></div></div>
        <div className="seg mt">{[["upload", "upload"], ["path", "a path here"], ["url", "a link"]].map(([k, l]) => <a key={k} className={g.how === k ? "on" : ""} onClick={() => set("how", k)}>{l}</a>)}</div>
        <div className="mt">{g.how === "upload" ? <><input className="in" type="file" accept=".json,application/json" onChange={(e) => { const x = e.target.files?.[0]; if (x) x.text().then((t) => { set("text", t); set("file", x.name); if (!f.name) set("name", x.name.replace(/\.json$/i, "")); }); }} />
          {g.file && <div className="help">{g.file} · {(g.text.length / 1024).toFixed(0)} KB</div>}</>
          : g.how === "path" ? <TextIn value={g.path} placeholder="/home/…/approved.json" onChange={(v) => set("path", v)} /> : <TextIn value={g.url} placeholder="https://…/approved.json" onChange={(v) => set("url", v)} />}</div>
        <div className="note mt">{"{TABLE: {COLUMN: action}}"} · "" keeps a column · "free_text": the NLP pipeline · any other value: a StructuredDeidentification entity (id, date, timestamp, name …). The same name again replaces it.</div></>; };
    open(<Modal title="Add a mapping" onClose={close} actions={<><button className="btn" onClick={close}>Cancel</button>
      <button className="btn primary" onClick={() => api.deidMapSave({ name: f.name, database: f.database, schema: f.schema, ...(f.how === "upload" ? { text: f.text, source: f.file } : f.how === "path" ? { path: f.path } : { url: f.url }) })
        .then((m) => { toast(`saved ${m.name}: ${m.summary.tables} tables, ${m.summary.columns} columns`, "ok"); close(); }).catch((e) => toast(e.message, "err"))}>Save</button></>}><Body /></Modal>);
  };
  const check = (n: string) => { setChk({ name: n, r: null }); api.deidMapCheck(n, snow, env).then((r) => setChk({ name: n, r })).catch((e) => { setChk(null); toast(e.message, "err"); }); };
  return <Sec title="Mappings" meta="which column gets which treatment" add={<button className="btn small" onClick={add}>+ Add</button>}>
    {!st.mappings.length ? <div className="empty">none yet</div> :
      <table className="dt"><tbody>{st.mappings.map((m) => <tr key={m.name}><td className="mono b"><SetupChoice name={m.name} selected={selected} onSelect={onSelect} /></td><td className="mono">{m.database}.{m.schema}</td>
        <td className="nw">{m.tables} tables · {m.columns} columns{m.free_text_tables.length ? ` · ${m.free_text_tables.length} with free text` : ""}</td>
        <td><div className="ell" style={{ maxWidth: 340 }} title={Object.entries(m.actions).map(([a, n]) => `${a || "keep"} ${n}`).join(" · ")}>{Object.entries(m.actions).sort((a, b) => b[1] - a[1]).map(([a, n]) => `${a || "keep"} ${n}`).join(" · ")}</div>
          {Object.keys(m.unknown).length > 0 && <div className="r" style={{ fontSize: 11.5 }} title={Object.entries(m.unknown).map(([action, cols]) => `${action}: ${cols.join(", ")}`).join("\n")}>Unsupported mapping actions: {Object.keys(m.unknown).join(", ")}</div>}</td>
        <td className="nw r-acts"><button className="btn small" onClick={() => api.deidMap(m.name).then((v) => open(<MapView m={v} onClose={close} />)).catch((e) => toast(e.message, "err"))}>View</button>
          <button className="btn small" disabled={!snow || !env} title={snow && env ? `against Snowflake (${snow})` : "a Snowflake connection and an environment are needed"} onClick={() => check(m.name)}>Check</button>
          <button className="jdel" title="delete it" onClick={() => api.deidMapDelete(m.name).then(close).catch((e) => toast(e.message, "err"))}>✕</button></td></tr>)}</tbody></table>}
    {chk && <Modal wide title={`${chk.name} against Snowflake`} onClose={() => setChk(null)}>
      {!chk.r ? <p className="dim">asking Snowflake…</p> : <>
        <table><thead><tr><th>table</th><th>in Snowflake</th><th>columns</th><th>not in the map (stops the table)</th><th>not in Snowflake</th></tr></thead>
          <tbody>{chk.r.tables.map((t: any) => <tr key={t.table}><td className="mono">{t.table}</td><td>{t.in_snowflake ? <span className="g">✓</span> : <span className="r">✕</span>}</td><td className="mono">{t.columns}</td>
            <td className={t.unmapped.length ? "r mono" : "dim"} title={t.unmapped.join(", ")}>{t.unmapped.length ? `${t.unmapped.length}: ${t.unmapped.slice(0, 4).join(", ")}${t.unmapped.length > 4 ? " …" : ""}` : "—"}</td>
            <td className={t.not_in_snowflake.length ? "y mono" : "dim"} title={t.not_in_snowflake.join(", ")}>{t.not_in_snowflake.length || "—"}</td></tr>)}</tbody></table>
        {chk.r.only_in_snowflake.length > 0 && <div className="note mt">{chk.r.only_in_snowflake.length} table(s) in Snowflake have no map: {chk.r.only_in_snowflake.slice(0, 12).join(", ")}{chk.r.only_in_snowflake.length > 12 ? " …" : ""}</div>}</>}
    </Modal>}
  </Sec>;
}

function MapView({ m, onClose }: { m: DeidMapping; onClose: () => void }) {
  const [q, setQ] = useState(""), [open, setOpen] = useState<string | null>(null);
  const tables = Object.entries(m.tables).filter(([t, cols]) => !q || t.toLowerCase().includes(q.toLowerCase()) || Object.keys(cols).some((c) => c.toLowerCase().includes(q.toLowerCase())));
  return (
    <Modal huge title={`${m.name} · ${m.database}.${m.schema}`} onClose={onClose}>
      <div className="row" style={{ gap: 10, alignItems: "center", marginBottom: 8 }}><input className="in" style={{ width: 260 }} placeholder="find a table or column…" value={q} onChange={(e) => setQ(e.target.value)} />
        <span className="note">{m.summary.tables} tables · {m.summary.columns} columns</span></div>
      <div style={{ maxHeight: "65vh", overflow: "auto" }}>
        <table><thead><tr><th>table</th><th>columns</th><th>de-identified</th><th>free text</th><th>kept</th></tr></thead>
          <tbody>{tables.map(([t, cols]) => { const v = Object.values(cols); return [
            <tr key={t} className="click" onClick={() => setOpen(open === t ? null : t)}><td className="mono">{open === t ? "▾" : "▸"} {t}</td><td className="mono">{v.length}</td>
              <td className="mono">{v.filter((a) => a && a !== "free_text").length}</td><td className={`mono ${v.includes("free_text") ? "y" : "dim"}`}>{v.filter((a) => a === "free_text").length}</td><td className="mono">{v.filter((a) => !a).length}</td></tr>,
            open === t && <tr key={t + "_"}><td colSpan={5}><div className="maptbl">{Object.entries(cols).map(([c, a]) => <div key={c}><span className="mono">{c}</span><b className={!a ? "dim" : a === "free_text" ? "y" : "g"}>{a || "keep"}</b></div>)}</div></td></tr>]; })}</tbody></table>
      </div>
    </Modal>
  );
}

function PipeModal({ how, close, onDone }: { how: "url" | "path"; close: () => void; onDone: (name: string) => void }) {
  const { toast } = useApp();
  const [name, setName] = useState(""), [v, setV] = useState("");
  return <Modal title={how === "url" ? "A pipeline from a link" : "A pipeline from a path on this machine"} onClose={close} actions={<><button className="btn" onClick={close}>Cancel</button>
    <button className="btn primary" onClick={() => api.libImport({ kind: "pipeline", name, source: how === "url" ? { type: "url", url: v } : { type: "path", path: v } }).then(() => onDone(name)).catch((e) => toast(e.message, "err"))}>Import</button></>}>
    <div className="form"><div className="field"><label>name</label><TextIn value={name} onChange={setName} /></div>
      <div className="field" style={{ gridColumn: "span 2" }}><label>{how === "url" ? "link (zip / tar.gz of the pipeline folder)" : "folder or zip on this machine"}</label><TextIn value={v} onChange={setV} /></div></div>
    <div className="note mt">A pipeline with a ModernBERT stage: its model must be on this machine too (Data & models → Relink after the import).</div></Modal>;
}

function Pipes({ open, close, pipes, selected, onSelect }: Pick<SecP, "open" | "close" | "selected" | "onSelect"> & { pipes: ReturnType<typeof useNlpPipelines> }) {
  const { toast, reloadCat, reloadJobs } = useApp();
  const [query, setQuery] = useState("");
  const shown = pipes.filter((pipe) => pipe.ref.toLowerCase().includes(query.trim().toLowerCase()));
  const add = (how: "url" | "path") => open(<PipeModal how={how} close={close} onDone={(n) => { toast(`importing ${n}`, "ok"); reloadJobs(); reloadCat(); close(); }} />);
  return <Sec title="NLP pipelines" meta="Select one for free-text columns" add={<>
    {pipes.length > 8 && <input className="in deid-pipe-filter" type="search" aria-label="Filter NLP pipelines" placeholder="Filter pipelines" value={query} onChange={(e) => setQuery(e.target.value)} />}
    <UploadButton kind="pipeline" small label="⬆ Upload zip" onDone={() => reloadCat()} />
    <button className="btn small" onClick={() => add("url")}>+ Link</button><button className="btn small" onClick={() => add("path")}>+ Path</button></>}>
    {!shown.length ? <div className="empty">{pipes.length ? "No matching pipelines" : "No saved pipelines"}</div> : <div className="chips" role="group" aria-label="NLP pipelines">
      {shown.map((a) => <button key={a.id} type="button" className="chip deid-pipeline-chip" aria-pressed={selected === a.ref}
        title={a.path ?? undefined} onClick={() => onSelect(a.ref)}>{a.ref}</button>)}
    </div>}
  </Sec>;
}

/** the shared run form: env, source, mapping (+ pipeline and options) */
function RunFields({ st, f, set, tables }: { st: DeidState; f: RunForm; set: (k: string, v: any) => void; tables?: boolean }) {
  const pipes = useNlpPipelines();
  const src = st.connections.find((c) => c.name === f.source);
  return <div className="form">
    <div className="field"><label>environment</label><Select value={f.env} options={st.envs.map((x) => x.name)} onChange={(v) => set("env", v)} /></div>
    <div className="field"><label>source</label><Select value={f.source} options={st.connections.map((c) => ({ value: c.name, label: `${c.name} (${c.type === "local" ? "folder" : "Snowflake"})` }))} onChange={(v) => set("source", v)} /></div>
    <div className="field"><label>mapping</label><Select value={f.mapping} options={st.mappings.map((x) => ({ value: x.name, label: `${x.name} · ${x.database}.${x.schema}` }))} onChange={(v) => { set("mapping", v); set("tables", []); }} /></div>
    <div className="field"><label>pipeline (free_text)</label><Select value={f.pipeline} options={[{ value: "", label: "— none —" }, ...pipes.map((a) => ({ value: a.ref, label: a.ref })),
      ...(f.pipeline && !pipes.some((a) => a.ref === f.pipeline) ? [{ value: f.pipeline, label: `${f.pipeline} (unavailable)` }] : [])]} onChange={(v) => set("pipeline", v)} /></div>
    {tables && <div className="field"><label>target folder (empty: data/deid/&lt;DB&gt;/&lt;SCHEMA&gt;)</label><TextIn value={f.target} placeholder="data/deid/…" onChange={(v) => set("target", v)} /></div>}
    {tables && src?.type === "snowflake" && <div className="field"><label>extract</label><Select value={f.extract} options={[{ value: "keep", label: "keep tables extracted before" }, { value: "fresh", label: "every table again" }, { value: "skip", label: "no: what is extracted" }]} onChange={(v) => set("extract", v)} /></div>}
  </div>;
}

function MoreSettings({ f, set, preview = false }: { f: RunForm; set: (k: string, v: any) => void; preview?: boolean }) {
  return <details className="deid-advanced mt"><summary>Advanced settings</summary>
    <div className="form mt">
      <div className="field"><label>seed (every de-identified column)</label><NumIn value={f.seed} onChange={(v) => set("seed", v)} /></div>
      <div className="field"><label>days (date shift)</label><NumIn value={f.days} onChange={(v) => set("days", v)} /></div>
      <div className="field"><label>seconds (timestamp shift)</label><NumIn value={f.seconds} onChange={(v) => set("seconds", v)} /></div>
      <div className="field"><label>fake values from</label><Select value={f.ref_source} options={["faker", "file", "both"]} onChange={(v) => set("ref_source", v)} /></div>
      <div className="field"><label>dates it can't read</label><Select value={f.unnormalized_date_mode} options={["skip", "obfuscate", "mask"]} onChange={(v) => set("unnormalized_date_mode", v)} /></div>
      {!preview && <div className="field"><label>free text output</label><Select value={f.text_col} options={TEXT_OUTPUTS} onChange={(v) => set("text_col", v)} /></div>}
      <div className="field"><label>{preview ? "export · files per batch" : "files per batch"} (0 = per file group)</label><NumIn value={f.files_per_batch} onChange={(v) => set("files_per_batch", v)} /></div>
      <div className="field"><label>{preview ? "export · extract method" : "extract method"}</label><Select value={f.extract_method} options={[{ value: "unload", label: "unload (COPY INTO + GET)" }, { value: "select", label: "select (stream rows, no stage)" }]} onChange={(v) => set("extract_method", v)} /></div>
      {!preview && <div className="field"><label className="evopt"><input type="checkbox" checked={f.blob_to_text} onChange={(e) => set("blob_to_text", e.target.checked)} />Convert RTF, XML, and HTML to text</label></div>}
    </div>
  </details>;
}

function useRunForm(st: DeidState) {
  const pipelineKey = "deidflow.nlpPipeline";
  const [f, setF] = useState<RunForm>(() => ({ ...DEF, env: "", source: "", mapping: "", pipeline: localStorage.getItem(pipelineKey) || "", tables: [] }));
  const set = (k: string, v: any) => {
    if (k === "pipeline") localStorage.setItem(pipelineKey, v);
    setF((x) => ({ ...x, [k]: v }));
  };
  return [{
    ...f,
    env: st.envs.some((env) => env.name === f.env) ? f.env : st.envs.find((env) => env.exists)?.name || st.envs[0]?.name || "",
    source: st.connections.some((source) => source.name === f.source) ? f.source : st.connections[0]?.name || "",
    mapping: st.mappings.some((mapping) => mapping.name === f.mapping) ? f.mapping : st.mappings[0]?.name || "",
  } as RunForm, set] as const;
}

function Bundle({ f, tables, what = "script", disabled = false }: { f: RunForm; tables: string[]; what?: "script" | "pipeline"; disabled?: boolean }) {
  const { toast, reloadJobs } = useApp();
  const [job, setJob] = useState<string | null>(null);
  const [j] = usePoll(() => (job ? api.job(job) : Promise.resolve(null as any)), job ? 2000 : 0, [job]);
  const key = JSON.stringify({ ...f, what, tables }), [made, setMade] = useState("");
  const go = () => api.deidBundle({ ...f, tables, what }).then((r) => { setJob(r.name); setMade(key); reloadJobs(); }).catch((e) => toast(e.message, "err"));
  const tip = what === "pipeline" ? "the pipeline (pipeline/ + bert_model/ for a ModernBERT stage): unzip it next to the script" :
    "a zip to run this anywhere: the script, your utils, config, mapping, licence, a notebook, setup / run / Dataproc scripts (the pipeline is a separate download)";
  if (what === "pipeline" && !f.pipeline) return null;
  const fresh = job && made === key;
  return <>{!fresh || (j && j.status !== "running" && j.status !== "done") ? <button className="btn small" disabled={disabled || !f.mapping || !f.source} title={tip} onClick={go}>⬇ {what === "pipeline" ? "Pipeline" : "Script"}</button>
    : j?.status === "done" ? <a className="btn small primary" title={tip} href={api.deidBundleUrl(job!)} download>⬇ {what === "pipeline" ? "pipeline.zip" : "script.zip"}{j.result ? ` · ${j.result.match(/(\d+ MB)/)?.[1] || ""}` : ""}</a>
      : <span className="note">packing…</span>}</>;
}

function Try({ st, f, set, pipes, open }: {
  st: DeidState; f: RunForm; set: (k: string, v: any) => void; pipes: ReturnType<typeof useNlpPipelines>;
  open: (modal: React.ReactNode) => void;
}) {
  const { toast, reloadJobs } = useApp();
  const [tableByMapping, setTableByMapping] = useState<Record<string, string>>({});
  const [rows, setRows] = useState("10");
  const [job, setJob] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [loadedMap, , mapError] = usePoll(() => f.mapping ? api.deidMap(f.mapping) : Promise.resolve(null), 0, [f.mapping, st.mappings]);
  const [j, , jobError] = usePoll(() => job ? api.job(job) : Promise.resolve(null), job ? 2500 : 0, [job]);
  const m = loadedMap?.name === f.mapping ? loadedMap : null;
  const tables = Object.keys(m?.tables ?? {});
  const table = tableByMapping[f.mapping];
  const t = tables.includes(table) ? table : tables[0] || "";
  const freeTextTables = new Set(m?.summary.free_text_tables);
  const freeText = freeTextTables.has(t);
  const selectedPipe = pipes.find((pipe) => pipe.ref === f.pipeline);
  const previewForm = { ...f, pipeline: freeText ? f.pipeline : "" };
  const readyEnv = st.envs.some((env) => env.name === f.env && env.exists);
  const limit = Number(rows);
  const validRows = Number.isInteger(limit) && limit >= 1 && limit <= 500;
  const status = starting || (job && j?.name !== job && !jobError) || j?.status === "running";
  const issue = !readyEnv ? "Choose a ready environment." : !f.source ? "Add a source connection." : !f.mapping ? "Add a column mapping."
    : !t ? (mapError ? "The mapping could not be loaded." : m ? "The mapping has no tables." : "Loading tables…")
      : freeText && !selectedPipe ? "Choose an NLP pipeline for this table." : !validRows ? "Enter a row count from 1 to 500." : "";
  const unknown = Object.keys(st.mappings.find((mapping) => mapping.name === f.mapping)?.unknown ?? {});
  const showWarnings = () => {
    if (!m) return;
    const affected = Object.entries(m.tables).flatMap(([name, cols]) =>
      Object.entries(cols).filter(([, action]) => unknown.includes(action)).map(([column, action]) => ({ name, column, action })));
    affected.sort((a, b) => Number(b.name === t) - Number(a.name === t));
    open(<Modal wide title={`Unsupported actions in ${m.name}`} onClose={() => open(null)}>
      <div className="deid-preview-scroll">
        <table><thead><tr><th>Table</th><th>Column</th><th>Mapping action</th></tr></thead>
          <tbody>{affected.map(({ name, column, action }) => <tr key={JSON.stringify([name, column])}><td>{name}</td><td>{column}</td><td className="r">{action}</td></tr>)}</tbody>
        </table>
      </div>
    </Modal>);
  };
  const go = () => {
    setStarting(true);
    api.deidTry({ ...previewForm, table: t, rows: limit }).then((r) => { setJob(r.name); reloadJobs(); })
      .catch((e) => toast(e.message, "err")).finally(() => setStarting(false));
  };
  const jobLink = job && <a className="link" href={`#/jobs/${encodeURIComponent(job)}`}>View job log</a>;
  return <>
    <Sec title="Try it" meta="Compare original and de-identified values" add={<div className="deid-actions">
      {t && <Bundle f={previewForm} tables={[t]} disabled={freeText && !selectedPipe} />}{t && selectedPipe && freeText && <Bundle f={previewForm} tables={[t]} what="pipeline" />}
    </div>}>
      <div className="body deid-preview-form">
        <div className="deid-preview-fields">
          <div className="field"><label htmlFor="deid-environment">Environment</label><Select id="deid-environment" value={f.env}
            options={st.envs.map((env) => ({ value: env.name, label: `${env.name}${env.exists ? "" : " (unavailable)"}` }))} onChange={(v) => set("env", v)} /></div>
          <div className="field"><label htmlFor="deid-source">Source</label><Select id="deid-source" value={f.source} options={st.connections.map((c) => c.name)} onChange={(v) => set("source", v)} /></div>
          <div className="field"><label htmlFor="deid-mapping">Mapping</label><Select id="deid-mapping" value={f.mapping}
            options={st.mappings.map((x) => ({ value: x.name, label: `${x.name} · ${x.database}.${x.schema}` }))} onChange={(v) => set("mapping", v)} /></div>
          <div className="field"><label htmlFor="deid-table">Table</label><Select id="deid-table" value={t}
            options={tables.length ? tables.map((name) => ({ value: name, label: freeTextTables.has(name) ? `${name} · free text` : name })) : [{ value: "", label: "Choose a mapping" }]}
            onChange={(name) => setTableByMapping((current) => ({ ...current, [f.mapping]: name }))} /></div>
        </div>
        {unknown.length > 0 && <div className="deid-mapping-warning">
          <span>Unsupported mapping actions: {unknown.join(", ")}</span>
          <button type="button" className="btn small" onClick={showWarnings} disabled={!m}>View affected columns</button>
        </div>}
        <div className="deid-preview-controls">
          {freeText && <>
            <div className="field deid-preview-pipeline"><label htmlFor="deid-pipeline">NLP pipeline</label><Select id="deid-pipeline" value={f.pipeline}
              options={[{ value: "", label: pipes.length ? "Choose a pipeline" : "Import a pipeline above" }, ...pipes.map((pipe) => pipe.ref),
                ...(f.pipeline && !selectedPipe ? [{ value: f.pipeline, label: `${f.pipeline} (unavailable)` }] : [])]}
              onChange={(name) => set("pipeline", name)} /></div>
            <div className="field"><label htmlFor="deid-text-output">Free-text output</label><Select id="deid-text-output" value={f.text_col} options={TEXT_OUTPUTS} onChange={(v) => set("text_col", v)} /></div>
          </>}
          <div className="field deid-preview-rows"><label htmlFor="deid-rows">Rows</label><input id="deid-rows" className="in" type="number" min={1} max={500} value={rows} onChange={(e) => setRows(e.target.value)} /></div>
          <button className="btn primary" disabled={Boolean(issue || status)} onClick={go}>{status ? "Running preview…" : validRows ? `Preview ${limit} ${limit === 1 ? "row" : "rows"}` : "Preview"}</button>
          {freeText && <label className="deid-convert"><input type="checkbox" checked={f.blob_to_text} onChange={(e) => set("blob_to_text", e.target.checked)} />Convert RTF, XML, and HTML to text</label>}
          {t && !freeText && <span className="note">No NLP pipeline needed</span>}
        </div>
        {issue && <div className="note" role="status">{issue}</div>}
        <MoreSettings f={f} set={set} preview />
        {mapError && <div className="errbox">{mapError}</div>}
      </div>
    </Sec>
    {job && (status || j?.status === "failed" || j?.status === "stopped" || jobError) && <div className={j?.error || jobError ? "errbox" : "note"} role="status">
      {jobError || j?.error || (j?.status === "stopped" ? "Preview stopped." : j?.progress?.text || "Starting preview…")} · {jobLink}
    </div>}
    {job && j?.status === "done" && <DeidPreviewResult job={job} jobLink={jobLink} />}
  </>;
}

// ================================================================ page 2: runs
export function DeidRunsPage() {
  const [st] = useDeid();
  if (!st) return <div className="scroll"><div className="empty">loading…</div></div>;
  return <div className="scroll"><div className="head"><h1>De-identification runs</h1><span className="sub">pick tables, run them; start more while others run</span></div><Runs st={st} /></div>;
}

function ColumnMatch({ stats }: { stats?: DeidTableInfo["tables"][string] }) {
  if (!stats?.source_only || !stats.mapping_only) return <span className="dim">—</span>;
  const { source_only, mapping_only } = stats;
  if (!source_only.length && !mapping_only.length) return <span className="g">Match</span>;
  return <details className="column-diff" onClick={(e) => e.stopPropagation()}>
    <summary className="y">Mismatch</summary>
    {source_only.length > 0 && <div>Only in source<div className="mono">{source_only.join(", ")}</div></div>}
    {mapping_only.length > 0 && <div>Only in mapping<div className="mono">{mapping_only.join(", ")}</div></div>}
  </details>;
}

function tableSize(bytes?: number | null) {
  if (bytes == null) return "—";
  if (bytes > 0 && bytes < 10000) return "<0.01 MB";
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${(bytes / 1e6).toFixed(2)} MB`;
}

function Runs({ st }: { st: DeidState }) {
  const { toast, reloadJobs } = useApp();
  const [f, set] = useRunForm(st);
  const [mapping] = usePoll(() => f.mapping ? api.deidMap(f.mapping) : Promise.resolve(null), 0, [f.mapping]);
  const m = mapping?.name === f.mapping ? mapping : null;
  const [snapshot, setSnapshot] = useState<{ key: string; info: DeidTableInfo } | null>(null);
  const [loadingInfo, setLoadingInfo] = useState(false);
  const infoKey = JSON.stringify([f.env, f.source, f.mapping, m?.saved]);
  const info = snapshot?.key === infoKey ? snapshot.info : null;
  const updateInfo = async () => {
    setLoadingInfo(true);
    try {
      const result = await api.deidTableInfo(f.mapping, f.source, f.env);
      setSnapshot({ key: infoKey, info: result });
    } catch (e: any) {
      toast(e.message, "err");
    } finally {
      setLoadingInfo(false);
    }
  };
  const [jobs, reloadRuns] = usePoll(() => api.jobs("deid_run"), 4000);
  const [q, setQ] = useState(""), [sel, setSel] = useState<string | null>(null);
  const runs = (jobs || []).filter((j) => !j.params?.preview);
  const tables = m ? Object.keys(m.tables) : [];
  const available = info && tables.filter((t) => info.tables[t] && !info.tables[t].error).length;
  const last = useMemo(() => {                                          // each table's newest run of this mapping
    const o: Record<string, Job> = {};
    for (const j of runs) if (j.params?.mapping === f.mapping) for (const t of (j.params?.tables?.length ? j.params.tables : tables)) if (!o[t]) o[t] = j;
    return o;
  }, [runs, f.mapping, tables.join()]);
  const picked: string[] = f.tables;
  const shown = tables.filter((t) => !q || t.toLowerCase().includes(q.toLowerCase()));
  const visible = new Set(shown);
  const selectedCount = picked.filter((t) => visible.has(t)).length;
  const allShown = shown.length > 0 && selectedCount === shown.length;
  const toggleShown = () => set("tables", allShown
    ? picked.filter((t) => !visible.has(t))
    : [...new Set([...picked, ...shown])]);
  const go = () => api.deidRun({ ...f, tables: picked }).then((r) => { toast(`started ${r.name} · ${picked.length} table(s)`, "ok"); set("tables", []); reloadJobs(); reloadRuns(); setSel(r.name); }).catch((e) => toast(e.message, "err"));
  const ready = f.env && f.source && f.mapping && picked.length;
  return <>
    <div className="card">
      <header><span className="t">New run</span><span className="m">{m ? `${m.database}.${m.schema} · ${picked.length} of ${tables.length} table(s) picked` : "choose a mapping"}</span><span className="spacer" />
        <Bundle f={f} tables={picked} /><Bundle f={f} tables={picked} what="pipeline" />
        <button className="btn primary" disabled={!ready} title={ready ? "" : "pick tables (and an environment, a source, a mapping)"} onClick={go}>▶ Run {picked.length || ""} table{picked.length === 1 ? "" : "s"}</button></header>
      <div className="body">
        <RunFields st={st} f={f} set={set} tables />
        <MoreSettings f={f} set={set} />
        {m && <div className="mt">
          <div className="row" style={{ gap: 10, alignItems: "center" }}><b style={{ fontSize: 12.5 }}>tables</b>
            <input className="in" style={{ width: 220 }} placeholder="find…" value={q} onChange={(e) => setQ(e.target.value)} />
            <span className="spacer" />
            {info && <span className="dim">Updated {fmtTime(info.updated)} · {available} of {tables.length} tables found</span>}
            <button className="btn" disabled={loadingInfo || !f.source || !st.envs.some((x) => x.name === f.env && x.exists)}
              title="Read metadata for all mapped tables from the selected source and environment" onClick={updateInfo}>
              {loadingInfo ? "Updating…" : "Update table info"}
            </button></div>
          <div style={{ maxHeight: 380, overflow: "auto" }} className="mt">
            <table className="dt run-tables"><thead><tr>
              <th><label title="Select or clear all visible tables">
                <input type="checkbox" disabled={!shown.length} checked={allShown} onChange={toggleShown}
                  ref={(el) => { if (el) el.indeterminate = selectedCount > 0 && !allShown; }} />
                Select all
              </label></th>
              <th>table</th><th>mapped cols</th><th>source cols</th><th>column names</th><th>rows</th>
              <th title="Snowflake metadata bytes or total local Parquet file size">size</th><th>de-identified</th><th>free text</th><th>last run</th></tr></thead>
              <tbody>{shown.map((t) => { const v = Object.values(m.tables[t] as Record<string, string>), on = picked.includes(t), l = last[t];
                const stats = info?.tables[t];
                const mismatch = stats?.columns != null && stats.columns !== v.length;
                return <tr key={t} className={`click ${on ? "sel" : ""}`} onClick={() => set("tables", on ? picked.filter((x) => x !== t) : [...picked, t])}>
                  <td><input type="checkbox" aria-label={`Select ${t}`} readOnly checked={on} /></td><td className="mono">{t}</td><td className="mono">{v.length}</td>
                  <td className={mismatch ? "mono y" : "mono"} title={mismatch ? "Source and mapping column counts differ" : stats?.error}>
                    {info && !stats ? "Unavailable" : stats?.error ? "Read error" : stats?.columns ?? "—"}</td>
                  <td><ColumnMatch stats={stats} /></td>
                  <td className="mono">{stats?.rows?.toLocaleString() ?? "—"}</td>
                  <td className="mono nw" title={stats?.bytes == null ? undefined : `${stats.bytes.toLocaleString()} bytes`}>{tableSize(stats?.bytes)}</td>
                  <td className="mono">{v.filter((a) => a && a !== "free_text").length}</td>
                  <td className={`mono ${v.includes("free_text") ? "y" : "dim"}`}>{v.filter((a) => a === "free_text").length || "—"}</td>
                  <td className="nw">{l ? <span className={l.status === "done" ? "g" : l.status === "running" ? "y" : l.status === "failed" ? "r" : "dim"} onClick={(e) => { e.stopPropagation(); setSel(l.name); }}>{l.status} · {fmtTime(l.started)}</span> : <span className="dim">—</span>}</td></tr>; })}</tbody></table>
          </div></div>}
      </div>
    </div>
    <div className="card mt"><header><span className="t">Runs</span><span className="m">{runs.length} · each one its own job, several at once</span></header>
      <JobsTable jobs={jobs ? runs : null} sel={sel} onPick={setSel} onGone={() => reloadRuns()} onChange={reloadRuns} empty="none yet" /></div>
    {sel && <div className="mt"><JobDetail key={sel} name={sel} onGone={() => setSel(null)} /></div>}
  </>;
}
