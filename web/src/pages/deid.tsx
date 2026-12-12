import { useMemo, useState } from "react";
import { api, type DeidMapping, type DeidState } from "../api";
import { JobDetail, JobsTable } from "../components/jobs";
import { Modal, NumIn, Select, TextIn, useApp } from "../components/ui";
import { fmtTime, usePoll } from "../util";

type Tab = "envs" | "conns" | "maps" | "runs";
const TABS: [Tab, string][] = [["envs", "Environments"], ["conns", "Connections"], ["maps", "Mappings"], ["runs", "Runs"]];

/** structured + free-text de-identification of Snowflake tables: environments, connections, mappings, runs */
export function DeidPage() {
  const [tab, setTab0] = useState<Tab>(() => (localStorage.getItem("deidflow.deidTab") as Tab) || "envs");
  const setTab = (t: Tab) => { setTab0(t); localStorage.setItem("deidflow.deidTab", t); };
  const [st, reload] = usePoll(() => api.deid(), 0);
  return (
    <div className="scroll">
      <div className="head"><h1>De-identification</h1><span className="sub">structured columns + free text, Snowflake → parquet · each run in its own environment</span></div>
      <div className="seg pages" style={{ marginBottom: 12 }}>{TABS.map(([k, l]) => <a key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{l}
        {k === "envs" && st ? <span className="dim"> {st.envs.length}</span> : k === "conns" && st ? <span className="dim"> {st.connections.length}</span> : k === "maps" && st ? <span className="dim"> {st.mappings.length}</span> : null}</a>)}</div>
      {!st ? <div className="empty">loading…</div> : tab === "envs" ? <Envs st={st} reload={reload} /> : tab === "conns" ? <Conns st={st} reload={reload} /> : tab === "maps" ? <Maps st={st} reload={reload} /> : <Runs st={st} />}
    </div>
  );
}

function JobsOf({ step, title }: { step: string; title: string }) {
  const [jobs, reload] = usePoll(() => api.jobs(step), 3000, [step]);
  const [sel, setSel] = useState<string | null>(null);
  const [gone, setGone] = useState<string[]>([]);
  const list = (jobs || []).filter((j) => !gone.includes(j.name));
  const pick = sel && list.some((j) => j.name === sel) ? sel : list[0]?.name;
  const onGone = (n: string[]) => { setGone((g) => [...g, ...n]); setSel(null); reload(); };
  return <>
    <div className="card mt"><header><span className="t">{title}</span><span className="m">{list.length}</span></header>
      <JobsTable jobs={jobs ? list : null} sel={pick} onPick={setSel} onGone={onGone} onChange={reload} empty="none yet" /></div>
    {pick && <div className="mt"><JobDetail key={pick} name={pick} onGone={onGone} /></div>}
  </>;
}

// ---------------------------------------------------------------- environments
function Envs({ st, reload }: { st: DeidState; reload: () => void }) {
  const { toast, reloadJobs } = useApp();
  const [f, setF] = useState({ name: "deid", method: "auto", ca_bundle: st.ca.ca_bundle, truststore: st.ca.truststore, rebuild: false });
  const [del, setDel] = useState<string | null>(null);
  const build = () => api.deidEnvBuild(f).then((j) => { toast(`building ${f.name} · job ${j.name}`, "ok"); reloadJobs(); }).catch((e) => toast(e.message, "err"));
  return <>
    <div className="card">
      <header><span className="t">Environments</span><span className="m">each run uses one: its own Python 3.10, Java 11 and the licence's Spark NLP</span></header>
      {!st.envs.length ? <div className="empty">none yet: build one below (5–10 minutes)</div> :
        <table><thead><tr><th>name</th><th>how</th><th>Spark NLP for Healthcare</th><th>Python</th><th>Java</th><th>built</th><th></th></tr></thead>
          <tbody>{st.envs.map((x) => <tr key={x.name}><td className="mono">{x.name}</td><td>{x.method}</td><td className="mono">{x.jsl_version} · nlp {x.public_version}</td>
            <td className="mono muted"><div className="ell" title={x.python}>{x.python}</div></td><td className="mono muted"><div className="ell" title={x.java_home}>{x.java_home}</div></td>
            <td className="mono nw">{fmtTime(x.built)}</td><td className="nw">{x.exists ? <span className="g">ready</span> : <span className="r">missing</span>}{" "}
              <button className="btn small danger" onClick={() => setDel(x.name)}>Delete</button></td></tr>)}</tbody></table>}
    </div>
    <div className="card mt">
      <header><span className="t">Build an environment</span><span className="spacer" /><button className="btn primary" onClick={build}>▶ Build</button></header>
      <div className="body"><div className="form">
        <div className="field"><label>name</label><TextIn value={f.name} onChange={(v) => setF({ ...f, name: v })} /></div>
        <div className="field"><label>how</label><Select value={f.method} options={[{ value: "auto", label: "auto (conda if found)" }, { value: "conda", label: "conda (brings Java 11)" }, { value: "venv", label: "venv (the machine's Java)" }]} onChange={(v) => setF({ ...f, method: v })} /></div>
        <div className="field"><label>CA bundle (pip, conda)</label><TextIn value={f.ca_bundle} placeholder="none" onChange={(v) => setF({ ...f, ca_bundle: v })} /></div>
        <div className="field"><label>Java truststore</label><TextIn value={f.truststore} placeholder="none" onChange={(v) => setF({ ...f, truststore: v })} /></div>
        <div className="field"><label>&nbsp;</label><label className="evopt"><input type="checkbox" checked={f.rebuild} onChange={(e) => setF({ ...f, rebuild: e.target.checked })} />build it again (replace it)</label></div>
      </div>
        <div className="note mt">Installs: Python 3.10 (+ Java 11 with conda), torch (CPU), the app's tested packages, the Snowflake connector, the text tools, and spark-nlp / spark-nlp-jsl in the versions of the app's licence (Config page); then starts Spark once to check. The CA files: behind a company proxy that inspects HTTPS (pre-filled with this machine's own files; empty them if not needed).</div></div>
    </div>
    <JobsOf step="deid_env" title="Builds" />
    {del && <Modal title={`Delete the environment ${del}?`} onClose={() => setDel(null)} actions={<><button className="btn" onClick={() => setDel(null)}>Cancel</button>
      <button className="btn dangerfill" onClick={() => api.deidEnvDelete(del).then(() => { toast(`deleted ${del}`); setDel(null); reload(); }).catch((e) => toast(e.message, "err"))}>Delete</button></>}>
      Its folder (Python, Java, libraries) is deleted. Runs made with it, and their data, stay.</Modal>}
  </>;
}

// ---------------------------------------------------------------- connections
function Conns({ st, reload }: { st: DeidState; reload: () => void }) {
  const { toast } = useApp();
  const blank = { name: "", account: "", user: "", token: "", role: "", warehouse: "" };
  const [f, setF] = useState<Record<string, string>>(blank);
  const [env, setEnv] = useState(st.envs[0]?.name || "");
  const [test, setTest] = useState<Record<string, string>>({});
  const save = () => api.deidConnSave(f).then((c) => { toast(`saved ${c.name}`, "ok"); setF(blank); reload(); }).catch((e) => toast(e.message, "err"));
  const run = (n: string) => { setTest({ ...test, [n]: "connecting…" }); api.deidConnTest(n, env).then((r) => setTest((t) => ({ ...t, [n]: `✓ ${r.user} · role ${r.role} · warehouse ${r.warehouse} · ${r.databases.length} databases` })))
    .catch((e) => setTest((t) => ({ ...t, [n]: `✕ ${e.message}` }))); };
  return <>
    <div className="card">
      <header><span className="t">Snowflake connections</span><span className="m">tokens are kept in secrets/ and never shown again</span><span className="spacer" />
        {st.envs.length > 0 && <><span className="dim" style={{ fontSize: 12 }}>test with</span><div style={{ width: 150 }}><Select value={env} options={st.envs.map((x) => x.name)} onChange={setEnv} /></div></>}</header>
      {!st.connections.length ? <div className="empty">none yet</div> :
        <table><thead><tr><th>name</th><th>account</th><th>user</th><th>role</th><th>warehouse</th><th>token</th><th></th></tr></thead>
          <tbody>{st.connections.map((c) => <tr key={c.name}><td className="mono">{c.name}</td><td className="mono">{c.account}</td><td className="mono">{c.user}</td><td className="mono">{c.role}</td><td className="mono">{c.warehouse}</td>
            <td>{c.has_token ? <span className="g">saved</span> : <span className="r">none</span>}</td>
            <td className="nw"><button className="btn small" disabled={!env} title={env ? "connect with the environment's Snowflake connector" : "build an environment first"} onClick={() => run(c.name)}>Test</button>{" "}
              <button className="btn small" onClick={() => setF({ name: c.name, account: c.account, user: c.user, role: c.role, warehouse: c.warehouse, token: "" })}>Edit</button>{" "}
              <button className="btn small danger" onClick={() => api.deidConnDelete(c.name).then(reload).catch((e) => toast(e.message, "err"))}>Delete</button>
              {test[c.name] && <div className={`note ${test[c.name].startsWith("✕") ? "r" : test[c.name].startsWith("✓") ? "g" : ""}`} style={{ whiteSpace: "normal", maxWidth: 520 }}>{test[c.name]}</div>}</td></tr>)}</tbody></table>}
    </div>
    <div className="card mt">
      <header><span className="t">{st.connections.some((c) => c.name === f.name) ? `Edit ${f.name}` : "New connection"}</span><span className="spacer" /><button className="btn primary" onClick={save}>Save</button></header>
      <div className="body"><div className="form">
        {(["name", "account", "user", "role", "warehouse"] as const).map((k) => <div key={k} className="field"><label>{k}</label><TextIn value={f[k]} onChange={(v) => setF({ ...f, [k]: v })} /></div>)}
        <div className="field"><label>token (password)</label><input className="in" type="password" autoComplete="new-password" value={f.token} placeholder={st.connections.some((c) => c.name === f.name) ? "empty: keep the saved one" : ""} onChange={(e) => setF({ ...f, token: e.target.value })} /></div>
      </div></div>
    </div>
  </>;
}

// ---------------------------------------------------------------- mappings
function Maps({ st, reload }: { st: DeidState; reload: () => void }) {
  const { toast } = useApp();
  const [f, setF] = useState({ name: "", database: "", schema: "", path: "", text: "", file: "" });
  const [view, setView] = useState<DeidMapping | null>(null);
  const [chk, setChk] = useState<{ name: string; r: any } | null>(null);
  const [conn, setConn] = useState(st.connections[0]?.name || ""), [env, setEnv] = useState(st.envs[0]?.name || "");
  const save = () => api.deidMapSave({ name: f.name, database: f.database, schema: f.schema, ...(f.text ? { text: f.text, source: f.file } : { path: f.path }) })
    .then((m) => { toast(`saved ${m.name}: ${m.summary.tables} tables, ${m.summary.columns} columns`, "ok"); setF({ name: "", database: "", schema: "", path: "", text: "", file: "" }); reload(); }).catch((e) => toast(e.message, "err"));
  const check = (n: string) => { setChk({ name: n, r: null }); api.deidMapCheck(n, conn, env).then((r) => setChk({ name: n, r })).catch((e) => { setChk(null); toast(e.message, "err"); }); };
  return <>
    <div className="card">
      <header><span className="t">Mappings</span><span className="m">{"{TABLE: {COLUMN: action}}"} of one database.schema · "" keeps a column · free_text: the NLP pipeline · others: StructuredDeidentification</span><span className="spacer" />
        {st.connections.length > 0 && st.envs.length > 0 && <><span className="dim" style={{ fontSize: 12 }}>check with</span><div style={{ width: 130 }}><Select value={conn} options={st.connections.map((c) => c.name)} onChange={setConn} /></div>
          <div style={{ width: 120 }}><Select value={env} options={st.envs.map((x) => x.name)} onChange={setEnv} /></div></>}</header>
      {!st.mappings.length ? <div className="empty">none yet</div> :
        <table><thead><tr><th>name</th><th>database.schema</th><th>tables</th><th>columns</th><th>actions</th><th>free text</th><th>saved</th><th></th></tr></thead>
          <tbody>{st.mappings.map((m) => <tr key={m.name}><td className="mono">{m.name}</td><td className="mono">{m.database}.{m.schema}</td><td className="mono">{m.tables}</td><td className="mono">{m.columns}</td>
            <td><div className="ell" style={{ maxWidth: 380 }} title={Object.entries(m.actions).map(([a, n]) => `${a || "keep"} ${n}`).join(" · ")}>{Object.entries(m.actions).sort((a, b) => b[1] - a[1]).map(([a, n]) => `${a || "keep"} ${n}`).join(" · ")}</div>
              {Object.keys(m.unknown).length > 0 && <div className="r" style={{ fontSize: 11.5 }}>unknown action{Object.keys(m.unknown).length > 1 ? "s" : ""}: {Object.keys(m.unknown).join(", ")}</div>}</td>
            <td className="mono">{m.free_text_tables.length ? `${m.free_text_tables.length} table(s)` : "—"}</td><td className="mono nw">{fmtTime(m.saved)}</td>
            <td className="nw"><button className="btn small" onClick={() => api.deidMap(m.name).then(setView).catch((e) => toast(e.message, "err"))}>View</button>{" "}
              <button className="btn small" disabled={!conn || !env} title={conn && env ? "compare with Snowflake's columns" : "a connection and an environment are needed"} onClick={() => check(m.name)}>Check</button>{" "}
              <button className="btn small danger" onClick={() => api.deidMapDelete(m.name).then(reload).catch((e) => toast(e.message, "err"))}>Delete</button></td></tr>)}</tbody></table>}
    </div>
    <div className="card mt">
      <header><span className="t">Add a mapping</span><span className="spacer" /><button className="btn primary" onClick={save}>Save</button></header>
      <div className="body"><div className="form">
        <div className="field"><label>name</label><TextIn value={f.name} placeholder="e.g. EDW_STG_CLINICAL" onChange={(v) => setF({ ...f, name: v })} /></div>
        <div className="field"><label>database</label><TextIn value={f.database} placeholder="EDW_STG" onChange={(v) => setF({ ...f, database: v })} /></div>
        <div className="field"><label>schema</label><TextIn value={f.schema} placeholder="CLINICAL" onChange={(v) => setF({ ...f, schema: v })} /></div>
        <div className="field"><label>upload the JSON</label><input className="in" type="file" accept=".json,application/json" onChange={(e) => { const x = e.target.files?.[0]; if (x) x.text().then((t) => setF((g) => ({ ...g, text: t, file: x.name, name: g.name || x.name.replace(/\.json$/i, "") }))); }} />
          {f.file && <div className="help">{f.file} · {(f.text.length / 1024).toFixed(0)} KB</div>}</div>
        <div className="field"><label>or a path on this machine</label><TextIn value={f.path} placeholder="/home/…/approved.json" onChange={(v) => setF({ ...f, path: v, text: "", file: "" })} /></div>
      </div><div className="note mt">A table's columns must all be in its map: a column Snowflake has but the map doesn't stops that table's run. Saving again under the same name replaces the mapping.</div></div>
    </div>
    {view && <MapView m={view} onClose={() => setView(null)} />}
    {chk && <Modal wide title={`Check ${chk.name} against Snowflake`} onClose={() => setChk(null)}>
      {!chk.r ? <p className="dim">asking Snowflake…</p> : <>
        <table><thead><tr><th>table</th><th>in Snowflake</th><th>columns</th><th>not in the map</th><th>not in Snowflake</th></tr></thead>
          <tbody>{chk.r.tables.map((t: any) => <tr key={t.table}><td className="mono">{t.table}</td><td>{t.in_snowflake ? <span className="g">✓</span> : <span className="r">✕ not found</span>}</td><td className="mono">{t.columns}</td>
            <td className={t.unmapped.length ? "r mono" : "dim"} title={t.unmapped.join(", ")}>{t.unmapped.length ? `${t.unmapped.length}: ${t.unmapped.slice(0, 4).join(", ")}${t.unmapped.length > 4 ? " …" : ""}` : "—"}</td>
            <td className={t.not_in_snowflake.length ? "y mono" : "dim"} title={t.not_in_snowflake.join(", ")}>{t.not_in_snowflake.length || "—"}</td></tr>)}</tbody></table>
        {chk.r.only_in_snowflake.length > 0 && <div className="note mt">{chk.r.only_in_snowflake.length} table(s) in Snowflake have no map: {chk.r.only_in_snowflake.slice(0, 12).join(", ")}{chk.r.only_in_snowflake.length > 12 ? " …" : ""}</div>}
        <div className="note mt">red: a column the map doesn't have stops its table's run · yellow: mapped columns Snowflake doesn't have (ignored)</div></>}
    </Modal>}
  </>;
}

function MapView({ m, onClose }: { m: DeidMapping; onClose: () => void }) {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  const tables = Object.entries(m.tables).filter(([t, cols]) => !q || t.toLowerCase().includes(q.toLowerCase()) || Object.keys(cols).some((c) => c.toLowerCase().includes(q.toLowerCase())));
  return (
    <Modal huge title={`${m.name} · ${m.database}.${m.schema}`} onClose={onClose}>
      <div className="row" style={{ gap: 10, alignItems: "center", marginBottom: 8 }}><input className="in" style={{ width: 260 }} placeholder="find a table or column…" value={q} onChange={(e) => setQ(e.target.value)} />
        <span className="note">{m.summary.tables} tables · {m.summary.columns} columns · {Object.entries(m.summary.actions).sort((a, b) => b[1] - a[1]).map(([a, n]) => `${a || "keep"} ${n}`).join(" · ")}</span></div>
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

// ---------------------------------------------------------------- runs
function Runs({ st }: { st: DeidState }) {
  const { toast, reloadJobs, cat } = useApp();
  const [f, setF] = useState<Record<string, any>>({ env: st.envs[0]?.name || "", connection: st.connections[0]?.name || "", mapping: st.mappings[0]?.name || "", tables: [] as string[],
    extract: "keep", deidentify: true, files_per_batch: 0, seed: 10, days: 14, seconds: 1209600, ref_source: "faker", unnormalized_date_mode: "skip", pipeline: "", text_col: "obfuscated", blob_to_text: false });
  const [m] = usePoll(() => (f.mapping ? api.deidMap(f.mapping) : Promise.resolve(null as any)), 0, [f.mapping]);
  const [q, setQ] = useState("");
  const pipes = useMemo(() => (cat || []).filter((a) => (a.kind === "pipeline" || a.kind === "base_pipeline") && a.exists !== false), [cat]);
  const set = (k: string, v: any) => setF((x) => ({ ...x, [k]: v }));
  const tables = m ? Object.keys(m.tables) : [];
  const picked: string[] = f.tables.length ? f.tables : tables;
  const freeIn = m ? picked.filter((t) => Object.values(m.tables[t] || {}).includes("free_text")) : [];
  const start = () => {
    const p = pipes.find((a) => `${a.kind}:${a.ref}` === f.pipeline);
    api.deidRun({ ...f, pipeline: p ? { kind: p.kind === "base_pipeline" ? "base" : p.source === "app" ? "app" : "saved", name: p.ref } : null })
      .then((j) => { toast(`started ${j.name}`, "ok"); reloadJobs(); }).catch((e) => toast(e.message, "err"));
  };
  const ready = f.env && f.mapping && (f.extract === "skip" || f.connection);
  return <>
    <div className="card">
      <header><span className="t">New run</span><span className="m">{m ? `${m.database}.${m.schema} · ${picked.length} of ${tables.length} table(s)` : "choose a mapping"}</span><span className="spacer" />
        <button className="btn primary" disabled={!ready} title={ready ? "" : "an environment, a mapping and (to extract) a connection are needed"} onClick={start}>▶ Start</button></header>
      <div className="body">
        <div className="form">
          <div className="field"><label>environment</label><Select value={f.env} options={st.envs.map((x) => x.name)} onChange={(v) => set("env", v)} /></div>
          <div className="field"><label>mapping</label><Select value={f.mapping} options={st.mappings.map((x) => ({ value: x.name, label: `${x.name} (${x.database}.${x.schema})` }))} onChange={(v) => setF((x) => ({ ...x, mapping: v, tables: [] }))} /></div>
          <div className="field"><label>extract from Snowflake</label><Select value={f.extract} options={[{ value: "keep", label: "yes, keep tables extracted before" }, { value: "fresh", label: "yes, every table again" }, { value: "skip", label: "no: use what is extracted" }]} onChange={(v) => set("extract", v)} /></div>
          {f.extract !== "skip" && <div className="field"><label>Snowflake connection</label><Select value={f.connection} options={st.connections.map((c) => c.name)} onChange={(v) => set("connection", v)} /></div>}
          <div className="field"><label>&nbsp;</label><label className="evopt"><input type="checkbox" checked={f.deidentify} onChange={(e) => set("deidentify", e.target.checked)} />de-identify (else: extract only)</label></div>
        </div>
        {f.deidentify && <><div className="form mt">
          <div className="field"><label>files per batch (0 = one batch per file group)</label><NumIn value={f.files_per_batch} onChange={(v) => set("files_per_batch", v)} /></div>
          <div className="field"><label>seed (every de-identified column)</label><NumIn value={f.seed} onChange={(v) => set("seed", v)} /></div>
          <div className="field"><label>days (date shift)</label><NumIn value={f.days} onChange={(v) => set("days", v)} /></div>
          <div className="field"><label>seconds (timestamp shift)</label><NumIn value={f.seconds} onChange={(v) => set("seconds", v)} /></div>
          <div className="field"><label>fake values from</label><Select value={f.ref_source} options={["faker", "file", "both"]} onChange={(v) => set("ref_source", v)} /></div>
          <div className="field"><label>dates it can't read</label><Select value={f.unnormalized_date_mode} options={["skip", "obfuscate", "mask"]} onChange={(v) => set("unnormalized_date_mode", v)} /></div>
        </div>
          <div className="form mt">
            <div className="field"><label>pipeline for free_text columns{freeIn.length ? ` (${freeIn.length} table(s) have them)` : ""}</label><Select value={f.pipeline} options={[{ value: "", label: freeIn.length ? "— choose one —" : "— none needed —" }, ...pipes.map((a) => ({ value: `${a.kind}:${a.ref}`, label: `${a.ref}${a.kind === "base_pipeline" ? " (JSL)" : ""}` }))]} onChange={(v) => set("pipeline", v)} /></div>
            <div className="field"><label>its output column</label><Select value={f.text_col} options={[{ value: "obfuscated", label: "obfuscated (fake values)" }, { value: "masked", label: "masked (<LABEL>)" }]} onChange={(v) => set("text_col", v)} /></div>
            <div className="field"><label>&nbsp;</label><label className="evopt" title="RTF, XML or HTML blobs -> plain text first (text_utils.blob_to_text); a value starting with < is read as XML"><input type="checkbox" checked={f.blob_to_text} onChange={(e) => set("blob_to_text", e.target.checked)} />RTF / XML / HTML → text first</label></div>
          </div></>}
        {m && <div className="mt">
          <div className="row" style={{ gap: 10, alignItems: "center" }}><b style={{ fontSize: 12.5 }}>tables</b><span className="note">{f.tables.length ? `${f.tables.length} chosen` : "all of them"}</span>
            <input className="in" style={{ width: 200 }} placeholder="find…" value={q} onChange={(e) => setQ(e.target.value)} />
            <span className="link" onClick={() => set("tables", [])}>all</span></div>
          <div className="tblpick">{tables.filter((t) => !q || t.toLowerCase().includes(q.toLowerCase())).map((t) => { const on = f.tables.includes(t); const v = Object.values(m.tables[t]); return (
            <label key={t} className={on ? "on" : ""}><input type="checkbox" checked={on} onChange={() => set("tables", on ? f.tables.filter((x: string) => x !== t) : [...f.tables, t])} />
              <span className="mono">{t}</span><span className="dim">{v.length}{v.includes("free_text") ? " · text" : ""}</span></label>); })}</div></div>}
        <div className="note mt">Extracted to data/snowflake/{m?.database || "<DB>"}/{m?.schema || "<SCHEMA>"}/&lt;TABLE&gt;/ (COPY INTO your user stage, GET, row count checked, stage emptied) · de-identified to data/deid/…/&lt;TABLE&gt;.parquet/&lt;batch&gt;/ · a stopped run continues with the batches not done · free_text columns become &lt;COLUMN&gt;_DEID</div>
      </div>
    </div>
    <JobsOf step="deid_run" title="Runs" />
  </>;
}
