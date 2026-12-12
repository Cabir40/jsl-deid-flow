import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { api, type Config, type ConfigState } from "../api";
import { Modal, useApp } from "../components/ui";
import { fmtTime } from "../util";
import { Credentials } from "./library";

type Kind = "text" | "int" | "float" | "auto";              // auto = "auto" or a whole number
interface F { path: string[]; label: string; type: Kind; help?: string; eff?: (c: Config) => any; isPath?: boolean; ph?: string }

const SETTINGS: { title: string; note?: string; fields: F[] }[] = [
  { title: "Spark", note: "every Spark job: pre-annotation, teacher, CoNLL masking in audits", fields: [
    { path: ["spark", "driver_memory"], label: "driver memory", type: "text", ph: "auto", help: "auto = half of the RAM; or a share (80%) or a size (200G). Keep room for Spark's Python workers (ModernBERT): one per CPU", eff: (c) => c.spark["spark.driver.memory"] },
    { path: ["spark", "master"], label: "master", type: "text", ph: "local[*]", help: "local[*] = one task per CPU; local[4] = 4 at once (less RAM)", eff: (c) => c.spark["spark.master"] },
    { path: ["spark", "repartition"], label: "partitions per batch", type: "auto", ph: "auto", help: "pre-annotation; auto = 2 × CPUs", eff: (c) => c.repartition },
  ] },
  { title: "Threads", note: "0 / auto = the default named on each line", fields: [
    { path: ["threads", "onnx"], label: "onnx", type: "auto", ph: "auto", help: "zero-shot NER threads per call; auto = half the CPUs", eff: (c) => c.onnx_threads },
    { path: ["threads", "spark_python_workers"], label: "spark python workers", type: "int", ph: "1", help: "torch threads per Spark Python worker (ModernBERT stage): keep 1", eff: (c) => c.threads.spark_python_workers },
    { path: ["threads", "audit"], label: "audit", type: "int", ph: "0", help: "torch threads per guard-model process; 0 = min(8, CPUs)", eff: (c) => c.threads.audit },
    { path: ["threads", "audit_workers"], label: "audit workers", type: "int", ph: "0", help: "guard-model processes; 0 = from CPUs and free RAM", eff: (c) => c.threads.audit_workers },
    { path: ["threads", "train"], label: "train", type: "int", ph: "0", help: "torch threads for ModernBERT training; 0 = half the vCPUs", eff: (c) => c.threads.train },
  ] },
  { title: "Train / test split", note: "of a notes file (pre-annotation)", fields: [
    { path: ["data", "split", "test_size"], label: "test size", type: "float", ph: "0.25", help: "share of the notes in the test split" },
    { path: ["data", "split", "stratify"], label: "stratify by", type: "text", ph: "PATIENT_EMPI", help: "a column of the notes file; empty = random" },
    { path: ["data", "split", "random_state"], label: "random state", type: "int", ph: "42" },
  ] },
  { title: "Paths", note: "relative paths: under the app home (work_dir: under it too)", fields: [
    { path: ["work_dir"], label: "work_dir", type: "text", isPath: true, help: "base folder of the relative paths below" },
    { path: ["models_dir"], label: "models_dir", type: "text", isPath: true, help: "models: base_pipelines/ pipelines/ bert/ ner/ rule_based/ decision/" },
    { path: ["data_dir"], label: "data_dir", type: "text", isPath: true, help: "data: notes/ conll/ preannotation/" },
    { path: ["runs_dir"], label: "runs_dir", type: "text", isPath: true, help: "one folder per job" },
    { path: ["python"], label: "python", type: "text", isPath: true, help: "runs the jobs; empty = the app's own" },
    { path: ["license"], label: "license", type: "text", isPath: true, help: "Spark NLP for Healthcare licence JSON" },
    { path: ["models", "guard"], label: "guard model", type: "text", isPath: true, help: "PHI leak decision model (audit); empty = newest in the library" },
  ] },
];
const DEFAULTS: { title: string; fields: F[] }[] = [
  { title: "Prediction form", fields: [
    { path: ["defaults", "preannotation", "pipeline"], label: "pipeline", type: "text" },
    { path: ["defaults", "preannotation", "batch_size"], label: "batch size", type: "auto", ph: "auto", help: "notes per batch, each saved at once; auto = 2 × CPUs (a batch smaller than the CPUs leaves CPUs idle); 0 = no batches: every note at once (nothing is saved until all are done)" },
    { path: ["defaults", "preannotation", "sample_n"], label: "notes (0 = all)", type: "int" },
  ] },
  { title: "Audit form", fields: [
    { path: ["defaults", "audit", "size"], label: "window (chars)", type: "int" },
    { path: ["defaults", "audit", "overlap"], label: "overlap (chars)", type: "int" },
    { path: ["defaults", "audit", "threshold"], label: "threshold P(leak)", type: "float" },
    { path: ["defaults", "audit", "sample_n"], label: "notes per dataset (0 = all)", type: "int" },
  ] },
  { title: "Training form", fields: [
    { path: ["defaults", "train_bert", "base"], label: "base model", type: "text" },
    { path: ["defaults", "train_bert", "epochs"], label: "epochs", type: "float" },
    { path: ["defaults", "train_bert", "lr"], label: "learning rate", type: "float" },
    { path: ["defaults", "train_bert", "batch"], label: "batch", type: "int" },
    { path: ["defaults", "train_bert", "max_len"], label: "max length", type: "int" },
    { path: ["defaults", "train_bert", "seed"], label: "seed", type: "int" },
  ] },
];
const ENTRIES: { path: string[]; title: string; value: string; paths: boolean }[] = [
  { path: ["data", "notes"], title: "notes files", value: "path", paths: true },
  { path: ["data", "conll"], title: "CoNLL files", value: "path", paths: true },
  { path: ["data", "preannotation"], title: "pre-annotations", value: "path", paths: true },
  { path: ["models", "pipelines"], title: "saved pipelines", value: "path", paths: true },
  { path: ["models", "bert"], title: "ModernBERT models", value: "path", paths: true },
  { path: ["models", "base_pipelines"], title: "JSL pretrained pipelines", value: "JSL model name", paths: false },
  { path: ["models", "pretrained"], title: "pretrained NER models", value: "JSL Models Hub name", paths: false },
];
const PARAMS = ["spark", "params"];
const NAME = /^[A-Za-z0-9_.-]{1,80}$/;

interface Row { orig: string | null; name: string; value: string; origValue: string; del: boolean }
const get = (o: any, p: string[]) => p.reduce((a, k) => (a == null ? undefined : a[k]), o);
const norm = (v: any) => (v == null ? "" : String(v));
const rowsOf = (m: any): Row[] => Object.entries(m && typeof m === "object" ? m : {}).map(([k, v]) => ({ orig: k, name: k, value: norm(v), origValue: norm(v), del: false }));

function coerce(v: string, t: Kind): any {
  const s = v.trim();
  if (t === "int") return /^-?\d+$/.test(s) ? parseInt(s, 10) : s;
  if (t === "float") return s !== "" && !isNaN(Number(s)) ? Number(s) : s;
  if (t === "auto") return /^\d+$/.test(s) ? parseInt(s, 10) : s;
  return s;
}

function mapChanges(prefix: string[], rows: Row[], errs: string[], label: string): any[] {
  const out: any[] = [];
  const names = rows.filter((r) => !r.del && (r.orig || r.name.trim())).map((r) => r.name.trim());
  const dup = names.find((n, i) => names.indexOf(n) !== i);
  if (dup) errs.push(`${label}: "${dup}" appears twice`);
  for (const r of rows) {
    const name = r.name.trim(), value = r.value.trim();
    if (r.del) { if (r.orig) out.push({ path: [...prefix, r.orig], delete: true }); continue; }
    if (!r.orig && !name && !value) continue;                         // an empty new row
    if (!NAME.test(name)) { errs.push(`${label}: name "${name}": letters, digits, _ . - only`); continue; }
    if (!value) { errs.push(`${label}.${name}: needs a value`); continue; }
    if (r.orig && name !== r.orig) out.push({ path: [...prefix, r.orig], rename: name });
    if (!r.orig || value !== r.origValue) out.push({ path: [...prefix, name], value: prefix[0] === "spark" ? coerce(value, "auto") : value });
  }
  return out;
}

export function ConfigPage() {
  const { cfg, toast, reloadCfg, reloadCat } = useApp();
  const [st, setSt] = useState<ConfigState | null>(null);
  const [draft, setDraft] = useState<Record<string, string>>({});          // "a.b.c" -> text
  const [rows, setRows] = useState<Record<string, Row[]>>({});              // "data.conll" -> rows
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [rawOpen, setRawOpen] = useState(false);
  const [raw, setRaw] = useState("");
  const [found, setFound] = useState<Record<string, { resolved: string | null; exists: boolean }>>({});
  const [modal, setModal] = useState<any>(null);
  const timer = useRef<any>(null);
  const allFields = useMemo(() => [...SETTINGS, ...DEFAULTS].flatMap((g) => g.fields), []);

  const reset = (s: ConfigState) => {
    setSt(s); setRaw(s.raw); setErr(null);
    const d: Record<string, string> = {};
    for (const f of allFields) d[f.path.join(".")] = norm(get(s.values, f.path));
    setDraft(d);
    const r: Record<string, Row[]> = {};
    for (const e of ENTRIES) r[e.path.join(".")] = rowsOf(get(s.values, e.path));
    r[PARAMS.join(".")] = rowsOf(get(s.values, PARAMS));
    setRows(r);
  };
  const load = () => api.configEdit().then(reset).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, []);                                           // eslint-disable-line react-hooks/exhaustive-deps

  // which paths exist (debounced)
  useEffect(() => {
    if (!st) return;
    clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      const ps = new Set<string>();
      for (const f of allFields) if (f.isPath && draft[f.path.join(".")]) ps.add(draft[f.path.join(".")]);
      for (const e of ENTRIES) if (e.paths) for (const r of rows[e.path.join(".")] || []) if (r.value.trim()) ps.add(r.value.trim());
      api.checkPaths([...ps]).then((res) => setFound(Object.fromEntries(res.map((x) => [x.path, x])))).catch(() => {});
    }, 400);
  }, [draft, rows, st]);                                                       // eslint-disable-line react-hooks/exhaustive-deps

  const { changes, problems } = useMemo(() => {
    const ch: any[] = [], errs: string[] = [];
    if (!st) return { changes: ch, problems: errs };
    for (const f of allFields) {
      const k = f.path.join("."), o = norm(get(st.values, f.path)), d = (draft[k] ?? "").trim();
      if (d === o.trim()) continue;
      if (d === "") ch.push({ path: f.path, delete: true });
      else {
        const v = coerce(d, f.type);
        if ((f.type === "int" && typeof v !== "number") || (f.type === "float" && typeof v !== "number") || (f.type === "auto" && typeof v !== "number" && v !== "auto"))
          errs.push(`${f.path.join(".")}: ${f.type === "auto" ? "auto or a whole number" : f.type === "int" ? "a whole number" : "a number"}, not "${d}"`);
        else ch.push({ path: f.path, value: v });
      }
    }
    for (const e of ENTRIES) ch.push(...mapChanges(e.path, rows[e.path.join(".")] || [], errs, e.path.join(".")));
    ch.push(...mapChanges(PARAMS, rows[PARAMS.join(".")] || [], errs, "spark.params"));
    return { changes: ch, problems: errs };
  }, [draft, rows, st, allFields]);

  const save = () => {
    if (!st || problems.length) return;
    setBusy(true);
    api.configApply(changes, st.mtime).then((s) => { reset(s); reloadCfg(); reloadCat(); toast(`saved config.yaml (${changes.length} change${changes.length > 1 ? "s" : ""}) · previous version kept in config_backups/`, "ok"); })
      .catch((e) => setErr(e.message)).finally(() => setBusy(false));
  };
  const saveRaw = () => {
    if (!st) return;
    setBusy(true);
    api.configRaw(raw, st.mtime).then((s) => { reset(s); reloadCfg(); reloadCat(); setRawOpen(false); toast("saved config.yaml · previous version kept in config_backups/", "ok"); })
      .catch((e) => setErr(e.message)).finally(() => setBusy(false));
  };
  const restore = (name: string) => setModal(
    <Modal title={`Restore ${name}?`} onClose={() => setModal(null)}
      actions={<><button className="btn" onClick={() => setModal(null)}>Cancel</button>
        <button className="btn primary" onClick={() => api.configRestore(name).then((s) => { setModal(null); reset(s); reloadCfg(); reloadCat(); toast(`restored ${name}`, "ok"); }).catch((e) => toast(e.message, "err"))}>Restore</button></>}>
      config.yaml becomes this backup; the current file is kept as a new backup first.
    </Modal>);

  if (!st || !cfg) return <div className="scroll"><div className="empty">{err || "loading…"}</div></div>;
  const n = changes.length;
  const setRow = (key: string, i: number, patch: Partial<Row>) => setRows({ ...rows, [key]: rows[key].map((r, j) => (j === i ? { ...r, ...patch } : r)) });
  const addRow = (key: string) => setRows({ ...rows, [key]: [...(rows[key] || []), { orig: null, name: "", value: "", origValue: "", del: false }] });
  const pathMark = (p: string) => { const f = found[p.trim()]; return !p.trim() ? null : !f ? <span className="dim">…</span> : f.exists ? <span className="g" title={f.resolved || ""}>✓</span> : <span className="r" title={f.resolved || ""}>✗ not found</span>; };

  const field = (f: F) => {
    const k = f.path.join("."), changed = (draft[k] ?? "").trim() !== norm(get(st.values, f.path)).trim();
    const eff = f.eff?.(cfg);
    return (
      <div key={k} className={`cf ${changed ? "chg" : ""}`}>
        <label>{f.label}</label>
        <div className="cfrow">
          <input className="in" value={draft[k] ?? ""} placeholder={f.ph} onChange={(e) => setDraft({ ...draft, [k]: e.target.value })} />
          {f.isPath && draft[k] ? <span className="mark">{pathMark(draft[k])}</span> : eff !== undefined && <span className="mark dim" title="what the app uses now">→ {String(eff)}</span>}
        </div>
        {f.help && <div className="help">{f.help}</div>}
      </div>
    );
  };
  const mapTable = (key: string, valueLabel: string, paths: boolean, title: string) => (
    <div key={key} className="cgroup">
      <div className="cgh"><b>{title}</b><span className="mono dim">{key}</span><span className="spacer" />
        <span className="mono dim">{(rows[key] || []).filter((r) => !r.del).length}</span></div>
      <table className="ctable">
        <colgroup><col style={{ width: "26%" }} /><col /><col style={{ width: 92 }} /><col style={{ width: 34 }} /></colgroup>
        <thead><tr><th>name</th><th>{valueLabel}</th><th>{paths ? "found" : ""}</th><th></th></tr></thead>
        <tbody>
          {(rows[key] || []).map((r, i) => {
            const chg = !r.orig || r.name !== r.orig || r.value !== r.origValue;
            return (
              <tr key={i} className={r.del ? "del" : chg ? "chg" : ""}>
                <td><input className="in" value={r.name} disabled={r.del} placeholder="name" onChange={(e) => setRow(key, i, { name: e.target.value })} /></td>
                <td><input className="in" value={r.value} disabled={r.del} placeholder={paths ? "dataset/conll/file.conll (relative = under work_dir)" : valueLabel} onChange={(e) => setRow(key, i, { value: e.target.value })} /></td>
                <td className="mono">{paths && !r.del ? pathMark(r.value) : r.del ? <span className="r">remove</span> : null}</td>
                <td>{r.del ? <span className="x" title="keep" onClick={() => setRow(key, i, { del: false })}>↺</span>
                  : <span className="x" title="remove" onClick={() => (r.orig ? setRow(key, i, { del: true }) : setRows({ ...rows, [key]: rows[key].filter((_, j) => j !== i) }))}>✕</span>}</td>
              </tr>);
          })}
        </tbody>
      </table>
      <span className="link mono" onClick={() => addRow(key)}>+ add</span>
    </div>
  );

  return (
    <div className="scroll" style={{ paddingTop: 0 }}>
      <div className="savebar">
        <h1>Config</h1>
        <span className="mono dim ell" style={{ maxWidth: 520 }} title={st.path}>{st.path}</span>
        <span className="spacer" />
        {n > 0 && <span className="dirty">● {n} unsaved change{n > 1 ? "s" : ""}</span>}
        <button className="btn" disabled={!n || busy} onClick={() => reset(st)}>Discard</button>
        <button className={`btn ${n ? "blue" : ""}`} disabled={!n || busy || problems.length > 0} onClick={save}>Save changes</button>
      </div>
      <div className="note" style={{ margin: "2px 0 12px" }}>The app reads config.yaml on every request; a job reads it when it starts (running jobs keep their settings). Saving keeps the file's comments and the previous version (Backups below). Data and models imported in Data &amp; models are in library.yaml, not here.</div>
      {err && <div className="errbox" style={{ marginBottom: 12 }}>{err} <span className="link" onClick={() => { setErr(null); load(); }}>reload</span></div>}
      {problems.length > 0 && <div className="need">{problems.map((p) => <div key={p}>{p}</div>)}</div>}

      <Credentials />

      <div className="card mt">
        <header><span className="t">Settings</span><span className="m">a blue bar = changed · → = what the app uses now</span></header>
        <div className="cgrid">
          {SETTINGS.map((g) => (
            <div key={g.title} className="cgroup">
              <div className="cgh"><b>{g.title}</b>{g.note && <span className="note">{g.note}</span>}</div>
              {g.fields.map(field)}
              {g.title === "Spark" && mapTable(PARAMS.join("."), "value", false, "Spark params (passed to sparknlp_jsl.start as they are)")}
            </div>))}
        </div>
      </div>

      <div className="card mt">
        <header><span className="t">Data and models in config.yaml</span><span className="m">name → path; relative paths are under work_dir ({cfg.work_dir})</span></header>
        <div className="cgrid two">{ENTRIES.map((e) => mapTable(e.path.join("."), e.value, e.paths, e.title))}</div>
      </div>

      <div className="card mt">
        <header><span className="t">Form defaults</span><span className="m">starting values of the stage forms and new flow stages</span></header>
        <div className="cgrid">{DEFAULTS.map((g) => <div key={g.title} className="cgroup"><div className="cgh"><b>{g.title}</b></div>{g.fields.map(field)}</div>)}</div>
      </div>

      <div className="grid2e mt">
        <div className="card">
          <header><span className="t">Effective settings</span><span className="m">what jobs get now · {cfg.cpus} vCPUs here</span></header>
          <table className="ctable eff"><tbody>
            {Object.entries(cfg.spark).map(([k, v]) => <tr key={k}><td className="mono muted">{k}</td><td className="mono">{v}</td></tr>)}
            <tr><td className="mono muted">partitions per batch</td><td className="mono">{cfg.repartition}</td></tr>
            {Object.entries(cfg.threads).map(([k, v]) => <Fragment key={k}><tr><td className="mono muted">threads.{k}</td><td className="mono">{String(v)}{k === "onnx" ? ` → ${cfg.onnx_threads}` : ""}</td></tr></Fragment>)}
            <tr><td className="mono muted">app home</td><td className="mono">{cfg.home}</td></tr>
          </tbody></table>
        </div>
        <div className="card">
          <header><span className="t">Backups</span><span className="m">config_backups/ · newest 20, one per save</span></header>
          {!st.backups.length ? <div className="empty">none yet: the first save makes one</div> :
            <table className="ctable"><tbody>{st.backups.slice(0, 8).map((b) => (
              <tr key={b.name}><td className="mono">{b.name}</td><td className="mono muted">{fmtTime(b.time)}</td>
                <td style={{ textAlign: "right" }}><button className="btn small" onClick={() => restore(b.name)}>Restore</button></td></tr>))}</tbody></table>}
        </div>
      </div>

      <div className="card mt">
        <header><span className="t">config.yaml as text</span><span className="m">everything, comments included</span><span className="spacer" />
          {!rawOpen ? <button className="btn" disabled={n > 0} title={n ? "save or discard the changes above first" : ""} onClick={() => setRawOpen(true)}>✎ Edit as text</button>
            : <><button className="btn" onClick={() => { setRaw(st.raw); setRawOpen(false); }}>Cancel</button>
              <button className="btn blue" disabled={busy || raw === st.raw} onClick={saveRaw}>Save text</button></>}</header>
        {rawOpen ? <textarea className="in rawedit" spellCheck={false} value={raw} onChange={(e) => setRaw(e.target.value)} />
          : <pre className="log" style={{ maxHeight: 420 }}>{st.raw}</pre>}
      </div>
      {modal}
    </div>
  );
}
