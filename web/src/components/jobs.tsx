import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { api, type EvalDataset, type EvalOpts, type Job } from "../api";
import { fmtDur, fmtTime, usePoll } from "../util";
import { DeidPreviewResult } from "./deidPreview";
import { ExampleResult, Fold } from "./example";
import { Chart, Modal, Pill, ProgressBar, Select, Spark, useApp } from "./ui";

const STEP_NAME: Record<string, string> = { rule_based: "rule-based model", build_pipeline: "pipeline", custom_pipeline: "custom pipeline", build_many: "build several", pipeline_try: "pipeline test", pipeline_notebook: "example notebook", prediction: "prediction", code_filter: "code filter", audit: "PHI leak check", train_bert: "training", flow_run: "flow run", fetch: "import", notebook: "notebook", split_data: "data split", merge_conll: "merge CoNLLs",
  train_spark_ner: "Spark NER training", label_filter: "label filter", label_checker: "label checker", update_libs: "library update", pretrained_ner: "pretrained NER", decision_model: "DecisionModel", deid_env: "environment build", deid_run: "de-identification" };

/** masked text: <LABEL> placeholders in blue */
export function Masked({ text }: { text: string }) {
  return <>{text.split(/(<[A-Z][A-Z_-]*>)/).map((p, i) => (/^<[A-Z][A-Z_-]*>$/.test(p) ? <span key={i} className="tag">{p}</span> : <Fragment key={i}>{p}</Fragment>))}</>;
}

function paramText(k: string, v: any): string {
  if (v == null || v === "") return "—";
  if ((k === "example" || k === "text") && typeof v === "string" && v.length > 90) return `${v.slice(0, 90).replace(/\s+/g, " ")}… (${v.length.toLocaleString()} characters)`;   // shown whole as the example note
  if (k === "stages" && Array.isArray(v)) return v.map((x) => x.model?.ref || x.type).join(" → ");   // Custom Pipeline
  if (k === "models" && typeof v === "object") return Object.values(v).map((x: any) => x.name).join(", ");
  if (Array.isArray(v)) return v.map((x) => (typeof x === "object" ? x.name ?? JSON.stringify(x) : String(x))).join(", ") || "—";
  if (typeof v === "object") return v.name ? `${v.kind ? v.kind + " · " : ""}${v.name}` : JSON.stringify(v);
  return String(v);
}

export function Params({ params }: { params: any }) {
  const keys = Object.keys(params || {}).filter((k) => !k.startsWith("_"));
  if (!keys.length) return null;
  return <div className="kvl mt">{keys.map((k) => <span key={k}>{k} <b>{paramText(k, params[k])}</b></span>)}</div>;
}

const mb = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${Math.round(n / 1e6)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`);

/** ☆ / ★: a favourite job is listed first and can't be deleted */
function Star({ job, onChange }: { job: { name: string; pinned?: boolean }; onChange: () => void }) {
  const { toast } = useApp();
  const [on, setOn] = useState(!!job.pinned);
  useEffect(() => setOn(!!job.pinned), [job.pinned]);
  return <button className={`star ${on ? "on" : ""}`} aria-label={`${on ? "remove from" : "add to"} favorites: ${job.name}`} title={on ? "a favorite: listed first, can't be deleted. Click to remove the star" : "make it a favorite: listed first, can't be deleted"}
    onClick={(e) => { e.stopPropagation(); setOn(!on); api.pinJob(job.name, !on).then(onChange).catch((x) => { setOn(on); toast(x.message, "err"); }); }}>{on ? "★" : "☆"}</button>;
}

/** asks before jobs are deleted: what goes, what stays, which of them can't be deleted, and which flow boxes would run again */
function DeleteJobs({ names, onClose, onGone }: { names: string[]; onClose: () => void; onGone: (names: string[]) => void }) {
  const { toast, reloadJobs } = useApp();
  const [r, , err] = usePoll(() => api.jobsDeleteCheck(names), 0, [names.join()]);
  const [busy, setBusy] = useState(false);
  const ok = (r?.jobs || []).filter((x) => !x.problem), no = (r?.jobs || []).filter((x) => x.problem);
  const again = ok.flatMap((x) => x.flows.filter((f) => f.again)), reports = ok.filter((x) => x.report);
  const go = () => { setBusy(true); api.jobsDelete(ok.map((x) => x.name)).then((d) => { toast(`deleted ${d.deleted.length === 1 ? d.deleted[0] : `${d.deleted.length} jobs`} · ${mb(d.size)} freed`, "ok"); onGone(d.deleted); reloadJobs(); onClose(); })
    .catch((e) => { toast(e.message, "err"); setBusy(false); }); };
  return (
    <Modal title={names.length === 1 ? "Delete this job?" : `Delete ${names.length} jobs?`} onClose={onClose} actions={<><button className="btn" onClick={onClose}>Cancel</button>
      <button className="btn danger" disabled={busy || !ok.length} onClick={go}>{busy ? "Deleting…" : ok.length > 1 || no.length ? `Delete ${ok.length} job${ok.length === 1 ? "" : "s"}` : "Delete"}</button></>}>
      {err ? <p className="r">{err}</p> : !r ? <p className="dim">looking…</p> : <>
        {ok.length > 0 && <div className="jobdel">{ok.map((x) => <div key={x.name}><b className="mono">{x.name}</b><span className="dim"> · {mb(x.size)}</span><div className="note">{x.label}</div></div>)}</div>}
        {ok.length > 0 && <p>This deletes {ok.length === 1 ? "its" : "their"} log{reports.length ? `, ${[...new Set(reports.map((x) => x.report))].join(" and ")}` : ""} and working files for good. Models, pipelines, datasets and predictions {ok.length === 1 ? "it" : "they"} made stay.</p>}
        {again.length > 0 && <div className="need">⚠ {again.map((f) => `${f.box} (flow ${f.flow})`).join(", ")} will show "not run" again, so ▶ Run flow would run {again.length === 1 ? "it" : "them"} again.</div>}
        {no.length > 0 && <div className="mt">{no.length === 1 ? "This one stays:" : "These stay:"}{no.map((x) => <div key={x.name} className="note"><b className="mono">{x.name}</b>: {x.problem}</div>)}</div>}</>}
    </Modal>
  );
}

/** onGone: the list can be managed: favorites first, a star, a checkbox and a delete button per job; called with the deleted jobs */
export function JobsTable({ jobs, sel, onPick, empty = "No jobs yet.", onGone, onChange }: { jobs: Job[] | null; sel?: string | null; onPick: (name: string) => void; empty?: string; onGone?: (names: string[]) => void; onChange?: () => void }) {
  const { reloadJobs } = useApp();
  const [picked, setPicked] = useState<string[]>([]);
  const [del, setDel] = useState<string[] | null>(null);
  if (!jobs) return <div className="empty">loading…</div>;
  if (!jobs.length) return <div className="empty">{empty}</div>;
  const edit = !!onGone, rows = edit ? [...jobs.filter((j) => j.pinned), ...jobs.filter((j) => !j.pinned)] : jobs;
  const can = (j: Job) => !j.pinned && j.status !== "running", free = rows.filter(can).map((j) => j.name);
  const on = picked.filter((n) => free.includes(n));                    // only what is in the list now
  const changed = () => { reloadJobs(); onChange?.(); };
  return (
    <>
    {on.length > 0 && <div className="jobsel"><b>{on.length}</b> selected<button className="btn small danger" onClick={() => setDel(on)}>Delete {on.length === 1 ? "it" : `${on.length} jobs`}</button><span className="link" onClick={() => setPicked([])}>clear</span></div>}
    <table className={edit ? "jobs" : undefined}>
      <thead><tr>{edit && <th className="jc"><input type="checkbox" aria-label="select every job that can be deleted" title="every job here that can be deleted (not favorites, not running)" disabled={!free.length} checked={!!free.length && on.length === free.length}
        ref={(el) => { if (el) el.indeterminate = on.length > 0 && on.length < free.length; }} onChange={() => setPicked(on.length === free.length ? [] : free)} /></th>}{edit && <th className="jc"></th>}
        <th>status</th><th>job</th><th>step</th><th>what</th><th>started</th><th>duration</th><th>progress / result</th></tr></thead>
      <tbody>
        {rows.map((j) => (
          <tr key={j.name} className={`click ${sel === j.name ? "sel" : ""}`} onClick={() => onPick(j.name)}>
            {edit && <td className="jc" onClick={(e) => e.stopPropagation()}><input type="checkbox" aria-label={`select ${j.name}`} disabled={!can(j)} checked={on.includes(j.name)} title={j.pinned ? "a favorite can't be deleted" : j.status === "running" ? "it is running" : undefined}
              onChange={() => setPicked(on.includes(j.name) ? on.filter((n) => n !== j.name) : [...on, j.name])} /></td>}
            {edit && <td className="jc nw"><Star job={j} onChange={changed} /><button className="jdel" style={can(j) ? undefined : { visibility: "hidden" }} aria-label={`delete ${j.name}`} title="delete this job: its log and results" onClick={(e) => { e.stopPropagation(); setDel([j.name]); }}>✕</button></td>}
            <td className="nw"><Pill status={j.status} /></td>
            <td className="mono nw">{j.name}</td>
            <td className="nw">{STEP_NAME[j.step] || j.step}</td>
            <td className="mono muted"><div className="ell">{j.label}</div></td>
            <td className="mono nw">{fmtTime(j.started)}</td>
            <td className="mono nw">{fmtDur(j.duration)}</td>
            <td className="mono"><div className={`ell ${j.status === "failed" ? "r" : ""}`} title={j.error || j.result || ""}>
              {j.status === "failed" ? (j.error || "failed") : j.status === "running" ? (j.progress?.text || "starting…") : (j.result || j.progress?.text || "—")}
            </div></td>
          </tr>
        ))}
      </tbody>
    </table>
    {del && <DeleteJobs names={del} onClose={() => setDel(null)} onGone={(n) => { setPicked([]); onGone!(n); onChange?.(); }} />}
    </>
  );
}

export function JobDetail({ name, lines = 300, extra = true, onGone }: { name: string; lines?: number; extra?: boolean; onGone?: (names: string[]) => void }) {
  const { toast, reloadJobs, go } = useApp();
  const [job, reload, err] = usePoll(() => api.job(name, lines), 3000, [name, lines]);
  const [del, setDel] = useState(false);
  const logRef = useRef<HTMLPreElement>(null);
  const stick = useRef(true);
  useEffect(() => { const el = logRef.current; if (el && stick.current) el.scrollTop = el.scrollHeight; }, [job?.log]);
  if (err && !job) return <div className="card"><div className="empty r">{err}</div></div>;
  if (!job) return <div className="card"><div className="empty">loading…</div></div>;
  const res = job.resources || [];
  const last = res[res.length - 1];
  const stop = () => api.stop(job.name).then(() => { toast(`stopped ${job.name}`); reload(); reloadJobs(); }).catch((e) => toast(e.message, "err"));
  const m = job.metrics;
  return (
    <>
      <div className="card">
        <header>
          {onGone && <Star job={job} onChange={() => { reload(); reloadJobs(); }} />}
          <Pill status={job.status} />
          <span className="t">{job.label || job.name}</span>
          <span className="spacer" />
          <span className="m">{fmtDur(job.duration)}</span>
          {job.step === "conll_generator" && job.status === "done" && <a className="btn small" href={`/api/jobs/${encodeURIComponent(job.name)}/conll/file`} download>⬇ CoNLL</a>}
          {job.status === "running" && <button className="btn danger" onClick={stop}>■ Stop</button>}
          {onGone && job.status !== "running" && <button className="btn small" disabled={job.pinned} title={job.pinned ? "a favorite: remove its star first" : "delete this job"} onClick={() => setDel(true)}>Delete</button>}
          {del && <DeleteJobs names={[job.name]} onClose={() => setDel(false)} onGone={onGone!} />}
        </header>
        <div className="body">
          <div className="kvl">
            <span>job <b>{job.name}</b></span><span>started <b>{fmtTime(job.started)}</b></span>
            {job.flow && <span>flow <b className="link" onClick={() => go("#/flow")}>{job.flow.flow}</b></span>}
            {job.result && <span>result <b>{job.result}</b></span>}
          </div>
          <ProgressBar p={job.progress} status={job.status} />
          {job.error && <div className="errbox">{job.error}</div>}
          <Params params={job.params} />
          <div className="charts">
            <Chart title="job CPU · cores" value={last ? last.job_cores.toFixed(1) : "—"}><Spark pts={res.map((r) => [r.t, r.job_cores])} color="#f2b441" /></Chart>
            <Chart title="job RAM · GB" value={last ? last.job_ram_gb.toFixed(1) : "—"}><Spark pts={res.map((r) => [r.t, r.job_ram_gb])} color="#5aa9f2" /></Chart>
            {m && m.loss.length > 1
              ? <Chart title={`train loss${m.eval_f1.length ? ` · F1 ${m.eval_f1[m.eval_f1.length - 1][1].toFixed(3)}` : ""}`} value={m.loss[m.loss.length - 1][1].toFixed(3)}><Spark pts={m.loss} color="#3fd68f" /></Chart>
              : m && m.eval_f1.length
                ? <Chart title="eval token F1" value={m.eval_f1[m.eval_f1.length - 1][1].toFixed(3)}><Spark pts={m.eval_f1} color="#3fd68f" min={Math.min(...m.eval_f1.map((x) => x[1])) - 0.02} max={1} /></Chart>
                : <Chart title="machine CPU %" value={last ? `${last.cpu_pct.toFixed(0)}%` : "—"}><Spark pts={res.map((r) => [r.t, r.cpu_pct])} color="#a58bf5" max={100} /></Chart>}
          </div>
          {!res.length && <div className="note mt">no resource samples for this job (written every 5 s while it runs)</div>}
        </div>
      </div>
      {extra && job.step === "deid_run" && job.params?.preview && job.status === "done" && <DeidPreviewResult job={job.name} />}
      {extra && job.example && <ExampleResult ex={job.example} />}
      <Fold id="log" title="log" meta={`noise filtered · last ${lines} lines`} right={<a className="link mono" href={`/api/jobs/${encodeURIComponent(job.name)}/log`} target="_blank" rel="noreferrer">full log ↗</a>}>
        <pre className="log" style={{ maxHeight: 380 }} ref={logRef}
          onScroll={(e) => { const el = e.currentTarget; stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40; }}>
          {job.log || "(no output yet)"}
        </pre>
      </Fold>
      {extra && job.step === "audit" && job.audit && job.audit.length > 0 && <AuditResults job={job} />}
      {extra && job.status === "done" && <ReportTable job={job.name} title={job.step === "custom_pipeline" ? "Pipeline stages" : undefined} />}
      {extra && job.step === "code_filter" && job.status !== "running" && <CodeFilterResults job={job.name} />}
      {extra && job.step === "train_bert" && <TrainingResults job={job.name} running={job.status === "running"} />}
      {extra && job.step === "prediction" && job.params?.mode === "eval" && <EvalResults job={job.name} running={job.status === "running"} />}
    </>
  );
}

/** the table a job wrote as report.csv (any stage), as it is */
function ReportTable({ job, title = "Findings" }: { job: string; title?: string }) {
  const [page, setPage] = useState(0);
  const [r] = usePoll(() => api.jobReport(job, page * 300), 0, [job, page]);
  if (!r || !r.columns.length) return null;
  return (
    <Fold id="report" title={title} meta={`${r.total.toLocaleString()} rows`} right={<>
        {page > 0 && <button className="btn small" onClick={() => setPage(page - 1)}>← previous</button>}
        {r.total > (page + 1) * 300 && <button className="btn small" onClick={() => setPage(page + 1)}>next 300 →</button>}</>}>
      <div style={{ maxHeight: 520, overflow: "auto" }}>{!r.total ? <div className="empty g">nothing found</div> :
        <table><thead><tr>{r.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>{r.rows.map((x, i) => <tr key={i}>{x.map((v, j) => <td key={j} className="mono">{v}</td>)}</tr>)}</tbody></table>}</div>
    </Fold>
  );
}

export function AuditResults({ job }: { job: Job }) {
  const rows = job.audit || [];
  const [ds, setDs] = useState<string>(rows[0]?.dataset);
  const [sel, setSel] = useState(0);
  const [w] = usePoll(() => (ds ? api.auditWindows(job.name, ds, 0, 500) : Promise.resolve({ total: 0, rows: [] })), 0, [job.name, ds]);
  const win = w?.rows[sel];
  return (
    <>
      <div className="card mt">
        <header><span className="t">Audit results</span><span className="m">{job.params.phi_guard ? `PHI Guard ${job.params.phi_guard.name} · whole notes` : `nano${job.params.guard ? ` ${job.params.guard.name}` : ""} · window ${job.params.size} · overlap ${job.params.overlap}`} · threshold {job.params.threshold}</span></header>
        <table>
          <thead><tr><th>dataset</th><th>kind</th><th>notes</th><th>flagged notes</th><th>clean</th><th>windows</th><th>flagged windows</th><th>minutes</th></tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={r.dataset} className={`click ${ds === r.dataset ? "sel" : ""}`} onClick={() => { setDs(r.dataset); setSel(0); }}>
              <td className="mono">{r.dataset}</td><td>{r.kind}</td><td className="mono">{r.notes}</td>
              <td><div className="pct"><div className="bar"><div style={{ width: `${Math.min(100, r["flagged_notes_%"])}%` }} /></div><span className="mono">{r.flagged_notes} · {r["flagged_notes_%"]}%</span></div></td>
              <td className="mono">{r["clean_notes_%"]}%</td><td className="mono">{r.windows}</td>
              <td className="mono">{r.flagged_windows} · {r["flagged_windows_%"]}%</td><td className="mono">{r.minutes}</td>
            </tr>))}</tbody>
        </table>
      </div>
      <div className="grid2e mt">
        <div className="card">
          <header><span className="t">Flagged {job.params.phi_guard ? "notes" : "windows"} · {ds}</span><span className="m">{w ? `${w.total} · highest P(leak) first` : "…"}</span><span className="spacer" />
            {w && w.total > 0 && <button className="btn small" onClick={() => downloadCsv(`${job.name}_${ds}_flagged_windows.csv`, w.rows)}>⬇ CSV</button>}</header>
          <div style={{ maxHeight: 520, overflow: "auto" }}>
            {w && !w.rows.length && <div className="empty g">No flagged window.</div>}
            {w?.rows.map((r, i) => (
              <div key={r.i} className={`win ${i === sel ? "sel" : ""}`} onClick={() => setSel(i)}>
                <div className="p">{r.p_leak.toFixed(2)}<small>#{r.i} · doc {r.doc_id}</small></div>
                <div className="txt"><Masked text={r.window.replace(/\s+/g, " ")} /></div>
              </div>))}
          </div>
        </div>
        <div className="card">
          <header><span className="t">{win ? `Window #${win.i} · doc ${win.doc_id}` : "Window"}</span><span className="m">{win ? `chars ${win.start}–${win.end} · P(leak) ${win.p_leak.toFixed(3)}` : ""}</span></header>
          {win ? <pre className="log" style={{ maxHeight: 470, fontSize: 12.5, lineHeight: 1.7 }}><Masked text={win.window} /></pre> : <div className="empty">pick a window</div>}
          {win && <div className="body row" style={{ borderTop: "1px solid var(--line)" }}>
            <button className="btn" disabled={sel <= 0} onClick={() => setSel(sel - 1)}>◀ prev</button>
            <button className="btn" disabled={!w || sel >= w.rows.length - 1} onClick={() => setSel(sel + 1)}>next ▶</button>
            <span className="note">labelled PHI is &lt;LABEL&gt;; look for PHI that is still readable</span>
          </div>}
        </div>
      </div>
    </>
  );
}

function downloadCsv(name: string, rows: any[]) {
  const cols = ["doc_id", "p_leak", "start", "end", "window"];
  const q = (v: any) => `"${String(v).replace(/"/g, '""')}"`;
  const csv = [cols.join(","), ...rows.map((r) => cols.map((c) => q(r[c])).join(","))].join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = name; a.click();
}

export function PreannotationBrowser() {
  const { cat } = useApp();
  const outs = (cat || []).filter((a) => a.kind === "preannotation" && a.source === "app");
  const [name, setName] = useState<string>("");
  const pick = name || outs[0]?.ref || "";
  const [data] = usePoll(() => (pick ? api.preannotation(pick, 0, 200) : Promise.resolve(null as any)), 0, [pick]);
  const [doc, setDoc] = useState<string | null>(null);
  const [d] = usePoll(() => (pick && doc ? api.preDoc(pick, doc) : Promise.resolve(null as any)), 0, [pick, doc]);
  if (!outs.length) return <div className="card mt"><div className="empty">No pre-annotation made by the app yet.</div></div>;
  return (
    <div className="card mt">
      <header><span className="t">Outputs</span><div style={{ width: 260 }}><Select value={pick} options={outs.map((o) => ({ value: o.ref, label: `${o.ref} · ${o.detail}` }))} onChange={(v) => { setName(v); setDoc(null); }} /></div>
        <span className="m">{data ? `${data.notes} notes · ${data.batches} batches` : ""}</span></header>
      <div className="grid2e" style={{ padding: 12 }}>
        <div style={{ maxHeight: 420, overflow: "auto" }}>
          <table><thead><tr><th>doc</th><th>batch</th><th>length</th><th>chunks</th><th>masked text</th></tr></thead>
            <tbody>{data?.rows.map((r) => (
              <tr key={r.doc_id} className={`click ${doc === r.doc_id ? "sel" : ""}`} onClick={() => setDoc(r.doc_id)}>
                <td className="mono">{r.doc_id}</td><td className="mono">{r.batch}</td><td className="mono">{r.length}</td><td className="mono">{r.chunks}</td>
                <td className="mono muted"><div className="ell" style={{ maxWidth: 260 }}>{r.masked}</div></td>
              </tr>))}</tbody></table>
        </div>
        <div>
          {!d && <div className="empty">pick a note</div>}
          {d && <>
            <pre className="log" style={{ maxHeight: 200, borderRadius: 5 }}><Masked text={d.masked} /></pre>
            <div style={{ maxHeight: 210, overflow: "auto", marginTop: 8 }}>
              <table><thead><tr><th>entity</th><th>chunk</th><th>begin</th><th>end</th><th>conf</th></tr></thead>
                <tbody>{d.chunks.map((c, i) => <tr key={i}><td className="mono">{c.entity}</td><td className="mono">{c.chunk}</td><td className="mono">{c.begin}</td><td className="mono">{c.end}</td><td className="mono">{c.confidence ? Number(c.confidence).toFixed(2) : ""}</td></tr>)}</tbody></table>
            </div>
          </>}
        </div>
      </div>
    </div>
  );
}

export function CodeFilterResults({ job }: { job: string }) {
  const [d] = usePoll(() => api.codes(job), 0, [job]);
  const [q, setQ] = useState("");
  if (!d || !d.summary) return null;
  const S = d.summary;
  const rows = q ? d.rows.filter((r) => (r.surface + " " + r.label + " " + r.context).toLowerCase().includes(q.toLowerCase())) : d.rows;
  return (
    <div className="grid2 mt">
      <div className="card">
        <header><span className="t">Codes set to O</span><span className="m">{d.total} in {S.notes_with_codes} of {S.notes} notes · codes_removed.csv</span><span className="spacer" />
          <input className="in" style={{ width: 180 }} placeholder="filter…" value={q} onChange={(e) => setQ(e.target.value)} /></header>
        <div style={{ maxHeight: 460, overflow: "auto" }}>
          {!d.total && <div className="empty g">No code found: the CoNLL has every entity of the input.</div>}
          <table><tbody>{rows.map((r, i) => (
            <tr key={i}><td className="mono nw">{r.label}</td><td className="mono nw">{r.surface}</td>
              <td className="mono muted" style={{ fontSize: 11.5 }}>{r.context}</td><td className="mono dim nw">doc {r.doc_id}</td></tr>))}</tbody></table>
        </div>
      </div>
      <div className="card">
        <header><span className="t">Labels</span><span className="m">{S.entities_before} → {S.entities_after} entities</span></header>
        <table><thead><tr><th>label</th><th>before</th><th>codes</th></tr></thead>
          <tbody>{(S.per_label || []).map((r: any) => <tr key={r.label}><td className="mono">{r.label}</td><td className="mono">{r.before}</td>
            <td className={`mono ${r.codes ? "y" : "dim"}`}>{r.codes || "—"}</td></tr>)}</tbody></table>
        <div className="body note">CoNLL: {S.conll}</div>
      </div>
      <div style={{ gridColumn: "1 / -1" }}><ConllViewer job={job} codes={d.rows} /></div>
    </div>
  );
}

/** a cleaned CoNLL, note by note: entities highlighted, the codes removed from the note listed */
export function ConllViewer({ job, codes }: { job: string; codes: { doc_id: string; label: string; surface: string; context: string }[] }) {
  const [only, setOnly] = useState(false);
  const [page, setPage] = useState(0);
  const [doc, setDoc] = useState<string | null>(null);
  const [list] = usePoll(() => api.conllNotes(job, page * 200, 200, only), 0, [job, page, only]);
  const [note] = usePoll(() => (doc ? api.conllNote(job, doc) : Promise.resolve(null as any)), 0, [job, doc]);
  const byDoc = useMemo(() => { const m: Record<string, number> = {}; codes.forEach((c) => { m[c.doc_id] = (m[c.doc_id] || 0) + 1; }); return m; }, [codes]);
  useEffect(() => { if (!doc && list?.list.length) setDoc(list.list[0].doc_id); }, [list, doc]);
  const docCodes = codes.filter((c) => c.doc_id === doc);
  return (
    <div className="card">
      <header><span className="t">Cleaned CoNLL</span><span className="m">{list ? `${list.notes} notes · ${(list.size / 2 ** 20).toFixed(1)} MB · ${list.path}` : "…"}</span><span className="spacer" />
        <label className="mono muted" style={{ display: "flex", gap: 6, alignItems: "center", cursor: "pointer" }}>
          <input type="checkbox" checked={only} onChange={(e) => { setOnly(e.target.checked); setPage(0); setDoc(null); }} />notes with codes only</label>
        <a className="btn small" href={api.conllFileUrl(job)} download>⬇ CoNLL</a></header>
      <div className="grid2" style={{ gridTemplateColumns: "300px minmax(0, 1fr)", gap: 0 }}>
        <div style={{ maxHeight: 520, overflow: "auto", borderRight: "1px solid var(--line)" }}>
          <table><thead><tr><th>note</th><th>tokens</th><th>entities</th><th>codes</th></tr></thead>
            <tbody>{list?.list.map((n) => (
              <tr key={n.doc_id} className={`click ${doc === n.doc_id ? "sel" : ""}`} onClick={() => setDoc(n.doc_id)}>
                <td className="mono">{n.doc_id}</td><td className="mono">{n.tokens}</td><td className="mono">{n.entities}</td>
                <td className={`mono ${byDoc[n.doc_id] ? "y" : "dim"}`}>{byDoc[n.doc_id] || "—"}</td></tr>))}</tbody></table>
          {list && list.shown > (page + 1) * 200 && <div className="body"><button className="btn small" onClick={() => setPage(page + 1)}>next 200 →</button></div>}
          {list && page > 0 && <div className="body"><button className="btn small" onClick={() => setPage(page - 1)}>← previous</button></div>}
          {list && !list.shown && <div className="empty">no notes</div>}
        </div>
        <div style={{ maxHeight: 520, overflow: "auto", padding: "10px 14px" }}>
          {!note ? <div className="empty">pick a note</div> : <>
            <div className="mono dim" style={{ marginBottom: 8 }}>note {note.doc_id} · {note.sentences.length} sentences · labels as written in the CoNLL</div>
            <div className="conlltext">{note.sentences.map((s, i) => <p key={i}>{renderTagged(s)}</p>)}</div>
            {docCodes.length > 0 && <div className="mt"><div className="note">codes set to O in this note:</div>
              {docCodes.map((c, i) => <div key={i} className="mono" style={{ fontSize: 11.5 }}><span className="y">{c.label}</span> {c.surface} <span className="dim">{c.context}</span></div>)}</div>}
          </>}
        </div>
      </div>
    </div>
  );
}

/** [[word, tag], ...] -> words with BIO entities wrapped and labelled */
function renderTagged(toks: [string, string][]) {
  const out: any[] = [];
  let i = 0;
  while (i < toks.length) {
    const [w, t] = toks[i];
    if (t === "O" || t.length < 3) { out.push(<Fragment key={i}>{w} </Fragment>); i++; continue; }
    const lab = t.slice(2), words = [w];
    let j = i + 1;
    while (j < toks.length && toks[j][1] === "I-" + lab) { words.push(toks[j][0]); j++; }
    out.push(<Fragment key={i}><span className="ent">{words.join(" ")}<small>{lab}</small></span> </Fragment>);
    i = j;
  }
  return out;
}

export function TrainingResults({ job, running }: { job: string; running: boolean }) {
  const [r] = usePoll(() => api.training(job), running ? 5000 : 0, [job, running]);
  if (!r) return null;
  const best = r.evals.length ? r.evals.reduce((a, b) => ((b.f1 ?? 0) > (a.f1 ?? 0) ? b : a)) : null;
  const m = r.meta;
  const latest = m?.kept === "last epoch";
  const phases = { training: "Training incl. validation", prepare_eval: "Prepare evaluation", save_last: "Save latest",
    eval_last: "Evaluate latest", save_best: "Save best", eval_best: "Evaluate best" };
  const f = (x: number | null | undefined, d = 3) => (x == null ? "—" : x.toFixed(d));
  return (
    <>
      <div className="stats mt">
        <div className="stat"><div className="k">best dev tok F1</div><div className="v g">{f(m?.best_dev_tok_f1 ?? best?.f1)}</div></div>
        <div className="stat"><div className="k">precision · recall</div><div className="v" style={{ fontSize: 17, marginTop: 6 }}>{f(best?.p)} · {f(best?.r)}</div></div>
        <div className="stat"><div className="k">train loss</div><div className="v" style={{ fontSize: 17, marginTop: 6 }}>{f(r.train.train_loss, 4)}</div></div>
        <div className="stat"><div className="k">data</div><div className="v" style={{ fontSize: 15, marginTop: 7 }}>{m ? `${m.train_docs} notes · ${m.train_windows} windows` : "—"}</div></div>
        <div className="stat"><div className="k">time</div><div className="v" style={{ fontSize: 17, marginTop: 6 }}>{r.train.runtime_s ? fmtDur(r.train.runtime_s) : running ? "running" : "—"}</div></div>
      </div>
      <div className="grid2e">
        <div className="card">
          <header><span className="t">Validation by epoch</span><span className="m">Dev split from training data</span></header>
          {!r.evals.length ? <div className="empty">no evaluation yet (one per epoch)</div> :
            <table><thead><tr><th>epoch</th><th>step</th><th>eval loss</th><th>tok P</th><th>tok R</th><th>tok F1</th></tr></thead>
              <tbody>{r.evals.map((e) => (
                <tr key={e.step} className={best && e.step === best.step ? "sel" : ""}><td className="mono">{f(e.epoch, 2)}</td><td className="mono">{e.step}</td><td className="mono">{f(e.loss, 4)}</td>
                  <td className="mono">{f(e.p)}</td><td className="mono">{f(e.r)}</td><td className={`mono ${best && e.step === best.step ? "g" : ""}`}>{f(e.f1)}</td></tr>))}</tbody></table>}
          {r.evals.length > 1 && <div className="body"><Chart title="eval token F1 by evaluation" value={f(r.evals[r.evals.length - 1].f1)}>
            <Spark pts={r.evals.map((e) => [e.step, e.f1 ?? 0] as [number, number])} color="#3fd68f" min={Math.max(0, Math.min(...r.evals.map((e) => e.f1 ?? 0)) - 0.05)} max={1} /></Chart></div>}
        </div>
        <div className="card">
          <header><span className="t">Model</span><span className="m">{r.model.ready ? `${r.model.size_mb} MB · ready` : running ? "being trained" : "not saved"}</span></header>
          <div className="body">
            <div className="kv">
              <span>saved as</span><span>{r.output}{m?.best_epoch != null && <span className="dim"> · {latest ? "latest" : "best"} epoch ({f(latest ? m.last_epoch : m.best_epoch, 2)}, dev tok F1 {f(latest ? m.last_dev_tok_f1 : m.best_dev_tok_f1)})</span>}</span><span>folder</span><span>{r.model.path}</span>
              {r.last?.ready && <><span>last epoch</span><span><b>{r.last.name}</b><span className="dim"> · epoch {f(r.last.epoch, 2)}, dev tok F1 {f(r.last.dev_f1)}{r.last.epoch === m?.best_epoch ? " · the same epoch as the best" : ""} · its own ModernBERT model</span></span></>}
              {m && <><span>base</span><span>{m.base}</span><span>train data</span><span>{(m.train || []).join(", ")}</span>
                <span>epochs · lr · batch</span><span>{m.epochs} · {m.lr} · {m.bs}</span></>}
            </div>
            {r.model.entities.length > 0 && <div className="mt"><div className="note">{r.model.entities.length} labels the model predicts:</div>
              <div className="row" style={{ gap: 4, marginTop: 4 }}>{r.model.entities.map((l) => <span key={l} className={`pill ${r.model.new_labels.includes(l) ? "new" : "done"}`}>{l}</span>)}</div></div>}
            {r.model.new_labels.length > 0 && <div className="need mt">new labels: {r.model.new_labels.join(", ")}: the base model doesn't have them, so they got new output rows and were learned from this data alone. If they are other names for labels the base has (e.g. NAME = PATIENT / DOCTOR, OTHER_ID = IDNUM), map them before training (the training stage's label map).</div>}
            {r.label_map && <div className="mt"><div className="note">label map applied before training:</div>
              <div className="mono" style={{ fontSize: 12 }}>{Object.entries(r.label_map.map).map(([a, b]) => `${a} → ${b}`).join(" · ")}</div>
              <div className="note">{r.label_map.files.map((f: any) => `${f.role} ${f.file}: ${f.tags_changed} tags changed`).join(" · ")}</div>
              {r.label_map.model && <div className="note">model outputs {r.label_map.model.labels_before} → {r.label_map.model.labels_after}
                {Object.entries(r.label_map.model.merged || {}).map(([t, src]: any) => ` · merged ${src.join(" + ")} → ${t}`).join("")}
                {Object.entries(r.label_map.model.renamed || {}).map(([a, b]: any) => ` · renamed ${a} → ${b}`).join("")}
                {(r.label_map.model.dropped || []).length ? ` · dropped ${r.label_map.model.dropped.join(", ")}` : ""}</div>}</div>}
            {r.model.ready && <div className="note mt">use it: connect it to Build Pipeline (as its ModernBERT model), or as the base of the next training</div>}
          </div>
        </div>
      </div>
      {m?.timings_s && <div className="card mt">
        <header><span className="t">Time by phase</span><span className="m">{m.final_eval === "skip" ? "Final evaluation skipped" : !m.eval_docs ? "No evaluation data" : `Final evaluation on ${r.eval_files.join(", ")}`}</span></header>
        <div className="body kv">{Object.entries(phases).map(([key, title]) =>
          <Fragment key={key}><span>{title}</span><span>{m.reused_eval && key === "eval_best" ? "Same epoch, reused latest score" : m.timings_s[key] == null ? "Skipped" : `${m.timings_s[key].toFixed(2)} s`}</span></Fragment>)}</div>
      </div>}
      {[r.report, m?.reused_eval ? [] : r.last_report || []].map((rows, i) => rows.length > 0 && <div key={i} className="card mt"><header><span className="t">Final evaluation · {m?.reused_eval ? "Best and latest" : i || latest ? "Latest" : "Best"} model</span><span className="m">{r.eval_files.join(", ")} · span level</span></header>
        <table><thead><tr><th>label</th><th>support</th><th>found</th><th>recall</th><th>precision</th><th>F1</th></tr></thead>
          <tbody>{rows.map((x) => <tr key={x.label} className={x.label === "all" ? "sel" : ""}><td className="mono">{x.label}</td><td className="mono">{x.support}</td><td className="mono">{x.found}</td>
            <td className="mono">{x.r}</td><td className="mono">{x.p}</td><td className="mono">{x.f1}</td></tr>)}</tbody></table></div>)}
      {r.loss.length > 1 && <div className="card mt"><div className="body"><Chart title="train loss by step" value={f(r.loss[r.loss.length - 1][1], 4)}><Spark pts={r.loss} color="#f2b441" /></Chart></div></div>}
    </>
  );
}

// ---------------------------------------------------------------- evaluation (notebook 04.5 B.6 / B.7)

const ERR_BG: Record<string, string> = { missed: "rgba(255,135,135,.28)", partial: "rgba(255,169,77,.3)", fp: "rgba(165,216,255,.25)", wrong: "rgba(255,192,120,.28)" };
const ERR_NAME: Record<string, string> = { missed: "missed PHI", partial: "masked in part", fp: "false positive", wrong: "wrong label" };
const f3 = (x: number | null | undefined) => (x == null ? "—" : x.toFixed(3));
const fcls = (x: number | null | undefined) => (x == null ? "dim" : x >= 0.9 ? "g" : x >= 0.7 ? "y" : "r");

/** an evaluation job: scores per dataset and label, the settings, the raw label counts, and every error in its text */
// the pipeline × dataset matrix: these numbers of each run's ALL row (leaked: fewer is better); all = not per label
type MCol = { key: string; label: string; title: string; lower?: boolean; all?: boolean };
const TCOLS: MCol[] = [
  { key: "P", label: "P", title: "precision over the tokens" }, { key: "R", label: "R", title: "recall over the tokens" }, { key: "F1", label: "F1", title: "F1 over the tokens" },
  { key: "macro_F1", label: "macro F1", title: "mean F1 of the labels, each label alike", all: true },
  { key: "PHI_F1", label: "PHI F1", title: "PHI or not: F1 of the tokens being PHI, whatever the label", all: true },
  { key: "leaked_tokens", label: "leaked", title: "leaked tokens: ground-truth PHI tokens no prediction touches", lower: true }];
const CCOLS: MCol[] = [
  { key: "P", label: "P", title: "precision: same label, any overlap" }, { key: "R", label: "R", title: "recall: same label, any overlap" },
  { key: "F1", label: "F1", title: "F1: same label, any overlap" },
  { key: "found", label: "found", title: "share of the ground-truth chunks masked at least in part, whatever the label" },
  { key: "leaked_chunks", label: "leaked", title: "ground-truth chunks of which nothing is masked", lower: true },
  { key: "leaked_tokens", label: "words", title: "leaked words: words of ground-truth chunks that stay readable, also in chunks masked in part", lower: true }];

/** rows = pipelines, a column group per dataset (P, R, F1, found, leaked) + all datasets (mean; leaked: total) */
function PipelineMatrix({ cols: MCOLS, unit, pipes, dsNames, cell, sel, onPick }: { pipes: string[]; dsNames: string[]; sel: number; cols: MCol[]; unit: string;
  cell: (pn: string, dn: string) => EvalDataset | undefined; onPick: (k: number) => void }) {
  const all = (x?: EvalDataset) => x?.scores[x.scores.length - 1] as any;
  const v = (pn: string, dn: string, key: string) => (all(cell(pn, dn))?.[key] ?? null) as number | null;
  const agg = (pn: string, key: string, lower?: boolean) => {
    // the datasets that have this score at all; a pipeline without one of them gets no overall value (it would look better than it is)
    const vs = dsNames.filter((dn) => pipes.some((q) => v(q, dn, key) != null)).map((dn) => v(pn, dn, key)) as number[];
    return !vs.length || vs.some((x) => x == null) ? null : lower ? vs.reduce((a, b) => a + b, 0) : vs.reduce((a, b) => a + b, 0) / vs.length;
  };
  const best = (vs: (number | null)[], lower?: boolean) => { const n = vs.filter((x): x is number => x != null); return n.length ? (lower ? Math.min(...n) : Math.max(...n)) : null; };
  const fmt = (x: number | null, lower?: boolean) => (x == null ? "—" : lower ? x.toLocaleString() : x.toFixed(3));
  const groups = [...dsNames.map((dn) => ({ dn, label: dn })), ...(dsNames.length > 1 ? [{ dn: "", label: "all datasets" }] : [])];
  return (
      <div style={{ overflowX: "auto" }}>
        <table className="cmp pm">
          <thead>
            <tr><th rowSpan={2}>pipeline</th>{groups.map((g) => {
              const x = g.dn ? cell(pipes[0], g.dn) : null;
              return <th key={g.label} colSpan={MCOLS.length} className="grp">{g.label}{x ? <span className="dim"> · {x.notes} notes · {all(x)?.support?.toLocaleString()} {unit}s</span> : !g.dn ? <span className="dim"> · mean (leaked: total)</span> : null}</th>; })}</tr>
            <tr>{groups.map((g) => MCOLS.map((m, i) => <th key={g.label + m.key} title={m.title} className={i === 0 ? "gs" : ""}>{m.label}</th>))}</tr>
          </thead>
          <tbody>{pipes.map((pn) => (
            <tr key={pn}><td className="mono">{pn}</td>
              {groups.map((g) => MCOLS.map((m, i) => {
                const x = g.dn ? cell(pn, g.dn) : undefined;
                const val = g.dn ? v(pn, g.dn, m.key) : agg(pn, m.key, m.lower);
                const b = best(pipes.map((q) => (g.dn ? v(q, g.dn, m.key) : agg(q, m.key, m.lower))), m.lower);
                return <td key={g.label + m.key} className={`mono ${i === 0 ? "gs" : ""} ${x ? "click" : ""} ${x && x.k === sel ? "on" : ""} ${val != null && val === b ? "g" : ""}`}
                  title={x ? `${pn} · ${g.dn}: ${m.title}` : val == null ? "not every dataset is done for this pipeline" : m.lower ? "total over the datasets" : "mean over the datasets"}
                  onClick={() => x && onPick(x.k)}>{fmt(val, m.lower)}</td>;
              }))}</tr>))}</tbody>
        </table>
      </div>
  );
}

const LEVEL = "deidflow.evalLevel";                        // tokens or chunks is kept; O and B- / I- are off in every report opened

/** token level: what sklearn's classification_report prints: the labels, PHI or not, or the labels before the map */
function TokenTable({ job, ds, title, mapped, o, bio }: { job: string; ds: EvalDataset; title: string; mapped: boolean; o: boolean; bio: boolean }) {
  const [which, setWhich] = useState<"labels" | "phi" | "raw">("labels");
  const w = which === "raw" && !mapped ? "labels" : which, r = ds.reports![w];
  const real = r.rows.filter((x) => x.support), only = r.rows.filter((x) => !x.support);
  const row = (x: (typeof r.rows)[0]) => (
    <tr key={x.label} className={x.support ? "" : "dim"}><td className="mono">{x.label}</td><td className="mono">{f3(x.P)}</td><td className="mono">{f3(x.R)}</td><td className="mono">{f3(x.F1)}</td>
      <td className="mono">{x.support.toLocaleString()}</td><td className="mono">{x.n_pred.toLocaleString()}</td><td className={`mono ${x.leaked_tokens ? "r" : "dim"}`}>{x.leaked_tokens?.toLocaleString() ?? "—"}</td></tr>);
  return (
    <div className="card mt">
      <header><span className="t">Classification report · {title}</span><span className="m">token level · {ds.all_tokens?.toLocaleString()} tokens</span><span className="spacer" />
        <span className="seg"><a className={w === "labels" ? "on" : ""} onClick={() => setWhich("labels")}>labels</a><a className={w === "phi" ? "on" : ""} onClick={() => setWhich("phi")}>PHI or not</a>
          {mapped && <a className={w === "raw" ? "on" : ""} title="the labels as the dataset and the pipeline have them" onClick={() => setWhich("raw")}>before the map</a>}</span>
        <a className="btn small" href={api.evalTokensCsvUrl(job, ds.k)} download title="every token with its ground-truth and predicted label (with the note's text: PHI)">⬇ tokens.csv</a></header>
      <div style={{ overflowX: "auto" }}>
        <table><thead><tr><th>label</th><th>precision</th><th>recall</th><th>F1</th><th title="ground-truth tokens">support</th><th title="tokens predicted as this label">predicted</th><th title="ground-truth tokens no prediction touches">leaked tokens</th></tr></thead>
          <tbody>{real.map(row)}
            {real.length > 1 && (["micro", "macro", "weighted"] as const).map((a) => { const v = r.averages[a]; return v && (
              <tr key={a} className="sel"><td className="mono">{a === "micro" && r.accuracy ? "accuracy" : `${a} avg`}</td><td className="mono">{f3(v.P)}</td><td className="mono">{f3(v.R)}</td><td className="mono">{f3(v.F1)}</td>
                <td className="mono">{v.support.toLocaleString()}</td><td className="dim" colSpan={2}>{a === "macro" ? "each label alike" : a === "weighted" ? "labels weighted by support" : "all tokens together"}</td></tr>); })}
            {only.map(row)}</tbody></table>
      </div>
      <div className="body note">as sklearn's classification_report over every token: a token gets the label of the predicted chunk that touches it, else O{w === "labels" && mapped ? " · labels after the map" : ""} · {o ? "O counts as a label, also in the averages" : "O is in no row and no average"}{bio ? " · B-X and I-X are two labels" : ""}
        {only.length > 0 && <> · dim rows: labels the pipeline predicts but the ground truth does not have; they are in no average (PHI or not counts them)</>}
        {ds.text_rebuilt && <> · CoNLL: its own tokens; the pipeline ran on the text rebuilt from them</>}</div>
    </div>
  );
}

export function EvalResults({ job, running }: { job: string; running: boolean }) {
  const [opts, setOpts0] = useState<EvalOpts>(() => ({ level: localStorage.getItem(LEVEL) === "chunk" ? "chunk" : "token", o: false, bio: false }));
  const setOpts = (v: Partial<EvalOpts>) => { const n = { ...opts, ...v }; setOpts0(n); if (v.level) localStorage.setItem(LEVEL, v.level); };
  const [d] = usePoll(() => api.evalReport(job, opts), running ? 5000 : 0, [job, running, opts.level, opts.o, opts.bio]);
  const [k, setK] = useState<number | null>(null);
  if (!d) return null;
  if (!d.datasets.length) return <div className="card mt"><div className="empty">{running ? "scores appear for each dataset as soon as it is done" : "no scores (the job ended before the first dataset was done)"}</div></div>;
  const pOf = (x: EvalDataset) => x.pipeline || d.pipeline?.name || "pipeline", dOf = (x: EvalDataset) => x.dataset || x.name;
  const pipes = [...new Set(d.datasets.map(pOf))], dsNames = [...new Set(d.datasets.map(dOf))];
  const cell = (pn: string, dn: string) => d.datasets.find((x) => pOf(x) === pn && dOf(x) === dn);
  const ds = d.datasets.find((x) => x.k === k) || d.datasets[0];
  const lm = Object.entries(d.label_map || {});
  const tok = d.level === "token", cols = tok ? TCOLS : CCOLS, unit = tok ? "token" : "chunk";
  const cmp: CmpProps = { cols: cols.filter((c) => !c.all), unit, dn: dOf(ds), dsNames, pipes, sel: ds.k, cell, onPick: setK,
    onDs: (dn) => { const x = cell(pOf(ds), dn) || d.datasets.find((y) => dOf(y) === dn); if (x) setK(x.k); } };
  return (
    <>
      <div className="card mt">
        <header><span className="t">Evaluation report</span>
          <span className="m" title={pipes.length > 1 ? "all labels (micro) · the best of each column in green (leaked: the fewest) · click a dataset's numbers for its report" : undefined}>{pipes.length} pipeline{pipes.length > 1 ? "s" : ""} × {dsNames.length} dataset{dsNames.length > 1 ? "s" : ""}{running ? " · the datasets done so far" : ""}{pipes.length > 1 ? " · all labels (micro) · best in green · click a dataset's numbers for its report" : ` · all labels (micro)${dsNames.length > 1 ? " · click one for its report" : ""}`}</span><span className="spacer" />
          <span className="seg"><a className={tok ? "on" : ""} title="every token of the notes: its label against the predicted one (sklearn's classification_report)" onClick={() => setOpts({ level: "token" })}>tokens</a>
            <a className={!tok ? "on" : ""} title="every entity: same label and any overlap" onClick={() => setOpts({ level: "chunk" })}>chunks</a></span>
          {tok && <><label className="evopt" title="count O (not PHI) as a label too: its own row, and in the averages"><input type="checkbox" checked={opts.o} onChange={(e) => setOpts({ o: e.target.checked })} />include O</label>
            <label className="evopt" title="count B-X and I-X as two labels: a token must also have the right tag"><input type="checkbox" checked={opts.bio} onChange={(e) => setOpts({ bio: e.target.checked })} />include B- / I-</label></>}
          <a className="btn small" href={api.evalXlsxUrl(job, opts)} download
            title="every table of this report in one workbook, tokens (with the options chosen here) and chunks: pipelines vs datasets, every run, per label and confusion matrices per dataset, classification report, raw labels, settings (numbers and labels only, no note text)">⬇ Excel</a></header>
        {pipes.length > 1 && <PipelineMatrix cols={cols} unit={unit} pipes={pipes} dsNames={dsNames} cell={cell} sel={ds.k} onPick={setK} />}
        {pipes.length === 1 && <div style={{ overflowX: "auto" }}>
        <table><thead><tr><th>dataset</th><th>notes</th><th title={`ground-truth ${unit}s`}>support</th>{cols.map((c) => <th key={c.key} title={c.title}>{c.label}</th>)}{!tok && <><th title="same start, end and label">F1 exact</th><th title="chunks of which a part stays readable">in part</th></>}</tr></thead>
          <tbody>{d.datasets.map((x) => { const a = x.scores[x.scores.length - 1] as any; return (
            <tr key={x.k} className={`click ${x.k === ds.k ? "sel" : ""}`} onClick={() => setK(x.k)}><td className="mono">{dOf(x)}</td><td className="mono">{x.notes}</td><td className="mono">{a.support.toLocaleString()}</td>
              {cols.map((c) => <td key={c.key} className={`mono ${c.lower ? (a[c.key] ? "r" : "g") : c.key === "F1" ? fcls(a.F1) : ""}`}>{c.lower ? a[c.key]?.toLocaleString() : f3(a[c.key])}</td>)}
              {!tok && <><td className="mono">{f3(a.F1_exact)}</td><td className={`mono ${a.partial_chunks ? "r" : "g"}`}>{a.partial_chunks}</td></>}</tr>); })}</tbody></table>
        </div>}
      </div>
      {[...new Map(d.datasets.filter((x) => x.kind === "preannotation").map((x) => [dOf(x), x])).values()].map((x) => (
        <div key={dOf(x)} className="need mt">⚠ <b>{dOf(x)}</b> is a pre-annotation: its ground truth was predicted{x.truth_by ? <> by <b>{x.truth_by}</b></> : " by a pipeline"}, not checked by hand. These scores say how much a pipeline agrees with it, not how right it is
          {x.truth_by && pipes.includes(x.truth_by) ? <>; {x.truth_by} is compared with its own predictions here, so its scores are near 1 whatever it does</> : null}.</div>))}
      {pipes.length > 1 && <LabelCompare {...cmp} />}
      {pipes.length > 1 && <ConfusionCompare {...cmp} />}
      {tok ? <TokenTable job={job} ds={ds} title={`${dOf(ds)}${pipes.length > 1 ? ` · ${pOf(ds)}` : ""}`} mapped={lm.length > 0 || !!d.ignore?.length} o={opts.o} bio={opts.bio} /> : <div className="card mt">
        <header><span className="t">Classification report · {dOf(ds)}{pipes.length > 1 ? ` · ${pOf(ds)}` : ""}</span><span className="m">chunk level · {ds.gold_chunks} ground-truth chunks · {ds.pred_chunks} predicted</span></header>
        <div style={{ overflowX: "auto" }}>
          <table><thead><tr><th>label</th><th title="ground-truth chunks">support</th><th title="share of the ground-truth chunks masked at least in part, whatever the label">found</th><th title="share of them with every letter and digit masked">fully masked</th>
            <th title="same label, any overlap">recall</th><th title="same label, any overlap">precision</th><th>F1</th><th title="same start, end and label">F1 exact</th><th title="predicted chunks">predicted</th>
            <th title="ground-truth chunks of which nothing is masked">leaked chunks</th><th title="chunks of which a part stays readable">in part</th><th title="words of ground-truth chunks with an unmasked letter or digit, of all their words">leaked words</th><th title="ground-truth characters no prediction covers">leaked chars</th></tr></thead>
            <tbody>{ds.scores.map((r) => (
              <tr key={r.label} className={r.label === "ALL" ? "sel" : ""}>
                <td className="mono">{r.label === "ALL" ? "micro avg (all)" : r.label}</td><td className="mono">{r.support}</td><td className="mono">{f3(r.found)}</td><td className="mono">{f3(r.masked)}</td><td className="mono">{f3(r.R)}</td>
                <td className="mono">{f3(r.P)}</td><td className={`mono ${r.label === "ALL" ? fcls(r.F1) : ""}`}>{f3(r.F1)}</td><td className="mono">{f3(r.F1_exact)}</td><td className="mono">{r.n_pred}</td>
                <td className={`mono ${r.leaked_chunks ? "r" : "dim"}`}>{r.leaked_chunks}</td><td className={`mono ${r.partial_chunks ? "r" : "dim"}`}>{r.partial_chunks}</td><td className={`mono ${r.leaked_tokens ? "r" : "dim"}`}>{r.leaked_tokens}<span className="dim"> / {r.tokens}</span></td><td className="mono">{r.leaked_chars}</td></tr>))}
              {ds.averages && (["macro", "weighted"] as const).map((a) => { const v = ds.averages![a]; return (
                <tr key={a} className="sel"><td className="mono">{a} avg</td><td className="mono">{v.support}</td><td className="dim">—</td><td className="dim">—</td><td className="mono">{f3(v.R)}</td>
                  <td className="mono">{f3(v.P)}</td><td className="mono">{f3(v.F1)}</td><td className="dim" colSpan={6}>{a === "macro" ? "each label alike" : "labels weighted by support"}</td></tr>); })}</tbody></table>
        </div>
        <div className="body note">labels after the map · recall / precision / F1: same label, any overlap · found and leaked: masked or not, whatever the label, also by labels that are not scored · a chunk masked in part counts as found, what stays readable of it as leaked words · macro / weighted: over the labels with ground truth{!!ds.neutral && ` · ${ds.neutral} predictions left out of precision: only ground truth that is not scored lies under them`}
          {ds.text_rebuilt && <> · CoNLL: the pipeline ran on the text rebuilt from its tokens (a space between tokens, an empty line between sentences)</>}</div>
      </div>}
      {pipes.length === 1 && ds.confusion && <Confusion c={ds.confusion} title={dOf(ds)} unit={unit} />}
      <div className="grid2e mt">
        <div className="card">
          <header><span className="t">Settings</span><span className="m">{pipes.length > 1 ? `${pipes.length} pipelines` : d.pipeline?.name} · {d.chunk_col}</span></header>
          <div className="body">
            <div className="kv">
              <span>pipeline{pipes.length > 1 ? "s" : ""}</span><span className="mono">{(d.pipelines || (d.pipeline ? [d.pipeline] : [])).map((x) => `${x.name} (${x.kind})`).join(" · ")}</span>
              <span>label map</span><span>{lm.length ? lm.map(([a, b]) => <span key={a} className="chip" style={{ marginRight: 4, display: "inline-block", marginBottom: 3 }}>{a} → {b}</span>) : <span className="dim">none</span>}</span>
              {(d.ignore || []).length > 0 && <><span>ignored</span><span className="mono">{(d.ignore || []).join(", ")}</span></>}
              <span>dataset</span><span className="mono" style={{ wordBreak: "break-all" }}>{ds.kind} · {ds.path}</span>
              <span>notes · time</span><span className="mono">{ds.notes} · {fmtDur(ds.seconds)}</span>
              {ds.output && <><span>predictions</span><span className="mono">data/preannotation/{ds.output}</span></>}
            </div>
          </div>
        </div>
        <div className="card">
          <header><span className="t">Raw labels · {dOf(ds)}</span><span className="m">chunks per label before the map</span></header>
          <div style={{ maxHeight: 300, overflow: "auto" }}>
            <table><thead><tr><th>raw label</th><th>ground truth</th><th>pipeline</th><th>scored as</th></tr></thead>
              <tbody>{[...new Set([...Object.keys(ds.raw_gold), ...Object.keys(ds.raw_pred)])].sort().map((l) => {
                const to = (d.ignore || []).includes(l) || (d.ignore || []).includes(d.label_map?.[l] || "") ? "ignored" : d.label_map?.[l] === "O" ? "not scored" : d.label_map?.[l] || l;
                return <tr key={l}><td className="mono">{l}</td><td className="mono">{ds.raw_gold[l] ?? <span className="dim">–</span>}</td>
                  <td className="mono">{ds.raw_pred[l] ?? <span className="dim">–</span>}</td>
                  <td className={`mono ${to === "ignored" || to === "not scored" ? "dim" : to !== l ? "b" : ""}`}>{to}</td></tr>; })}</tbody></table>
          </div>
        </div>
      </div>
      <div className="mt"><EvalErrors job={job} ds={ds} /></div>
    </>
  );
}

/** the dataset picker of the per-label and confusion views (they show one dataset at a time) */
function DsSeg({ dn, dsNames, onDs }: { dn: string; dsNames: string[]; onDs: (dn: string) => void }) {
  return dsNames.length > 1 ? <div className="dspick" title="dataset"><span className="dim">dataset</span><Select value={dn} options={dsNames} onChange={onDs} /></div> : null;
}

const AVGS = ["macro", "weighted"] as const;
type CmpProps = { cols: MCol[]; unit: string; dn: string; dsNames: string[]; pipes: string[]; sel: number;
  cell: (pn: string, dn: string) => EvalDataset | undefined; onPick: (k: number) => void; onDs: (dn: string) => void };

/** one dataset, every pipeline: labels as rows, a column group per pipeline (P, R, F1, found, leaked) */
function LabelCompare({ cols: MCOLS, unit, dn, dsNames, pipes, sel, cell, onPick, onDs }: CmpProps) {
  const runs = pipes.map((pn) => cell(pn, dn));
  const first = runs.find(Boolean);
  const labels = [...new Set(runs.flatMap((x) => (x?.scores || []).map((r) => r.label)))].filter((l) => l !== "ALL");
  const sup = (l: string) => Math.max(...runs.map((x) => x?.scores.find((r) => r.label === l)?.support ?? 0));
  labels.sort((a, b) => sup(b) - sup(a) || a.localeCompare(b));
  const isAvg = (l: string) => (AVGS as readonly string[]).includes(l);
  const val = (x: EvalDataset | undefined, l: string, key: string): number | null => {
    if (!x) return null;
    if (isAvg(l)) return ((x.averages?.[l as "macro"] as any)?.[key] ?? null);
    return ((x.scores.find((r) => r.label === l) as any)?.[key] ?? null);
  };
  const support = (l: string) => (isAvg(l) ? first?.averages?.[l as "macro"]?.support : sup(l));
  const best = (vs: (number | null)[], lower?: boolean) => { const n = vs.filter((x): x is number => x != null); return n.length ? (lower ? Math.min(...n) : Math.max(...n)) : null; };
  const rows = [...labels, ...(first?.averages ? AVGS : [])];           // all labels together: in Pipelines vs datasets
  return (
    <div className="card mt">
      <header><span className="t">Per label · {dn}</span><span className="m">labels × pipelines · the best of each label in green (leaked: the fewest) · click a pipeline for its report</span><span className="spacer" />
        <DsSeg dn={dn} dsNames={dsNames} onDs={onDs} /></header>
      <div style={{ overflow: "auto", maxHeight: 560 }}>
        <table className="cmp pm">
          <thead>
            <tr><th rowSpan={2} className="stick">label</th><th rowSpan={2} title={`ground-truth ${unit}s`}>support</th>{pipes.map((pn, i) => { const x = runs[i]; return (
              <th key={pn} colSpan={MCOLS.length} className={`grp ${x ? "click" : ""} ${x && x.k === sel ? "on" : ""}`}
                title={x ? `${pn} · ${dn}: show its classification report below` : `${pn} did not run on ${dn}`} onClick={() => x && onPick(x.k)}>{pn}</th>); })}</tr>
            <tr>{pipes.map((pn) => MCOLS.map((m, i) => <th key={pn + m.key} title={m.title} className={i === 0 ? "gs" : ""}>{m.label}</th>))}</tr>
          </thead>
          <tbody>{rows.map((l) => (
            <tr key={l} className={isAvg(l) ? "sel" : ""}>
              <td className="mono stick">{isAvg(l) ? `${l} avg` : l}</td><td className="mono dim">{support(l) ?? "—"}</td>
              {runs.map((x, i) => MCOLS.map((m, j) => {
                const v = val(x, l, m.key), b = best(runs.map((y) => val(y, l, m.key)), m.lower);
                const na = isAvg(l) && !["P", "R", "F1"].includes(m.key);
                return <td key={pipes[i] + m.key} className={`mono ${j === 0 ? "gs" : ""} ${x && x.k === sel ? "on" : ""} ${!na && v != null && v === b && (m.lower || v > 0) ? "g" : ""} ${na ? "dim" : ""}`}
                  title={`${pipes[i]} · ${l}: ${m.title}`}>{na ? "" : v == null ? "—" : m.lower ? v.toLocaleString() : v.toFixed(3)}</td>;
              }))}</tr>))}</tbody>
        </table>
      </div>
      <div className="body note">{unit === "token" ? "labels after the map · P / R / F1 over the tokens · leaked: ground-truth tokens no prediction touches · macro / weighted: over the labels with ground truth" : "labels after the map · P / R / F1: same label, any overlap · found: share of the ground-truth chunks masked at least in part, whatever the label · leaked: chunks of which nothing is masked · words: their words that stay readable, also in chunks masked in part · macro / weighted: P, R, F1 over the labels with ground truth"}</div>
    </div>
  );
}

/** confusion matrix (tokens or chunks): rows = ground truth, columns = predicted; column "missed" = no prediction touches it,
 *  row "false positive" = a prediction with no ground truth under it */
function Confusion({ c, title, unit }: { c: { labels: string[]; matrix: number[][] }; title: string; unit: string }) {
  const [pct, setPct] = useState(false);
  const name = (l: string, col: boolean) => (l === "O" ? (col ? "missed" : "false positive") : l);
  const rowSum = c.matrix.map((r) => r.reduce((a, b) => a + b, 0));
  const max = Math.max(1, ...c.matrix.flatMap((r, i) => r.map((v, j) => (i === j ? 0 : v))));
  return (
    <div className="card mt">
      <header><span className="t">Confusion matrix · {title}</span><span className="m">rows: ground truth · columns: predicted · {unit} level, after the map</span><span className="spacer" />
        <span className="seg"><a className={!pct ? "on" : ""} onClick={() => setPct(false)}>counts</a><a className={pct ? "on" : ""} onClick={() => setPct(true)}>row %</a></span></header>
      <div style={{ overflow: "auto", maxHeight: 520 }}>
        <table className="cm"><thead><tr><th>truth ↓ · predicted →</th>{c.labels.map((l) => <th key={l} className={l === "O" ? "o" : ""} title={name(l, true)}>{name(l, true)}</th>)}<th>total</th></tr></thead>
          <tbody>{c.matrix.map((r, i) => c.labels[i] === "not scored" ? null : (
            <tr key={c.labels[i]}><th className={c.labels[i] === "O" ? "o" : ""}>{name(c.labels[i], false)}</th>
              {r.map((v, j) => {
                const diag = i === j && c.labels[i] !== "O", share = rowSum[i] ? v / rowSum[i] : 0;
                const bg = !v ? undefined : diag ? `rgba(63, 214, 143, ${0.12 + 0.5 * share})` : `rgba(240, 100, 90, ${0.1 + 0.55 * (v / max)})`;
                return <td key={j} style={{ background: bg }} title={`${name(c.labels[i], false)} → ${name(c.labels[j], true)}: ${v} (${(100 * share).toFixed(1)}% of the row)`}
                  className={v ? "" : "dim"}>{v ? (pct ? `${(100 * share).toFixed(0)}%` : v) : "·"}</td>;
              })}<td className="dim">{rowSum[i]}</td></tr>))}</tbody></table>
      </div>
      <div className="body note">{unit === "token" ? "diagonal (green): the same label · off the diagonal (red): another label · column missed: a PHI token predicted as O, or as a label mapped to O (masked, so not leaked) · row false positive: an O token predicted as PHI" : "diagonal (green): a ground-truth chunk the pipeline labelled the same · off the diagonal (red): labelled as another label (the one overlapping it most) · column missed: no prediction touches it · row false positive: a prediction with no ground truth under it"}</div>
    </div>
  );
}

/** one dataset, every pipeline's confusion matrix side by side: shared ground-truth rows (one label order for all),
 *  a column group per pipeline; one colour scale for all of them */
function ConfusionCompare({ unit, dn, dsNames, pipes, sel, cell, onPick, onDs }: CmpProps) {
  const [pct, setPct] = useState(false);
  const runs = pipes.map((pn) => cell(pn, dn));
  const cms = runs.map((x) => x?.confusion);
  const tot: Record<string, number> = {};
  cms.forEach((c) => c?.labels.forEach((a, i) => c.labels.forEach((b, j) => { tot[a] = (tot[a] || 0) + c.matrix[i][j]; tot[b] = (tot[b] || 0) + c.matrix[i][j]; })));
  const cols = Object.keys(tot).filter((l) => l !== "O").sort((a, b) => Number(a === "not scored") - Number(b === "not scored") || tot[b] - tot[a] || a.localeCompare(b)).concat("O");
  const at = (c: EvalDataset["confusion"], a: string, b: string) => { if (!c) return 0; const i = c.labels.indexOf(a), j = c.labels.indexOf(b); return i < 0 || j < 0 ? 0 : c.matrix[i][j]; };
  const rowSum = (c: EvalDataset["confusion"], a: string) => cols.reduce((s, b) => s + at(c, a, b), 0);
  const gold = (a: string) => Math.max(...cms.map((c) => rowSum(c, a)));
  const rows = cols.filter((a) => a === "O" || gold(a) > 0);   // labels only some pipeline predicts: a column, no row
  const max = Math.max(1, ...cms.flatMap((c) => rows.flatMap((a) => cols.map((b) => (a === b ? 0 : at(c, a, b))))));
  const name = (l: string, col: boolean) => (l === "O" ? (col ? "missed" : "false positive") : l);
  if (!cms.some(Boolean)) return null;
  return (
    <div className="card mt">
      <header><span className="t">Confusion matrices · {dn}</span><span className="m">rows: ground truth · a column group per pipeline: predicted · {unit} level, after the map · click a pipeline for its report</span><span className="spacer" />
        <DsSeg dn={dn} dsNames={dsNames} onDs={onDs} />
        <span className="seg"><a className={!pct ? "on" : ""} onClick={() => setPct(false)}>counts</a><a className={pct ? "on" : ""} onClick={() => setPct(true)}>row %</a></span></header>
      <div style={{ overflowX: "auto" }}>
        <table className="cm cc">
          <thead>
            <tr><th rowSpan={2} className="stick">truth ↓ · predicted →</th><th rowSpan={2} title={`ground-truth ${unit}s`}>gold</th>
              {pipes.map((pn, i) => { const x = runs[i], c = cms[i]; return (
                <th key={pn} colSpan={cols.length} className={`grp gs ${x ? "click" : ""} ${x && x.k === sel ? "on" : ""}`} onClick={() => x && onPick(x.k)}
                  title={x ? `${pn} · ${dn}: show its classification report below` : `${pn} did not run on ${dn}`}>{pn}
                  {c && <div className="dim">missed {rows.filter((a) => a !== "O").reduce((s, a) => s + at(c, a, "O"), 0)} · false positives {rowSum(c, "O")}</div>}</th>); })}</tr>
            <tr>{pipes.map((pn) => cols.map((l, j) => <th key={pn + l} className={`v ${l === "O" ? "o" : ""} ${j === 0 ? "gs" : ""}`} title={name(l, true)}><span>{name(l, true)}</span></th>))}</tr>
          </thead>
          <tbody>{rows.map((a) => (
            <tr key={a}><th className={`stick ${a === "O" ? "o" : ""}`}>{name(a, false)}</th><td className="dim">{a === "O" ? "" : gold(a)}</td>
              {cms.map((c, i) => cols.map((b, j) => {
                const v = at(c, a, b), rs = rowSum(c, a), share = rs ? v / rs : 0, diag = a === b && a !== "O";
                const bg = !v ? undefined : diag ? `rgba(63, 214, 143, ${0.12 + 0.5 * share})` : `rgba(240, 100, 90, ${0.1 + 0.55 * (v / max)})`;
                return <td key={pipes[i] + b} style={{ background: bg }} className={`${j === 0 ? "gs" : ""} ${v ? "" : "dim"}`}
                  title={c ? `${pipes[i]}: ${name(a, false)} → ${name(b, true)}: ${v} (${(100 * share).toFixed(1)}% of the row)` : `${pipes[i]} did not run on ${dn}`}>
                  {!c ? "–" : v ? (pct ? `${(100 * share).toFixed(0)}%` : v) : "·"}</td>;
              }))}</tr>))}</tbody>
        </table>
      </div>
      <div className="body note">{unit === "token" ? "diagonal (green): the same label · off the diagonal (red): another label · column missed: a PHI token predicted as O, or as a label mapped to O (masked, so not leaked) · row false positive: an O token predicted as PHI · row %: of that pipeline's row" : "diagonal (green): a ground-truth chunk the pipeline labelled the same · off the diagonal (red, one scale for every pipeline): labelled as another label (the one overlapping it most) · column missed: no prediction touches it · row false positive: a prediction with no ground truth under it · row %: of that pipeline's row"}</div>
    </div>
  );
}

function EvalErrors({ job, ds }: { job: string; ds: { k: number; name: string; errors: Record<string, number> } }) {
  const [status, setStatus] = useState("missed");
  const [label, setLabel] = useState("");
  const [q, setQ] = useState("");
  const [page, setPage] = useState(0);
  const [r] = usePoll(() => api.evalErrors(job, ds.k, { status, label, q, offset: page * 200, limit: 200 }), 0, [job, ds.k, status, label, q, page]);
  const labels = Object.keys(r?.counts.label || {}).sort();
  return (
    <div className="card">
      <header><span className="t">Errors · {ds.name}</span><span className="m">chunks</span>
        <span className="seg">{["missed", "partial", "fp", "wrong", ""].map((s) => (
          <a key={s || "all"} className={status === s ? "on" : ""} onClick={() => { setStatus(s); setPage(0); }}>
            {s ? ERR_NAME[s] : "all"} {s ? ds.errors[s] ?? 0 : Object.values(ds.errors).reduce((a, b) => a + b, 0)}</a>))}</span>
        <span className="spacer" />
        <select className="in" style={{ width: 150 }} value={label} onChange={(e) => { setLabel(e.target.value); setPage(0); }}>
          <option value="">every label</option>{labels.map((l) => <option key={l} value={l}>{l} ({r?.counts.label[l]})</option>)}</select>
        <input className="in" style={{ width: 160 }} placeholder="text or note id…" value={q} onChange={(e) => { setQ(e.target.value); setPage(0); }} />
        <a className="btn small" href={api.evalErrorsCsvUrl(job, ds.k)} download>⬇ errors.csv</a></header>
      <div style={{ maxHeight: 520, overflow: "auto" }}>
        {r && !r.total && <div className="empty g">none{status ? ` (${ERR_NAME[status]})` : ""}</div>}
        <table><tbody>{(r?.rows || []).map((e, i) => (
          <tr key={i}>
            <td className="nw"><span className="pill" style={{ background: ERR_BG[e.status], color: "var(--text)" }}>{ERR_NAME[e.status]}</span></td>
            <td className="mono nw" title={e.raw_label !== e.label ? `raw label ${e.raw_label}` : undefined}>{e.label}{e.raw_label !== e.label && <span className="dim"> ({e.raw_label})</span>}</td>
            <td className="mono" style={{ fontSize: 11.5 }}><span className="muted">{e.left.replace(/\n/g, "⏎")}</span>
              <span style={{ background: ERR_BG[e.status], borderRadius: 3, padding: "0 2px" }}>{e.text.replace(/\n/g, "⏎")}</span>
              <span className="muted">{e.right.replace(/\n/g, "⏎")}</span>
              {e.other && (e.status === "partial" ? <div className="r" style={{ fontSize: 11 }}>still readable: {e.other}</div> : <div className="dim" style={{ fontSize: 11 }}>ground truth here: {e.other}</div>)}</td>
            <td className="mono dim nw">{e.source}</td>
            <td className="mono dim nw">doc {e.doc_id}</td></tr>))}</tbody></table>
        {r && r.total > (page + 1) * 200 && <div className="body"><button className="btn small" onClick={() => setPage(page + 1)}>next 200 → ({r.total} in all)</button></div>}
        {page > 0 && <div className="body"><button className="btn small" onClick={() => setPage(page - 1)}>← previous</button></div>}
      </div>
      <div className="body note">missed = a ground-truth chunk of which nothing is masked · masked in part = some of it stays readable · false positive = a prediction with no ground truth under it · wrong label = it overlaps ground truth of other labels only</div>
    </div>
  );
}
