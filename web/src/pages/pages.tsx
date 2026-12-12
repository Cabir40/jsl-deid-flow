import { GuardNote, otherUploads, StageUploads } from "../components/upload";
import { useEffect, useMemo, useState } from "react";
import { RuleModels } from "../components/rules";
import { api, type InputSpec, type Job } from "../api";
import { JobDetail, JobsTable, PreannotationBrowser } from "../components/jobs";
import { Chart, Picks, Pill, ProgressBar, Select, Spark, TextIn, useApp } from "../components/ui";
import { FieldInput } from "../components/fields";
import { handed, PipelineModels } from "../components/pipelines";
import { conllName, defaults, predictionField, KIND_COLOR, KIND_LABEL, shown, stageFields, stageOfJob, stagePage, type Field } from "../stages";
import { fmtDur, isToday, usePoll } from "../util";

// ---------------------------------------------------------------- overview
function RunningCard({ name }: { name: string }) {
  const { go } = useApp();
  const [j] = usePoll(() => api.job(name, 14), 3000, [name]);
  if (!j) return <div className="card"><div className="empty">loading…</div></div>;
  const res = j.resources || [], last = res[res.length - 1], m = j.metrics;
  return (
    <div className="card">
      <header><Pill status={j.status} /><span className="t link" onClick={() => go(`#/jobs/${j.name}`)}>{j.label || j.name}</span><span className="spacer" /><span className="m">{fmtDur(j.duration)}</span></header>
      <div className="body">
        <ProgressBar p={j.progress} status={j.status} />
        <div className="charts">
          <Chart title="job CPU · cores" value={last?.job_cores.toFixed(1) ?? "—"}><Spark pts={res.map((r) => [r.t, r.job_cores])} color="#f2b441" /></Chart>
          <Chart title="job RAM · GB" value={last?.job_ram_gb.toFixed(1) ?? "—"}><Spark pts={res.map((r) => [r.t, r.job_ram_gb])} color="#5aa9f2" /></Chart>
          {m && m.loss.length > 1
            ? <Chart title="train loss" value={m.loss[m.loss.length - 1][1].toFixed(3)}><Spark pts={m.loss} color="#3fd68f" /></Chart>
            : <Chart title="machine CPU %" value={last ? `${last.cpu_pct.toFixed(0)}%` : "—"}><Spark pts={res.map((r) => [r.t, r.cpu_pct])} color="#a58bf5" max={100} /></Chart>}
        </div>
        <pre className="tail mt">{(j.log || "").split("\n").slice(-6).join("\n") || "(no output yet)"}</pre>
      </div>
    </div>
  );
}

export function Overview() {
  const { jobs, go } = useApp();
  const running = (jobs || []).filter((j) => j.status === "running");
  const today = (jobs || []).filter((j) => isToday(j.started));
  const lastAudit = (jobs || []).find((j) => j.step === "audit" && j.status === "done");
  const stopped = (jobs || []).filter((j) => j.status === "stopped" && j.step === "prediction");
  return (
    <div className="scroll">
      <div className="head"><h1>Overview</h1><span className="sub">{new Date().toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" })} · refreshes every 4 s</span></div>
      <div className="stats">
        <div className="stat"><div className="k">running</div><div className="v y">{running.length}</div></div>
        <div className="stat"><div className="k">done today</div><div className="v g">{today.filter((j) => j.status === "done").length}</div></div>
        <div className="stat"><div className="k">failed today</div><div className="v r">{today.filter((j) => j.status === "failed").length}</div></div>
        <div className="stat"><div className="k">stopped pre-annotations</div><div className="v">{stopped.length}<small>resumable</small></div></div>
        <div className="stat"><div className="k">last audit</div><div className="v" style={{ fontSize: 15, marginTop: 7 }}>{lastAudit?.result || "—"}</div></div>
      </div>
      {running.length > 0
        ? <div className="grid2e">{running.slice(0, 4).map((j) => <RunningCard key={j.name} name={j.name} />)}</div>
        : <div className="card"><div className="empty">No job running. Start one from the Flow, or from a stage page.</div></div>}
      <div className="card mt">
        <header><span className="t">Jobs</span><span className="m">newest first · click to open</span><span className="spacer" /><span className="link mono" onClick={() => go("#/jobs")}>all jobs →</span></header>
        <JobsTable jobs={jobs ? jobs.slice(0, 15) : null} onPick={(n) => go(`#/jobs/${n}`)} />
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- one stage: form + jobs
export function StagePage({ stage, item = "" }: { stage: string; item?: string }) {
  const { cfg, cat, toast, reloadJobs } = useApp();
  const spec = cfg?.stages[stage];
  const [params, setParams] = useState<Record<string, any>>({});
  const [inputs, setInputs] = useState<Record<string, string[]>>({});
  const [sel, setSel] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [all, reload] = usePoll(() => api.jobs(spec?.step || stage), 3000, [stage, spec?.step]);
  const [gone, setGone] = useState<string[]>([]);          // deleted just now: not in the list read before
  const onGone = (n: string[]) => { setGone((g) => [...g, ...n]); setSel((s) => (s && n.includes(s) ? null : s)); reload(); };
  const jobs = useMemo(() => all && all.filter((j) => !gone.includes(j.name) && j.step === (spec?.step || stage) && (spec?.hidden || stageOfJob(cfg, j) === stage) && (!item || j.params?.output === item)), [all, cfg, spec, stage, item, gone]);   // only this stage's
  useEffect(() => { const g = handed(stage); setParams({ ...defaults(stage, cfg), ...g.params }); setInputs(g.inputs || {}); setSel(null); }, [stage, cfg?.path]);   // eslint-disable-line
  useEffect(() => { setSel(null); }, [item]);
  useEffect(() => { if (!sel && jobs?.length) setSel(jobs[0].name); }, [jobs, sel]);
  if (!cfg || !spec) return <div className="scroll"><div className="empty">loading…</div></div>;
  const page = stagePage(cfg, stage)!;
  const generator = stage === "conll_generator";
  const local = generator && params.local_path !== undefined;
  const start = () => {
    setBusy(true);
    api.startStage(stage, { inputs: local ? {} : inputs, params: formParams })
      .then((j) => { toast(`started ${j.name}`, "ok"); setSel(j.name); reload(); reloadJobs(); })
      .catch((e) => toast(e.message, "err")).finally(() => setBusy(false));
  };
  const picked = Object.values(inputs).flat();
  const fields = stageFields(cfg, stage).filter((f) => shown(f, params, picked.map((id) => id.split(":")[1])));
  const first = (cat || []).find((x) => x.id === picked[0]);
  const suggested = generator ? conllName(local ? params.local_path : first?.path || first?.ref || "") : "";
  const formParams = generator && params.output === "" ? { ...params, output: suggested } : params;
  const field = (f: Field) => {
    if (stage === "prediction" && f.key === "output")
      f = predictionField(f, params, picked.flatMap((id) => (cat || []).filter((a) => a.id === id)));
    const output = generator && f.key === "output";
    return <FieldInput key={f.key} f={output && suggested ? { ...f, placeholder: suggested } : f} params={formParams}
      art={first ? { kind: first.kind, ref: first.ref, source: first.source } : null}
      onChange={(v) => setParams({ ...params, [f.key]: output && !v ? null : v })} />;
  };
  const list = (i: InputSpec) => (
    <div className="field" key={i.key}>
      <div className="lblrow"><label>{i.key}{i.role ? ` (${i.role})` : ""} · {i.kinds.map((k) => KIND_LABEL[k]).join(" / ")}{i.min === 0 ? " · optional" : ""}</label>
        <StageUploads stage={stage} kinds={i.kinds} onDone={(kind, name) => { const id = `${kind === "rule_based" ? "app" : "config"}:${kind}:${name}`;
          setInputs((v) => ({ ...v, [i.key]: i.max > 1 ? [...(v[i.key] || []), id] : [id] })); }} /></div>
      <Picks items={(cat || []).filter((a) => i.kinds.includes(a.kind) && (a.exists !== false))} value={inputs[i.key] || []}
        multi={i.max > 1} clear={i.min === 0} onChange={(v) => setInputs({ ...inputs, [i.key]: v })} />
    </div>);
  return (
    <div className="scroll">
      <div className="head"><h1><span className="dim">{cfg.groups?.find((g) => g.key === spec.group)?.label} ·</span> {page.title}</h1><span className="sub">{page.blurb}</span></div>
      {spec.step === "rule_based" && spec.rule_type ? <RuleModels type={spec.rule_type} jobs={jobs} onJob={(n) => { setSel(n); reload(); }} /> :
      stage === "custom_pipeline" ? <PipelineModels item={item} jobs={jobs} onJob={(n) => { setSel(n); reload(); }} /> :
      <div className="card">
        <header><span className="t">New {spec.label.toLowerCase()} job</span><span className="m">or add it to the Flow</span><span className="spacer" />
          <StageUploads stage={stage} kinds={otherUploads(spec)} onDone={() => {}} />
          <button className="btn primary" disabled={busy} onClick={start}>▶ Start</button></header>
        <div className="body">
          {spec.uploads?.includes("guard") && <GuardNote />}
          {generator && <div className="uploads" style={{ marginBottom: 10 }}>
            <button className={`btn small ${!local ? "primary" : ""}`} aria-pressed={!local}
              onClick={() => { const { local_path, ...rest } = params; setParams(rest); }}>Library or upload</button>
            <button className={`btn small ${local ? "primary" : ""}`} aria-pressed={local}
              onClick={() => setParams({ ...params, local_path: params.local_path ?? "" })}>Local path</button>
          </div>}
          {local ? <div className="field">
            <label>JSON file on the app server</label>
            <TextIn value={params.local_path} placeholder="/home/user/data/result_v5.json" onChange={(local_path) => setParams({ ...params, local_path })} />
          </div> : <div className="form" style={{ gridTemplateColumns: `repeat(${Math.max(1, Math.min(3, spec.inputs.length))}, minmax(0, 1fr))` }}>{spec.inputs.map(list)}</div>}
          <div className="form mt">{fields.map(field)}</div>
          {stage === "prediction" && <div className="note mt">Spark (config.yaml): master {cfg.spark["spark.master"]} · driver memory {cfg.spark["spark.driver.memory"]} · ONNX threads {cfg.spark["spark.jsl.settings.onnx.intraOpNumThreads"]} · partitions per batch {cfg.repartition}{params.split !== "all" && cfg.split?.stratify ? ` · the split is stratified by ${cfg.split.stratify}` : ""}</div>}
          {stage === "train_bert" && <div className="note mt">Automatic CPU threads (0) uses half the vCPUs ({Math.max(1, Math.floor(cfg.cpus / 2))} here). Run one training job at a time.</div>}
        </div>
      </div>}
      <div className="card mt"><header><span className="t">{spec.step === "rule_based" || stage === "custom_pipeline" ? "Builds" : "Jobs"}</span><span className="m">{item || `${spec.label} only`} · {jobs?.length ?? "…"}</span></header>
        <JobsTable key={stage} jobs={jobs} sel={sel} onPick={setSel} onGone={onGone} onChange={reload} /></div>
      {sel && <div className="mt"><JobDetail key={sel} name={sel} onGone={onGone} /></div>}
      {stage === "prediction" && <PreannotationBrowser />}
    </div>
  );
}

// ---------------------------------------------------------------- all jobs
export function JobsPage({ name }: { name?: string }) {
  const { jobs, go, cfg } = useApp();
  const [step, setStep] = useState("all");
  const [fav, setFav] = useState(false);
  const [gone, setGone] = useState<string[]>([]);
  const here = useMemo(() => (jobs || []).filter((j: Job) => !gone.includes(j.name)), [jobs, gone]);
  const shown = useMemo(() => here.filter((j: Job) => (step === "all" || j.step === step) && (!fav || j.pinned)), [here, step, fav]);
  const onGone = (n: string[]) => { setGone((g) => [...g, ...n]); if (name && n.includes(name)) go("#/jobs"); };
  return (
    <div className="scroll">
      <div className="head"><h1>All jobs</h1><span className="sub">runs/ · {jobs ? here.length : "…"} jobs</span></div>
      <div className="card">
        <header><span className="t">Jobs</span><span className="spacer" />
          <span className="seg"><a className={!fav ? "on" : ""} onClick={() => setFav(false)}>all</a><a className={fav ? "on" : ""} onClick={() => setFav(true)}>★ favorites {here.filter((j) => j.pinned).length}</a></span><div style={{ width: 180 }}>
          <Select value={step} options={["all", ...new Set(Object.values(cfg?.stages || {}).map((s) => s.step)), "flow_run", "build_many", "pipeline_try", "pipeline_notebook", "notebook", "fetch", "update_libs"]} onChange={setStep} /></div></header>
        <div style={{ maxHeight: name ? 300 : undefined, overflow: "auto" }}><JobsTable jobs={jobs ? shown : null} sel={name} onPick={(n) => go(`#/jobs/${n}`)} onGone={onGone} empty={fav ? "No favorites here yet: click ☆ next to a job." : undefined} /></div>
      </div>
      {name && <div className="mt"><JobDetail key={name} name={name} onGone={onGone} /></div>}
    </div>
  );
}

// ---------------------------------------------------------------- data & models
export function DataPage() {
  const { cat, cfg } = useApp();
  const kinds = cfg?.kinds || [];
  return (
    <div className="scroll">
      <div className="head"><h1>Data &amp; models</h1><span className="sub">config.yaml entries + what is in the app home's models/ and data/</span></div>
      {kinds.map((k) => {
        const items = (cat || []).filter((a) => a.kind === k);
        return (
          <div className="card mt" key={k}>
            <header><span className="t" style={{ color: KIND_COLOR[k] }}>{KIND_LABEL[k] || k}</span><span className="m">{items.length}</span></header>
            {!items.length ? <div className="empty">none</div> :
              <table><thead><tr><th>name</th><th>from</th><th>found</th><th>detail</th><th>path</th></tr></thead>
                <tbody>{items.map((a) => (
                  <tr key={a.id}><td className="mono">{a.ref}</td><td>{a.source === "app" ? "app output" : "config.yaml"}</td>
                    <td>{a.exists === false ? <span className="r">✗ missing</span> : <span className="g">✓</span>}</td>
                    <td className="muted">{a.detail}</td><td className="mono muted"><div className="ell" style={{ maxWidth: 520 }} title={a.path || ""}>{a.path || "—"}</div></td></tr>))}
                </tbody></table>}
          </div>);
      })}
    </div>
  );
}
