import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { api, type NbCell, type PTemplate, type PipeDef, type PipeInfo, type PStage } from "../api";
import { fillPicks, pipelineProblems } from "../pipeline";
import { defaults, KIND_COLOR, KIND_LABEL } from "../stages";
import { fmtTime, usePoll } from "../util";
import { ExampleResult, Fold } from "./example";
import { NbCells } from "./notebook";
import { PipelineEditor } from "./pipeline";
import { Modal, Select, TextIn, useApp } from "./ui";
import { StageUploads } from "./upload";

// ---------------------------------------------------------------- what the browser keeps: unsaved work, one page handing work to another
const KEY = "deidflow.custom_pipeline", PAGE = "#/stage/custom_pipeline";
const read = (k: string, s: Storage = localStorage): any => { try { return JSON.parse(s.getItem(k) || "null"); } catch { return null; } };
const write = (k: string, v: any, s: Storage = localStorage) => { try { if (v == null) s.removeItem(k); else s.setItem(k, JSON.stringify(v)); } catch { /* no storage */ } };
const draftKey = (item: string) => `${KEY}:${item}`;
/** a stage page started with inputs another page chose (Compare) */
export const handed = (stage: string): { inputs?: Record<string, string[]>; params?: Record<string, any> } => {
  const h = read("deidflow.hand", sessionStorage);
  if (h?.stage !== stage) return {};
  write("deidflow.hand", null, sessionStorage);
  return h;
};
/** without the empty parts, to compare two (server/pipelines.py clean) */
const clean = (v: any): any => Array.isArray(v) ? v.map(clean) : v && typeof v === "object"
  ? Object.fromEntries(Object.entries(v).filter(([k]) => k !== "args" && k !== "pick").map(([k, x]) => [k, clean(x)] as const).filter(([, x]) => !(x == null || x === "" || (typeof x === "object" && !Object.keys(x).length))).sort(([a], [b]) => (a < b ? -1 : 1))) : v;
const same = (a: PipeDef, b: PipeDef) => JSON.stringify(clean(a)) === JSON.stringify(clean(b));

const STATE: Record<string, { label: string; cls: string; hint: string }> = {
  new: { label: "not built yet", cls: "y", hint: "saved, never built: Build makes the pipeline" },
  built: { label: "✓ built", cls: "g", hint: "the pipeline is built from these stages" },
  edited: { label: "edited since its build", cls: "y", hint: "the built pipeline still has the earlier stages: build it again" },
  older: { label: "a model changed", cls: "y", hint: "a model it uses was changed after the build: build it again to use the new one" },
};

// ---------------------------------------------------------------- the list
/** the Custom Pipeline page: every custom pipeline with its status (item ""), or the editor of one (item = its name, "new" = a new one) */
export function PipelineModels({ item, jobs, onJob }: { item: string; jobs: { name: string; status: string }[] | null; onJob: (name: string) => void }) {
  const { cat, go } = useApp();
  const sig = `${(jobs || []).map((j) => j.name + j.status).join()}|${(cat || []).length}`;
  const [r, reload] = usePoll(api.pipes, 4000, [sig, item]);
  const [t, reloadT] = usePoll(api.templates, 0, [item]);
  useEffect(() => {                                                // the one list this page kept before there were saved pipelines
    const old = read(KEY);
    if (!r || !old) return;
    if (Array.isArray(old.stages) && old.stages.some((s: PStage) => s.model)) {
      const name = String(old.output || "pipeline_custom"), d: PipeDef = { name, description: "", stages: old.stages, example: old.example || "" };
      const there = r.pipelines.some((p) => p.name === name);
      (there ? api.pipeGet(name).then((x) => { if (JSON.stringify(clean(x.stages)) !== JSON.stringify(clean(d.stages))) write(draftKey(name), d); }) : Promise.resolve(write(draftKey("new"), d))).then(() => write(KEY, null)).catch(() => {});
    } else write(KEY, null);
  }, [!!r]);   // eslint-disable-line
  if (!r) return <div className="card"><div className="empty">loading…</div></div>;
  const tpls = t?.templates || [], open = (n: string) => go(`${PAGE}/${encodeURIComponent(n)}`);
  return item ? <PipelineEdit key={item} item={item} list={r.pipelines} tpls={tpls} reloadT={reloadT} onSaved={reload} onJob={onJob} />
    : <><PipelineTable list={r.pipelines} tpls={tpls} reloadT={reloadT} reload={reload} onJob={onJob} open={open} />
      <Templates tpls={tpls} reload={reloadT} onUse={(k) => { write("deidflow.hand", { stage: "custom_pipeline/new", template: k }, sessionStorage); open("new"); }} /></>;
}

function PipelineTable({ list, tpls, reloadT, reload, onJob, open }: { list: PipeInfo[]; tpls: PTemplate[]; reloadT: () => void; reload: () => void; onJob: (name: string) => void; open: (name: string) => void }) {
  const { toast, reloadCat, reloadJobs, go } = useApp();
  const [q, setQ] = useState("");
  const [tick, setTick] = useState<string[]>([]);
  const [del, setDel] = useState<PipeInfo[] | null>(null);
  const [try_, setTry] = useState<string | null>(null);
  const [nb, setNb] = useState<string | null>(null);
  const [tpl, setTpl] = useState<PipeInfo | null>(null);
  const shown = list.filter((p) => !q || `${p.name} ${p.description} ${p.models.map((m) => m.ref).join(" ")}`.toLowerCase().includes(q.toLowerCase()));
  const on = list.filter((p) => tick.includes(p.name)), ready = on.filter((p) => p.built), fresh = read(draftKey("new"));
  const build = (names: string[]) => api.pipeBuild(names).then((j) => { toast(names.length > 1 ? `building ${names.length} pipelines, one after another` : `building ${names[0]}`, "ok"); if (names.length === 1) onJob(j.name); setTick([]); reload(); reloadJobs(); }).catch((e) => toast(e.message, "err"));
  const copy = (name: string) => { let n = `${name}_copy`; for (let k = 2; list.some((p) => p.name === n); k++) n = `${name}_copy${k}`;
    api.pipeGet(name).then((d) => api.pipeSave({ ...d, name: n }, null)).then(() => { toast(`${n} is a copy of ${name}`, "ok"); reload(); open(n); }).catch((e) => toast(e.message, "err")); };
  const compare = () => { write("deidflow.hand", { stage: "prediction", inputs: { pipeline: ready.map((p) => `app:pipeline:${p.name}`) }, params: { mode: "eval" } }, sessionStorage); go("#/stage/prediction"); };
  const remove = async () => {
    for (const p of del!) await api.pipeDelete(p.name).then(() => { write(draftKey(p.name), null); toast(`deleted ${p.name}`); }).catch((e) => toast(e.message, "err"));
    setDel(null); setTick([]); reload(); reloadCat();
  };
  const f3 = (x: number | null | undefined) => (x == null ? "—" : x.toFixed(3));
  return (
    <div className="card">
      <header><span className="t">Your pipelines</span><span className="m">{list.length}</span><span className="spacer" />
        {on.length > 0 && <><span className="m">{on.length} ticked</span>
          <button className="btn small blue" title="one after another, each as its own job" disabled={on.some((p) => p.busy)} onClick={() => build(on.map((p) => p.name))}>Build {on.length}</button>
          <button className="btn small" disabled={!ready.length} title={ready.length < on.length ? "only the built ones" : "Prediction + evaluation with these pipelines: choose a CoNLL there"} onClick={compare}>Compare {ready.length} →</button>
          <button className="btn small danger" disabled={on.some((p) => p.busy)} onClick={() => setDel(on)}>Delete {on.length}</button></>}
        {list.length > 5 && <input className="in" style={{ width: 170 }} placeholder="find…" value={q} onChange={(e) => setQ(e.target.value)} />}
        <button className="btn small primary" onClick={() => open("new")}>{fresh ? "Continue the new one" : "+ New pipeline"}</button></header>
      {!list.length ? <div className="empty">no custom pipelines yet: + New pipeline</div> :
        <div style={{ overflowX: "auto" }}><table className="rulelist pipelist"><thead><tr><th><input type="checkbox" aria-label="all" checked={shown.length > 0 && shown.every((p) => tick.includes(p.name))} onChange={(e) => setTick(e.target.checked ? shown.map((p) => p.name) : [])} /></th>
          <th>pipeline</th><th>models</th><th>status</th><th title="the latest evaluation (Prediction + evaluation): all labels, over the tokens, without O">last F1</th><th>used in</th><th></th></tr></thead>
          <tbody>{shown.map((p) => { const st = STATE[p.state], ner = p.models.filter((m) => !m.rule), rules = p.models.filter((m) => !ner.includes(m)), old = p.score && p.built && p.score.time < p.built; return (
            <tr key={p.name} className={tick.includes(p.name) ? "sel" : ""}>
              <td><input type="checkbox" aria-label={p.name} checked={tick.includes(p.name)} onChange={(e) => setTick(e.target.checked ? [...tick, p.name] : tick.filter((x) => x !== p.name))} /></td>
              <td className="md"><b className="mono link" onClick={() => open(p.name)}>{p.name}</b><div className="note" title={p.description}>{p.description || `${p.stages} stages`}</div></td>
              <td className="m" title={p.models.map((m) => `${m.ref} (${KIND_LABEL[m.kind]})`).join("\n")}>{ner.slice(0, ner.length > 3 ? 2 : 3).map((m, i) => <div key={i} className="mn" style={{ color: KIND_COLOR[m.kind] }}>{m.ref}</div>)}{ner.length > 3 && <div>+ {ner.length - 2} more NER</div>}{rules.length > 0 && <div>{rules.length < 3 ? rules.map((m) => m.ref).join(", ") : `${rules.length} rule-based`}</div>}{!p.models.length && "—"}</td>
              <td className="nw">{p.busy ? <span className="b">● {p.busy === "queued" ? "waiting" : "building…"}</span>
                : p.problems.length ? <span className="y" title={p.problems.join("\n")}>⚠ {p.problems.length === 1 ? "1 thing to fix" : `${p.problems.length} things to fix`}</span>
                : <span className={st.cls} title={p.state === "older" ? `changed after the build: ${p.changed.join(", ")}. Build it again to use the new one` : st.hint}>{st.label}</span>}
                {!p.busy && p.job?.status === "failed" && <div className="r link note" onClick={() => onJob(p.job!.name)}>last build failed</div>}
                {!p.busy && p.job?.status !== "failed" && p.built && <div className="note">{fmtTime(p.built)}</div>}
                {read(draftKey(p.name)) && <div className="note y">unsaved changes</div>}</td>
              <td className="nw">{p.score ? <span className={`link mono ${old ? "dim" : ""}`} title={`${f3(p.score.found)} of the PHI tokens masked · ${p.score.dataset}, ${p.score.notes} notes · ${fmtTime(p.score.time)}${old ? "\nbefore its latest build" : ""}`} onClick={() => go(`#/jobs/${p.score!.job}`)}>{f3(p.score.f1)}{old ? " (older build)" : ""}</span> : "—"}{p.score && <div className="note ds" title={p.score.dataset}>{p.score.notes} notes · {p.score.dataset}</div>}</td>
              <td className="m">{p.flows.length ? `flow ${p.flows.join(", ")}` : "—"}</td>
              <td className="nw" style={{ textAlign: "right" }}>
                <button className="btn small" onClick={() => open(p.name)}>Edit</button>{" "}
                <button className="btn small" disabled={!p.built || !!p.busy} title={p.built ? "the built pipeline on your own text" : "build it first"} onClick={() => setTry(p.name)}>Test</button>{" "}
                <button className={`btn small bld ${p.state !== "built" ? "blue" : ""}`} disabled={!!p.busy || p.problems.length > 0} title={p.problems.join("\n")} onClick={() => build([p.name])}>{p.built ? "Build again" : "Build"}</button>{" "}
                <button className="btn small" disabled={!!p.busy || p.problems.length > 0} title="how to use it, how it is built, and the files of its annotators and models" onClick={() => setNb(p.name)}>Notebook</button>{" "}
                {p.built && !p.busy ? <a className="btn small" href={api.pipeDownloadUrl(p.name, "pipeline")} download title={`the saved Spark pipeline${p.models.some((m) => m.kind === "bert") ? " and its ModernBERT model" : ""}: ${p.name}_pipeline.zip${p.state === "edited" ? "\nas it was built: your later edits are not in it" : ""}`}>⬇ Pipeline</a> : <button className="btn small" disabled title="build it first">⬇ Pipeline</button>}{" "}
                <button className="btn small" title="a new pipeline that starts as a copy of this one" onClick={() => copy(p.name)}>Duplicate</button>{" "}
                <button className="btn small" title="save it as a template: a starting point for new pipelines" aria-label={`save ${p.name} as a template`} onClick={() => setTpl(p)}>☆</button>{" "}
                <button className="btn small danger" disabled={!!p.busy} onClick={() => setDel([p])}>Delete</button></td></tr>); })}</tbody></table>
          {!shown.length && <div className="empty">nothing found</div>}</div>}
      {tpl && <SaveTemplate name={tpl.name} description={tpl.description} source={{ from: tpl.name }} tpls={tpls} onClose={() => setTpl(null)} onSaved={reloadT} />}
      {nb && <PipelineNotebook name={nb} info={list.find((p) => p.name === nb)} start={list.find((p) => p.name === nb)?.built ? "use" : "build"} onClose={() => setNb(null)} />}
      {try_ && <PipelineTry name={try_} onClose={() => setTry(null)} />}
      {del && <Modal title={del.length === 1 ? `Delete ${del[0].name}?` : `Delete ${del.length} pipelines?`} onClose={() => setDel(null)} actions={<><button className="btn" onClick={() => setDel(null)}>Cancel</button><button className="btn danger" onClick={remove}>Delete</button></>}>
        {del.length > 1 && <ul>{del.map((p) => <li key={p.name}>{p.name}</li>)}</ul>}
        <p>The list of stages{del.some((p) => p.built) ? " and the built pipeline are" : " is"} removed from this machine. Its models, predictions and evaluations stay.</p>
        {del.filter((p) => p.flows.length).map((p) => <p key={p.name} className="y">Flow {p.flows.join(", ")} uses {p.name}.</p>)}
      </Modal>}
    </div>
  );
}

/** a list of stages as a template; source: a saved pipeline, or the stages in the editor */
function SaveTemplate({ name, description, source, tpls, onClose, onSaved }: { name: string; description: string; source: { from: string } | { stages: PStage[]; example: string }; tpls: PTemplate[]; onClose: () => void; onSaved: () => void }) {
  const { toast } = useApp();
  const [label, setLabel] = useState(name), [about, setAbout] = useState(description), [err, setErr] = useState("");
  const slug = (x: string) => x.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, ""), there = tpls.find((t) => t.key === slug(label));
  const save = () => api.templateSave({ label, description: about, replace: !!there?.yours, ...source }).then((t) => { toast(`${t.label} is a template now: + New pipeline → start from`, "ok"); onSaved(); onClose(); }).catch((e) => setErr(e.message));
  return (
    <Modal title="Save as a template" onClose={onClose} actions={<><button className="btn" onClick={onClose}>Cancel</button><button className="btn primary" disabled={!slug(label) || (!!there && !there.yours)} onClick={save}>{there?.yours ? "Replace the template" : "Save"}</button></>}>
      <p>A starting point for new pipelines: the stages, their settings and the example text. {"from" in source ? <>Later changes to <b>{source.from}</b> don't change it.</> : "As they are in the editor now."}</p>
      <div className="field mt"><label>name</label><TextIn value={label} onChange={(v) => { setLabel(v); setErr(""); }} />{there && <div className="help y">{there.yours ? `replaces your template ${there.label}` : `${there.label} is a template of the app: choose another name`}</div>}</div>
      <div className="field mt"><label>description</label><TextIn value={about} placeholder="what it is for" onChange={setAbout} /></div>
      {err && <div className="errbox">{err}</div>}
    </Modal>
  );
}

/** what a new pipeline can start from: the app's templates and yours */
function Templates({ tpls, reload, onUse }: { tpls: PTemplate[]; reload: () => void; onUse: (key: string) => void }) {
  const { cfg, toast, go } = useApp();
  const [del, setDel] = useState<PTemplate | null>(null), [ask, setAsk] = useState<PTemplate | null>(null);
  const all: PTemplate[] = [{ key: "default", label: "Default de-id", description: "ModernBERT + a contextual parser: what a new pipeline starts with", stages: defaults("custom_pipeline", cfg).stages || [], yours: false }, ...tpls];
  return (
    <Fold id="templates" title="Templates" meta={`${all.filter((t) => !t.yours).length} of the app · ${all.filter((t) => t.yours).length} yours`}>
      <table className="rulelist pipelist"><thead><tr><th></th><th>template</th><th>stages</th><th>from</th><th></th></tr></thead>
        <tbody>{all.map((t) => <tr key={t.key}><td className={t.yours ? "y" : "dim"}>{t.yours ? "★" : "☆"}</td><td className="md"><b className="mono">{t.label}</b><div className="note" title={t.description}>{t.description}</div></td><td className="mono">{t.stages.length}</td><td className="m">{t.yours ? "you" : "the app"}</td>
          <td className="nw" style={{ textAlign: "right" }}><button className="btn small blue" onClick={() => (read(draftKey("new")) ? setAsk(t) : onUse(t.key))}>New pipeline from it</button>{" "}{t.yours ? <button className="btn small danger" onClick={() => setDel(t)}>Delete</button> : <button className="btn small danger" disabled title="a template of the app">Delete</button>}</td></tr>)}</tbody></table>
      <div className="note" style={{ padding: "7px 12px" }}>☆ in the list above saves a pipeline as a template</div>
      {ask && <Modal title={`Start a new pipeline from ${ask.label}?`} onClose={() => setAsk(null)} actions={<><button className="btn" onClick={() => setAsk(null)}>Cancel</button><button className="btn" onClick={() => go(`${PAGE}/new`)}>Open the unsaved one</button>
        <button className="btn danger" onClick={() => { write(draftKey("new"), null); onUse(ask.key); }}>Replace it</button></>}><p>You have a new pipeline that is not saved yet: <b>{read(draftKey("new"))?.name}</b>. It would be replaced.</p></Modal>}
      {del && <Modal title={`Delete the template ${del.label}?`} onClose={() => setDel(null)} actions={<><button className="btn" onClick={() => setDel(null)}>Cancel</button>
        <button className="btn danger" onClick={() => api.templateDelete(del.key).then(() => { toast(`deleted the template ${del.label}`); setDel(null); reload(); }).catch((e) => toast(e.message, "err"))}>Delete</button></>}><p>Pipelines that were started from it stay as they are.</p></Modal>}
    </Fold>
  );
}

/** the built pipeline on a text: a small job (Spark starts, the pipeline is loaded) */
function PipelineTry({ name, onClose }: { name: string; onClose: () => void }) {
  const [text, setText] = useState("");
  const [job, setJob] = useState<string | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { api.pipeGet(name).then((d) => setText((t) => t || d.example)).catch(() => {}); }, [name]);
  const [j] = usePoll(() => (job ? api.job(job, 5) : Promise.resolve(null as any)), 1500, [job]);
  const busy = !!job && (!j || j.name !== job || j.status === "running");
  return (
    <Modal title={`Test ${name}`} wide onClose={onClose} actions={<><button className="btn" onClick={onClose}>Close</button>
      <button className="btn primary" disabled={busy || !text.trim()} onClick={() => { setErr(""); api.pipeTest(name, text).then((x) => setJob(x.name)).catch((e) => setErr(e.message)); }}>{busy ? `testing… ${Math.round(j?.duration || 0)} s` : "▶ Test"}</button></>}>
      <textarea className="in" rows={7} spellCheck={false} style={{ font: "12px/1.5 var(--mono)", width: "100%" }} placeholder="a text to try it on" value={text} onChange={(e) => setText(e.target.value)} />
      {busy && <div className="note mt">Spark starts and loads the pipeline: about a minute</div>}
      {(err || (!busy && j?.error)) && <div className="errbox mt">{err || j.error}</div>}
      {!busy && j?.example && <ExampleResult ex={j.example} title="Result" />}
    </Modal>
  );
}

const gb = (n: number) => (n > 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n > 1e6 ? `${Math.round(n / 1e6)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`);
type Tab = "use" | "build" | "parts";
/** a pipeline's notebooks (how to use it, how it is built) and its parts: every annotator and model, with their files */
export function PipelineNotebook({ name, info, start, unsaved, onClose }: { name: string; info?: PipeInfo; start: Tab; unsaved?: boolean; onClose: () => void }) {
  const [tab, setTab] = useState<Tab>(start);
  const [ok, setOk] = useState<Record<string, boolean>>({});       // the notebooks that are there: their downloads
  const done = (k: string) => setOk((o) => (o[k] ? o : { ...o, [k]: true }));
  const note = tab === "use" ? (info?.state === "edited" ? "the pipeline as it was built, without your later edits" : "") : unsaved ? "as it is saved: your unsaved changes are not in it" : "";
  return (
    <Modal huge title={`${name} · notebooks and models`} onClose={onClose} actions={<><span className="note" style={{ margin: "0 auto 0 0" }}>{tab !== "parts" && "the example text is in the notebook: use made-up names if you share it · your licence is not in it"}{note && <span className="y">{tab !== "parts" && " · "}{note}</span>}</span>
      <button className="btn" onClick={onClose}>Close</button>
      {tab === "use" && ok.use && <><a className="btn" href={api.pipeDownloadUrl(name, "notebook")} download>⬇ Notebook</a><a className="btn primary" href={api.pipeDownloadUrl(name, "zip")} download title="everything to run it on another machine">⬇ Pipeline + notebook</a></>}
      {tab === "build" && ok.build && <><a className="btn" href={api.pipeDownloadUrl(name, "build_notebook")} download>⬇ Notebook</a><a className="btn primary" href={api.pipeDownloadUrl(name, "build_zip")} download title="the notebook, the rule files, and the models the Models Hub does not have">⬇ Notebook + models</a></>}</>}>
      <div className="nbtabs"><span className="seg">{([["use", "Use it"], ["build", "Build it, annotator by annotator"], ["parts", "Annotators & models"]] as [Tab, string][]).map(([k, l]) => <a key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{l}</a>)}</span></div>
      <div style={{ overflow: "auto", padding: "12px 16px", flex: 1 }}>
        {tab === "parts" ? <PipelineParts name={name} /> : tab === "use" && !info?.built ? <div className="empty">not built yet: this notebook loads the built pipeline. Build it first, or see how it is built</div>
          : <NotebookView key={tab} name={name} kind={tab} onReady={() => done(tab)} />}</div>
    </Modal>
  );
}

/** one notebook: made and run by a small job the first time, and again when something changed */
function NotebookView({ name, kind, onReady }: { name: string; kind: "use" | "build"; onReady: () => void }) {
  const [nb, setNb] = useState<{ cells: NbCell[] } | null>(null);
  const [job, setJob] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const ask = () => api.pipeNotebook(name, kind).then((r) => { if (r.notebook) { setNb(r.notebook); onReady(); } else setJob(r.job!); }).catch((e) => setErr(e.message));
  useEffect(() => { ask(); }, [name, kind]);   // eslint-disable-line
  const [j] = usePoll(() => (job && !nb ? api.job(job, 5) : Promise.resolve(null as any)), 1500, [job, !!nb]);
  useEffect(() => { if (!j || j.name !== job || j.status === "running") return; if (j.status === "done") ask(); else setErr(j.error || `the notebook job ${j.status}: ${j.name}`); }, [j?.status, j?.name]);   // eslint-disable-line
  return err ? <div className="errbox">{err}</div> : nb ? <NbCells cells={nb.cells} />
    : <div className="empty">writing the notebook and running it on the example text… {j?.name === job && j?.progress ? j.progress.text : "Spark starts"}{j?.duration ? ` · ${Math.round(j.duration)} s` : ""}<br />about a minute; you can close this, it goes on</div>;
}

/** every stage of the saved list, its settings, its rules, and the files of its model */
function PipelineParts({ name }: { name: string }) {
  const [r, , err] = usePoll(() => api.pipeParts(name), 0, [name]);
  const [open, setOpen] = useState<number[]>([]);
  if (err && !r) return <div className="errbox">{err}</div>;
  if (!r) return <div className="empty">loading…</div>;
  return (
    <table className="parts"><thead><tr><th>#</th><th>stage</th><th>annotator</th><th>inputs → output</th><th>parameters</th><th></th></tr></thead>
      <tbody>{r.parts.map((p) => { const on = open.includes(p.n); return <Fragment key={p.n}>
        <tr><td className="dim">{p.n}</td><td><b>{p.title}</b>{p.note && <div className="note">{p.note}</div>}</td><td>{p.annotator}</td><td className="io">{p.inputs.join(", ")} → <b>{p.output}</b></td><td className="set">{p.settings || "—"}</td>
          <td className="nw">{p.config && <><button className="btn small" onClick={() => setOpen(on ? open.filter((x) => x !== p.n) : [...open, p.n])}>{on ? "Hide rules" : "Show rules"}</button>{" "}<a className="btn small" href={api.pipePartUrl(name, p.n, "config")} download title={p.config.file}>⬇ Config</a>{" "}</>}
            {p.size != null ? <a className="btn small" href={api.pipePartUrl(name, p.n, "model")} download title={`the saved model: ${p.title}_model.zip`}>⬇ Model · {gb(p.size)}</a> : p.kind && <button className="btn small" disabled title="not on this machine yet: build the pipeline first">⬇ Model</button>}</td></tr>
        {on && p.config && <tr><td /><td colSpan={5}><pre className="tail" style={{ maxHeight: 320 }}>{p.config.text}</pre></td></tr>}</Fragment>; })}</tbody></table>
  );
}

// ---------------------------------------------------------------- one pipeline
function PipelineEdit({ item, list, tpls, reloadT, onSaved, onJob }: { item: string; list: PipeInfo[]; tpls: PTemplate[]; reloadT: () => void; onSaved: () => void; onJob: (name: string) => void }) {
  const { cfg, cat, toast, go, reloadCat, reloadJobs } = useApp();
  const isNew = item === "new" && !list.some((p) => p.name === "new"), info = list.find((p) => p.name === item);
  const blank = useMemo((): PipeDef => { let n = "pipeline_custom"; for (let k = 2; list.some((p) => p.name === n); k++) n = `pipeline_custom_${k}`; return { name: n, description: "", example: "", stages: defaults("custom_pipeline", cfg).stages || [] }; }, []);   // eslint-disable-line
  const [saved, setSaved] = useState<PipeDef | null>(isNew ? blank : null);   // as on disk
  const [d, setD] = useState<PipeDef | null>(null);
  const [busy, setBusy] = useState(false);
  const [gone, setGone] = useState("");
  const [nb, setNb] = useState(false), [tpl, setTpl] = useState(false);
  const [hand, setHand] = useState<string | null>(() => { const h = read("deidflow.hand", sessionStorage); return h?.stage === "custom_pipeline/new" ? h.template : null; });   // a template chosen in the list
  useEffect(() => {
    const take = (x: PipeDef) => { setSaved(x); setD(read(draftKey(item)) || x); };
    if (isNew) take(blank); else api.pipeGet(item).then(take).catch((e) => setGone(e.message));
  }, [item]);   // eslint-disable-line
  const models = (cat || []).filter((a) => a.exists !== false && cfg?.stages.custom_pipeline.inputs.some((i) => i.kinds.includes(a.kind)));
  useEffect(() => {                                                // the default list: its models filled in, not a change of yours
    const n = d && cat && fillPicks(cfg, d.stages, models);
    if (n) { setD({ ...d!, stages: n }); if (saved && JSON.stringify(saved.stages) === JSON.stringify(d!.stages)) setSaved({ ...saved, stages: n }); }
  }, [cat, d?.stages]);   // eslint-disable-line
  const dirty = !!d && !!saved && !same(d, saved);
  useEffect(() => { if (d && saved) write(draftKey(item), dirty ? d : null); }, [d, saved, dirty, item]);
  useEffect(() => {
    if (!hand || !isNew || !d || !cat || (hand !== "default" && !tpls.length)) return;
    setHand(null); write("deidflow.hand", null, sessionStorage); use.current(hand);      // taken only now: the page can be drawn twice before
  }, [hand, d, cat, tpls]);   // eslint-disable-line
  const use = useRef<(key: string) => void>(() => {});
  if (gone) return <div className="card"><div className="empty">{gone} · <span className="link" onClick={() => go(PAGE)}>all pipelines</span></div></div>;
  if (!d || !saved) return <div className="card"><div className="empty">loading…</div></div>;
  const set = (x: Partial<PipeDef>) => setD({ ...d, ...x });
  const bad = pipelineProblems(cfg, d.stages, undefined, models), name = d.name.trim();
  const taken = list.some((p) => p.name === name && p.name !== (isNew ? "" : item));
  const save = (as: "save" | "copy", then?: "build") => {
    setBusy(true);
    return api.pipeSave({ ...d, name }, as === "copy" || isNew ? null : item)
      .then(async (x) => {
        write(draftKey(item), null); setSaved(x); setD(x); onSaved(); reloadCat();
        if (then) await api.pipeBuild([name]).then((j) => { onJob(j.name); reloadJobs(); toast(`saved, building ${name}`, "ok"); }).catch((e) => toast(`saved, but not built: ${e.message}`, "err"));
        else toast(`saved ${name}`, "ok");
        if (name !== item) go(`${PAGE}/${encodeURIComponent(name)}`);
      }).catch((e) => toast(e.message, "err")).finally(() => setBusy(false));
  };
  // a template: the Models Hub models it names are added to the app first (names only, a build downloads them)
  const untouched = isNew && (d.name === blank.name || tpls.some((x) => d.name.startsWith(x.key)));   // the name is not yours yet: it follows the template
  const template = async (t: PTemplate) => {
    const miss = Object.entries(t.hub || {}).filter(([n]) => !(cat || []).some((a) => a.kind === "pretrained" && a.ref === n));
    setBusy(true);
    try {
      for (const [n, ref] of miss) await api.libImport({ kind: "pretrained", name: n, source: { type: "jsl", ref }, relink_bert: null });
      if (miss.length) { reloadCat(); toast(`${miss.length} Models Hub models added to your list: the first build downloads them`, "ok"); }
      let n = t.key; for (let k = 2; list.some((p) => p.name === n); k++) n = `${t.key}_${k}`;
      const stages = structuredClone(t.stages);
      if (t.key === "modernbert_rule") {
        const hospital = stages.find((s) => s.model?.ref === "hospital_text_matcher");
        const rules = models.filter((m) => m.kind === "rule_based");
        if (hospital?.model && !rules.some((m) => m.ref === hospital.model?.ref) && rules.some((m) => m.ref === "hospital_text_mather"))
          hospital.model.ref = "hospital_text_mather";
      }
      set({ stages, example: t.example || (isNew ? "" : d.example), ...(untouched ? { name: n, description: t.description } : {}) });
    } catch (e: any) { toast(e.message, "err"); } finally { setBusy(false); }
  };
  const from = (v: string) => {
    const t = tpls.find((x) => `template:${x.key}` === v);
    if (t) template(t);
    else if (v === "default") set({ stages: defaults("custom_pipeline", cfg).stages, ...(untouched ? { name: blank.name, description: "", example: "" } : {}) });
    else if (v) api.pipeGet(v).then((x) => set({ stages: x.stages, example: d.example || x.example })).catch((e) => toast(e.message, "err"));
  };
  use.current = (k) => from(k === "default" ? k : `template:${k}`);
  const st = info && STATE[info.state];
  return (
    <div className="card">
      <header className="pedit"><button className="btn small" onClick={() => go(PAGE)}>← All pipelines</button>
        <span className="t">{isNew ? "New pipeline" : item}</span>
        {dirty || isNew ? <span className="m y">● {isNew ? "not saved yet" : "unsaved changes"}</span> : info?.busy ? <span className="m b">● {info.busy === "queued" ? "waiting" : "building…"}</span> : st && <span className={`m ${st.cls}`} title={st.hint}>{st.label}</span>}
        <span className="spacer" />
        <div style={{ width: 170 }}><Select value="" options={[{ value: "", label: "start from…" }, { value: "default", label: "the default stages" }, ...tpls.map((t) => ({ value: `template:${t.key}`, label: `${t.yours ? "★ your template" : "template"} · ${t.label}` })), ...list.filter((p) => p.name !== item).map((p) => ({ value: p.name, label: `copy of ${p.name}` }))]} onChange={from} /></div>
        {!isNew && <button className="btn small" disabled={!!info?.busy || !!info?.problems.length} title="how it is built, annotator by annotator; its models and rule files to download" onClick={() => setNb(true)}>Notebook + models</button>}
        <button className="btn small" disabled={!d.stages.length} title="save these stages as a starting point for new pipelines" onClick={() => setTpl(true)}>☆ Save as template</button>
        {dirty && <button className="btn small" title={isNew ? "start over" : "back to what is saved"} onClick={() => setD(saved)}>Discard</button>}
        {!isNew && name !== item && <button className="btn small" disabled={busy || !name || taken} title={`keep ${item}, and save this as ${name}`} onClick={() => save("copy")}>Save as new</button>}
        <button className="btn small" disabled={busy || !name || taken || (!dirty && !isNew)} title={!isNew && name !== item ? `rename ${item} to ${name}` : ""} onClick={() => save("save")}>{!isNew && name !== item ? "Rename + save" : "Save"}</button>
        <button className="btn primary" disabled={busy || !name || taken || bad.length > 0 || !!info?.busy} title={bad.join("\n")} onClick={() => save("save", "build")}>▶ {dirty || isNew ? "Save + build" : "Build"}</button></header>
      <div className="body">
        <div className="pmeta">
          <div className="field"><label>name</label><TextIn value={d.name} onChange={(v) => set({ name: v.replace(/[^\w.-]/g, "_") })} />{taken && <div className="help y">there is already a pipeline with this name</div>}</div>
          <div className="field"><label>description</label><TextIn value={d.description} placeholder="what it is for, what is different" onChange={(v) => set({ description: v })} /></div>
          <StageUploads stage="custom_pipeline" kinds={cfg?.stages.custom_pipeline.uploads || []} onDone={() => {}} />
        </div>
        {isNew && <div className="ptpl"><span>start from</span><button className="btn small" disabled={busy} onClick={() => from("default")}>Default de-id<i>ModernBERT + a contextual parser</i></button>
          {tpls.map((t) => <button key={t.key} className="btn small" disabled={busy} title={t.description} onClick={() => template(t)}>{t.yours && "★ "}{t.label}<i>{t.stages.length} stages</i></button>)}</div>}
        <PipelineEditor stages={d.stages} models={models} onChange={(stages) => set({ stages })} />
        <div className="field mt"><label>example text · each build tries the pipeline on it</label><textarea className="in" rows={4} spellCheck={false} style={{ font: "12px/1.5 var(--mono)", width: "100%" }} placeholder="empty = the app's made-up example note" value={d.example} onChange={(e) => set({ example: e.target.value })} /></div>
      </div>
      {tpl && <SaveTemplate name={name} description={d.description} source={{ stages: d.stages, example: d.example }} tpls={tpls} onClose={() => setTpl(false)} onSaved={reloadT} />}
      {nb && <PipelineNotebook name={item} info={info} start="build" unsaved={dirty} onClose={() => setNb(false)} />}
    </div>
  );
}
