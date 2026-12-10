import { useEffect, useRef, useState } from "react";
import { api, type Artifact, type NbCell, type RuleCheck, type RuleDict, type RuleEdit, type RuleSetInfo } from "../api";
import { usePoll } from "../util";
import { labelColor, Marked } from "./dataview";
import { NbCells } from "./notebook";
import { Modal, Select, TextIn, useApp } from "./ui";
import { UploadButton } from "./upload";

const STAGE: Record<string, { key: string; name: string; item: string }> = { contextual: { key: "contextual_parser", name: "Contextual parser", item: "parser" },
  regex: { key: "regex_matcher", name: "Regex matcher", item: "regex" }, phrases: { key: "text_matcher", name: "Text matcher", item: "phrase" } };
const STATE: Record<string, { label: string; cls: string; hint: string }> = {
  built: { label: "✓ built", cls: "g", hint: "the fitted model is of these rules" }, edited: { label: "⚠ edited: build again", cls: "y", hint: "the rules changed after the last build" },
  new: { label: "not built yet", cls: "muted", hint: "Build fits it and tries it on the example note" }, uploaded: { label: "✓ uploaded", cls: "g", hint: "a saved Spark model, used as it is" },
  error: { label: "✗ cannot be read", cls: "r", hint: "open it to fix it" } };
const EXAMPLE: Record<string, Record<string, string>> = {
  regex: { text: "\\d{4}-\\d{2}-\\d{2}~DATE\n\\(\\d{3}\\) \\d{3}-\\d{4}~PHONE\n", csv: "regex,label\n\\d{4}-\\d{2}-\\d{2},DATE\n\\(\\d{3}\\) \\d{3}-\\d{4},PHONE\n",
    json: '{\n  "DATE": ["\\\\d{4}-\\\\d{2}-\\\\d{2}"],\n  "PHONE": ["\\\\(\\\\d{3}\\\\) \\\\d{3}-\\\\d{4}"]\n}', yaml: "type: regex\nparts:                     # shared pieces, used in rules as <<WORD>>\n  WORD: '[A-Z][a-z]{1,30}'\nrules:\n  - {regex: '(?<=\\bDr\\.? {1,3})<<WORD>>', label: NAME}\n  - {regex: '\\d{4}-\\d{2}-\\d{2}', label: DATE}\n" },
  phrases: { text: "Lakeside General#HOSPITAL\nacme molecular labs#HOSPITAL\nnurse practitioner#PROFESSION\n", csv: "phrase,label\nLakeside General,HOSPITAL\nacme molecular labs,HOSPITAL\nnurse practitioner,PROFESSION\n",
    json: '{\n  "HOSPITAL": ["Lakeside General", "acme molecular labs"],\n  "PROFESSION": ["nurse practitioner"]\n}', yaml: "type: phrases\nlabel: HOSPITAL            # the default label\noptions: {caseSensitive: false}\nphrases:\n  - Lakeside General\n  - {phrase: nurse practitioner, label: PROFESSION}\n" },
  contextual: { json: '{\n  "entity": "MEDICALRECORD",\n  "ruleScope": "sentence",\n  "matchScope": "token",\n  "completeMatchRegex": "true",\n  "regex": "\\\\d{5,10}",\n  "prefix": ["MRN", "MR", "record"],\n  "suffix": [],\n  "contextLength": 30\n}',
    yaml: "type: contextual\nlabel: MEDICALRECORD\nconfig:\n  ruleScope: sentence\n  matchScope: token\n  completeMatchRegex: 'true'\n  regex: '\\d{5,10}'\n  prefix: [MRN, MR, record]\n  contextLength: 30\noptions: {caseSensitive: false, prefixAndSuffixMatch: false, shortestContextMatch: false, optionalContextRules: false, completeContextMatch: true}\n" } };
const HELP: Record<string, Record<string, string>> = {
  regex: { text: "one Java regex per line; its label at the end after ~ (or the default label)", csv: "columns regex, label (and name); put a regex with a comma in double quotes", json: "{\"LABEL\": [regex, …]} or [{\"regex\": …, \"label\": …}]", yaml: "the full definition, with parts" },
  phrases: { text: "one phrase per line; its label at the end after # (or the default label)", csv: "columns phrase, label", json: "{\"LABEL\": [phrase, …]} or [{\"phrase\": …, \"label\": …}]", yaml: "the full definition" },
  contextual: { json: "the ContextualParser config of notebook 1.2; entity is the label. With a dictionary, regex can be left out", yaml: "the full definition" } };
/** what each annotator parameter does (shown on hover; the parameter itself is shown by its own name) */
const OPT_HELP: Record<string, string> = { caseSensitive: "upper and lower case matter", prefixAndSuffixMatch: "both a prefix and a suffix must be there", completeContextMatch: "prefix and suffix must match whole words",
  shortestContextMatch: "stop looking for matches once a prefix / suffix is found", optionalContextRules: "output the regex match even without its context", mergeOverlapping: "overlapping matches become one",
  enableStemmer: "match word stems: fracture = fractures", enableLemmatizer: "match base forms: seen = see", excludePunctuation: "ignore punctuation when matching" };

const asList = (v: any): string[] => (Array.isArray(v) ? v : String(v || "").split(",")).map((x) => String(x).trim()).filter(Boolean);
/** changes when a model is made, uploaded, built or removed: the lists load again */
const ruleSig = (cat: Artifact[] | null) => (cat || []).filter((a) => a.kind === "rule_based").map((a) => a.ref + a.detail).join("|");
const Labels = ({ s }: { s: RuleSetInfo }) => s.labels.length ? <>{s.labels.slice(0, 6).map((l) => <span key={l} className="mono" style={{ color: labelColor(l), marginRight: 7 }}>{l}</span>)}{s.labels.length > 6 && <span className="m">+{s.labels.length - 6}</span>}</>
  : <span className="muted">{s.uploaded ? "in the model" : "—"}</span>;
type Open = { name: string; isNew: boolean; edit: RuleEdit; example?: string };       // example: the model's own example text
const blank = (type: string): RuleEdit => ({ format: type === "contextual" ? "json" : "text", content: "", label: "", options: {}, description: "", dictionary: null, note: null });

/** the upload button of rule-based models: a zip is imported as it is, a rule file opens in the editor */
function RuleUpload({ type, onDone, onOpen }: { type: string; onDone: (name: string) => void; onOpen: (o: Open) => void }) {
  return <UploadButton kind="rule_based" small ruleType={type} label="⬆ Upload (zip or rule file)" onDone={onDone}
    onText={(name, text) => onOpen({ name, isNew: true, edit: { ...blank(type), format: "auto", content: text } })} />;
}

/** a rule-based stage's page: its models, with edit, build, delete, new and upload */
export function RuleModels({ type, jobs, onJob }: { type: string; jobs: { name: string; status: string; params: any }[] | null; onJob: (name: string) => void }) {
  const { toast, cat, reloadCat, reloadJobs } = useApp();
  const running = new Set((jobs || []).filter((j) => j.status === "running").map((j) => j.params?.rule_set?.name));
  const [r, reload] = usePoll(api.rules, 0, [ruleSig(cat), [...running].join()]);
  const [ed, setEd] = useState<Open | null>(null);
  const [try_, setTry] = useState<RuleSetInfo | null>(null);
  const [nb, setNb] = useState<string | null>(null);
  const [del, setDel] = useState<RuleSetInfo | null>(null);
  const st = STAGE[type], sets = (r?.rules || []).filter((s) => s.type === type || !s.type);
  const refresh = () => { reload(); reloadCat(); };
  const build = (name: string) => api.startStage(st.key, { inputs: {}, params: { output: name } }).then((j) => { toast(`building ${name}`, "ok"); onJob(j.name); reloadJobs(); }).catch((e) => toast(e.message, "err"));
  const open = (name: string) => api.ruleGet(name).then((x) => setEd({ name, isNew: false, edit: x.edit, example: x.example })).catch((e) => toast(e.message, "err"));
  return (
    <div className="card">
      <header><span className="t">{st.name} models</span><span className="m">{r ? `${sets.length} · ${r.home}` : ""}</span><span className="spacer" />
        <button className="btn small primary" onClick={() => setEd({ name: "", isNew: true, edit: blank(type) })}>+ New model</button>
        <RuleUpload type={type} onDone={refresh} onOpen={setEd} /></header>
      {!r ? <div className="empty">loading…</div> : !sets.length ? <div className="empty">no {st.name} models yet: + New model, or upload one</div> :
        <div style={{ overflowX: "auto" }}><table className="rulelist"><thead><tr><th>model</th><th>used in</th><th>labels</th><th>content</th><th>status</th><th></th></tr></thead>
          <tbody>{sets.map((s) => { const s_ = STATE[s.state], busy = running.has(s.name), old = (s.uses?.pipelines || []).filter((p) => p.older); return (
            <tr key={s.name}><td className="md"><b className="mono">{s.name}</b>{(s.error || s.description) && <div className={s.error ? "r" : "note"} title={s.error || s.description}>{s.error || s.description}</div>}</td>
              <td className="m nw">{s.uses?.flows.length ? <div>flow {s.uses.flows.join(", ")}</div> : null}
                {s.uses?.pipelines.length ? <div title={s.uses.pipelines.map((p) => p.name + (p.older ? " (has older rules: build it again)" : "")).join("\n")}>{s.uses.pipelines.length === 1 ? s.uses.pipelines[0].name : `${s.uses.pipelines.length} pipelines`}{old.length ? <span className="y"> · older rules</span> : null}</div> : null}
                {!s.uses?.flows.length && !s.uses?.pipelines.length && "—"}</td>
              <td><Labels s={s} /></td><td className="mono nw">{s.error ? "—" : `${s.size} ${s.unit}`}</td>
              <td className="nw" title={s_?.hint}>{busy ? <span className="b">● building…</span> : <span className={s_?.cls}>{s_?.label || s.state}</span>}</td>
              <td className="nw" style={{ textAlign: "right" }}>
                {!s.uploaded && <><button className="btn small" onClick={() => open(s.name)}>Edit</button>{" "}</>}
                <button className="btn small" disabled={!!s.error} title="try it on your own text" onClick={() => setTry(s)}>Test</button>{" "}
                {!s.uploaded && <button className={`btn small ${s.state === "edited" || s.state === "new" ? "blue" : ""}`} disabled={busy || !!s.error} title="fit the model and save it; the job shows its result on your example text" onClick={() => build(s.name)}>{s.state === "new" ? "Build" : "Build again"}</button>}{" "}
                <button className="btn small" disabled={!!s.error} title="an example notebook of this model, and its download" onClick={() => setNb(s.name)}>Notebook</button>{" "}
                {(s.state === "built" || s.state === "uploaded") && !busy && <><a className="btn small" href={api.ruleDownloadUrl(s.name, "model")} download title={`the saved Spark model: ${s.name}_model.zip`}>⬇ Model</a>{" "}</>}
                <button className="btn small danger" disabled={busy} onClick={() => setDel(s)}>Delete</button></td></tr>); })}</tbody></table></div>}
      {ed && <RuleEditor type={type} {...ed} sample={r?.example || ""} names={(r?.rules || []).map((s) => s.name)} options={r?.options?.[type] || {}} onClose={() => setEd(null)} onSaved={(n, b) => { setEd(null); refresh(); if (b) build(n); }} />}
      {try_ && <Modal title={`Test ${try_.name}`} onClose={() => setTry(null)} wide actions={<button className="btn" onClick={() => setTry(null)}>Close</button>}><SavedTry name={try_.name} /></Modal>}
      {nb && <RuleNotebook name={nb} onClose={() => setNb(null)} />}
      {del && <Modal title={`Delete ${del.name}?`} onClose={() => setDel(null)} actions={<><button className="btn" onClick={() => setDel(null)}>Cancel</button>
        <button className="btn danger" onClick={() => api.ruleDelete(del.name).then(() => { toast(`deleted ${del.name}`); setDel(null); refresh(); }).catch((e) => toast(e.message, "err"))}>Delete</button></>}>
        <p>Its rules and its fitted model are removed from this machine.</p>
        {!!del.uses?.flows.length && <p className="y">Flow {del.uses.flows.join(", ")} uses it: its stage needs another model before it can run again.</p>}
        {!!del.uses?.pipelines.length && <p>{del.uses.pipelines.map((p) => p.name).join(", ")}: already built, keeps its own copy of the rules and works on.</p>}
      </Modal>}
    </div>
  );
}

/** an example text and what the model finds in it, with the real Spark annotator; src: a saved model, or the editor's rules */
function RuleTry({ src, why, pane = "ruletry", text, onText, extra }: { src: { name?: string; yaml?: string } | null; why?: string; pane?: string; text: string; onText: (t: string) => void; extra?: React.ReactNode }) {
  const [busy, setBusy] = useState(0);                     // seconds since ▶ Test
  const [res, setRes] = useState<{ spans: any[]; seconds: number; text: string; key: string } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const key = JSON.stringify(src);
  useEffect(() => { if (!busy) return; const t = setTimeout(() => setBusy((b) => b && b + 1), 1000); return () => clearTimeout(t); }, [busy]);
  const test = () => { if (!src) return; setBusy(1); setErr(null); api.ruleTest({ ...src, text }).then((r) => setRes({ ...r, text, key })).catch((e) => { setRes(null); setErr(e.message); }).finally(() => setBusy(0)); };
  return <>
    <div className={pane}>
      <div className="lblrow"><label className="m">example text</label><span className="uploads">{extra}<button className="btn small primary" disabled={!src || !!busy || !text.trim()} title={src ? "" : why} onClick={test}>{busy ? `testing… ${busy} s` : "▶ Test"}</button></span></div>
      <textarea className="in trytext" spellCheck={false} value={text} onChange={(e) => onText(e.target.value)} />
    </div>
    <div className={pane}>
      <div className="lblrow"><label className="m">test result</label>{res && <span className="m">{res.spans.length} match{res.spans.length === 1 ? "" : "es"} · {res.seconds} s{res.key !== key || res.text !== text ? <span className="y"> · changed since: test again</span> : null}</span>}</div>
      {busy > 4 && <div className="help">starting Spark: about half a minute the first time, then a second or two</div>}
      {err && <div className="errbox">{err}</div>}
      {!res && !err && !busy && <div className="note">click ▶ Test to see what the model finds in the example text</div>}
      {res && <><Marked text={res.text} spans={res.spans} />
        {res.spans.length > 0 && <table className="mt"><thead><tr><th>match</th><th>label</th><th>position</th></tr></thead><tbody>{res.spans.map((s, i) => <tr key={i}><td className="mono">{s.text}</td><td className="mono" style={{ color: labelColor(s.label) }}>{s.label}</td><td className="mono dim">{s.start}–{s.end}</td></tr>)}</tbody></table>}</>}
    </div>
  </>;
}

/** Test of a saved model, with its own example text */
function SavedTry({ name }: { name: string }) {
  const { toast } = useApp();
  const [text, setText] = useState<string | null>(null);
  const [own, setOwn] = useState("");
  useEffect(() => { api.ruleGet(name).then((x) => { setText(x.example); setOwn(x.example); }).catch((e) => toast(e.message, "err")); }, [name]);   // eslint-disable-line react-hooks/exhaustive-deps
  if (text === null) return <div className="note">loading…</div>;
  return <RuleTry src={{ name }} text={text} onText={setText} extra={text !== own && <button className="btn small" title="keep this text with the model" onClick={() => api.ruleExample(name, text).then((x) => { setText(x.example); setOwn(x.example); toast(`example text of ${name} saved`, "ok"); }).catch((e) => toast(e.message, "err"))}>Save as its example</button>} />;
}

/** a model's example notebook with its results, and the downloads */
function RuleNotebook({ name, onClose }: { name: string; onClose: () => void }) {
  const [nb, setNb] = useState<{ cells: NbCell[] } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api.ruleNotebook(name).then(setNb).catch((e) => setErr(e.message)); }, [name]);
  return (
    <Modal huge title={`${name}.ipynb`} onClose={onClose} actions={<><span className="note" style={{ margin: "0 auto 0 0" }}>the example text is in the notebook: use made-up names if you share it · your licence is not in it</span>
      <button className="btn" onClick={onClose}>Close</button>{nb && <><a className="btn" href={api.ruleDownloadUrl(name, "notebook")} download>⬇ Notebook</a><a className="btn primary" href={api.ruleDownloadUrl(name, "zip")} download title="the notebook, the saved Spark model, its rule files and example text">⬇ Model + notebook (zip)</a></>}</>}>
      <div style={{ overflow: "auto", padding: "12px 16px", flex: 1 }}>{err ? <div className="errbox">{err}</div> : !nb ? <div className="empty">writing the notebook and running it on the example text… (about half a minute the first time)</div> : <NbCells cells={nb.cells} />}</div>
    </Modal>
  );
}

/** new or edit: content as text, CSV, JSON or YAML, checked while typing, with a preview and a test */
function RuleEditor({ type, name: name0, isNew, edit, example: example0, sample, names, options, canBuild = true, onClose, onSaved }: Open & { type: string; sample: string; names: string[]; options: Record<string, boolean>; canBuild?: boolean; onClose: () => void; onSaved: (name: string, build: boolean) => void }) {
  const { toast } = useApp();
  const st = STAGE[type], formats = Object.keys(EXAMPLE[type]);
  const [name, setName] = useState(name0);
  const [e, setE] = useState<RuleEdit>(edit);
  const [chk, setChk] = useState<RuleCheck | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [example, setExample] = useState(example0 ?? sample);       // saved with the model
  const [cell, setCell] = useState<string[]>([]);          // what was read from a pasted notebook cell
  const [note, setNote] = useState<string | null>(edit.note);
  const dirty = useRef(false), seq = useRef(0);
  const set = (p: Partial<RuleEdit>) => { dirty.current = true; setChk(null); setErr(null); setE((x) => ({ ...x, ...p })); };
  useEffect(() => {                                        // check it shortly after the last change
    const id = ++seq.current;
    const t = setTimeout(() => api.ruleConvert({ type, ...e }).then((r) => { if (id !== seq.current) return;
      if (r.clean) { setCell(r.notes); setE((x) => ({ ...x, ...r.clean })); return; }       // a notebook cell: shown as clean content
      setChk(r); if (e.format === "auto") setE((x) => ({ ...x, format: r.format })); })
      .catch((x) => id === seq.current && setErr(x.message)), 350);
    return () => clearTimeout(t);
  }, [e, type]);
  const yamlMode = e.format === "yaml", fmt = e.format === "auto" ? chk?.format || "text" : e.format;
  const toFormat = (f: string) => {                        // the same rules in another format; unfinished content stays as it is
    if (!chk?.yaml) { set({ format: f }); return; }
    api.ruleFormat(chk.yaml, f).then((x) => { setNote(x.note); set(x); }).catch((x) => setErr(x.message));
  };
  const nm = name.trim(), taken = nm !== name0 && names.includes(nm), renamed = !isNew && nm !== name0 && !!nm, badName = !/^[A-Za-z0-9_.-]{1,64}$/.test(nm);
  const save = (b: boolean) => chk?.yaml && api.rulePut(isNew ? nm : name0, chk.yaml, isNew, renamed ? nm : undefined, example).then(() => { toast(`saved ${nm}`, "ok"); onSaved(nm, b); }).catch((x) => setErr(x.message));
  const close = () => { if (!dirty.current || confirm("Close without saving?")) onClose(); };
  const ready = !!chk?.yaml && !badName && !taken;
  return (
    <Modal huge title={isNew ? `New ${st.name} model` : `${st.name} · ${name0}`} onClose={close}
      actions={<><button className="btn" onClick={close}>Close</button><button className={`btn ${canBuild ? "" : "primary"}`} disabled={!ready} onClick={() => save(false)}>Save</button>
        {canBuild && <button className="btn primary" disabled={!ready} onClick={() => save(true)}>Save & build</button>}</>}>
      <div className="rule-ed4">
        <div className="rule-top">
          <div className="rule-nf">
            <div className="field"><label>name</label><TextIn value={name} onChange={(v) => { dirty.current = true; setName(v.replace(/[^A-Za-z0-9_.-]/g, "_")); }} placeholder="my_model" disabled={!isNew && !canBuild} /></div>
            <div className="field"><label>format</label><span className="seg">{formats.map((f) => <a key={f} className={fmt === f ? "on" : ""} onClick={() => fmt !== f && toFormat(f)}>{{ text: "Text", csv: "CSV", json: "JSON", yaml: "YAML" }[f]}</a>)}</span></div>
          </div>
          <div className="field"><label>description (optional)</label><TextIn value={yamlMode ? "" : e.description} onChange={(v) => set({ description: v })} disabled={yamlMode} placeholder={yamlMode ? "in the YAML" : ""} /></div>
          {(taken || renamed) && <div className={`help ${taken ? "r" : ""}`} style={{ gridColumn: "1 / -1" }}>{taken ? "there is already a model with this name" : `${name0} becomes ${nm}, in the flows that use it too; saved pipelines keep working`}</div>}
        </div>
        <div className="rule-pane">
          <textarea className="in rule-yaml" spellCheck={false} value={e.content} placeholder={EXAMPLE[type][fmt]} onChange={(x) => { if (!x.target.value.trim()) setCell([]); set({ content: x.target.value }); }}
            onPaste={() => { if (!e.content.trim()) setTimeout(() => setE((x) => ({ ...x, format: "auto" })), 0); }} />
        </div>
        <div className="rule-pane">
          <div className="lblrow" style={{ margin: 0, alignItems: "center" }}><div className="help">{HELP[type][fmt]}{yamlMode ? "" : " · or paste the whole notebook cell"}{note ? ` · ${note}` : ""}</div>
            {!e.content.trim() && <button className="btn small" style={{ flex: "none" }} onClick={() => set({ content: EXAMPLE[type][fmt], format: fmt })}>insert an example</button>}</div>
          {err && <div className="errbox">{err}</div>}
          {chk && (chk.errors.length > 0 && (e.content.trim() || e.dictionary) ? <div className="errbox">{chk.errors.join(" · ")}</div>
            : chk.yaml ? <div className="mono g">✓ {type === "contextual" ? `finds ${chk.labels.join(", ")}` : `${chk.rows.length} ${st.item === "regex" ? "rules" : "phrases"} · ${chk.labels.join(", ")}`}</div> : <div className="note">paste or type the content on the left</div>)}
          {cell.length > 0 && <div className="cellnote"><b>{cell[0]}</b>{cell.slice(1).map((x) => <div key={x}>· {x}</div>)}</div>}
          {chk?.notes.map((x) => <div key={x} className="note">{x}</div>)}
          {yamlMode && <div className="note">the label, parameters and description are in the YAML</div>}
          {!yamlMode && type !== "contextual" && <div className="field"><label>default label (for lines without one)</label><TextIn value={e.label} onChange={(v) => set({ label: v.trim() })} placeholder="e.g. HOSPITAL" /></div>}
          {!yamlMode && Object.keys(options).length > 0 && <div><div className="m" style={{ marginBottom: 4 }}>annotator parameters</div><div className="optgrid">{Object.keys(options).map((o) => { const on = e.options[o] ?? options[o]; return (
            <label key={o} className="cb" title={OPT_HELP[o]}><input type="checkbox" checked={on} onChange={(x) => set({ options: { ...options, ...e.options, [o]: x.target.checked } })} /><span className="mono">.set{o[0].toUpperCase() + o.slice(1)}(<b className={on ? "g" : "muted"}>{on ? "True" : "False"}</b>)</span></label>); })}</div></div>}
          {!yamlMode && type === "contextual" && <DictIn d={e.dictionary} onChange={(d) => set({ dictionary: d })} />}
          {!!chk?.rows.length && <table><thead><tr><th>#</th><th>{st.item}</th><th>label</th></tr></thead>
            <tbody>{[...chk.rows].sort((a, b) => Number(!!b.error) - Number(!!a.error) || a.line - b.line).slice(0, 300).map((x, i) => <tr key={i}><td className="mono dim">{x.line}</td>
              <td className="mono" style={{ wordBreak: "break-all" }}>{x.text.length > 200 ? x.text.slice(0, 200) + "…" : x.text}{x.error && <div className="r" style={{ fontSize: 11.5 }}>{x.error}</div>}</td><td className="mono" style={{ color: labelColor(x.label || "?") }}>{x.label || "—"}</td></tr>)}</tbody></table>}
          {(chk?.rows.length || 0) > 300 && <div className="note">the first 300 of {chk!.rows.length}</div>}
        </div>
        <RuleTry pane="rule-pane low" text={example} onText={(t) => { dirty.current = true; setExample(t); }} src={chk?.yaml ? { yaml: chk.yaml } : null} why="the rules above are not complete yet" extra={<span className="m">saved with the model</span>} />
      </div>
    </Modal>
  );
}

function DictIn({ d, onChange }: { d: RuleDict | null; onChange: (d: RuleDict | null) => void }) {
  return (
    <div className="field mt"><div className="lblrow"><label>dictionary CSV (optional; it replaces the regex)</label>
      {d && <div style={{ width: 210 }}><Select value={d.orientation || "horizontal"} options={[{ value: "horizontal", label: "one entry per row" }, { value: "vertical", label: "one entry per column" }]} onChange={(v) => onChange({ ...d, orientation: v })} /></div>}</div>
      <textarea className="in" rows={4} spellCheck={false} style={{ font: "12px/1.5 var(--mono)", width: "100%" }} value={d?.content || ""} placeholder={"female,woman,girl,lady,she,her\nmale,man,boy,gentleman,he,him"}
        onChange={(x) => onChange(x.target.value ? { orientation: "horizontal", ...d, content: x.target.value, delimiter: undefined } : null)} />
      <div className="help">first the normalized value, then the words that mean it</div></div>
  );
}

/** a rule-based stage in the Flow: which model it builds (its name is the stage's output, the model's box) */
export function RuleSetSelect({ value, onChange, edit, type }: { value: string; onChange: (v: string) => void; edit: boolean; type?: string }) {
  const { go, cat, reloadCat, toast } = useApp();
  const [r, reload] = usePoll(api.rules, 0, [ruleSig(cat)]);
  const [ed, setEd] = useState<Open | null>(null);
  const cur = (r?.rules || []).find((s) => s.name === value), t = type || cur?.type || "regex";
  const sets = (r?.rules || []).filter((s) => s.type === t || s.name === value);
  return (
    <div className="sec"><div className="lblrow"><h4>model</h4>{edit && <span className="uploads"><button className="btn small" onClick={() => setEd({ name: "", isNew: true, edit: blank(t) })}>+ New</button><RuleUpload type={t} onDone={onChange} onOpen={setEd} /></span>}</div>
      {!r ? <div className="note">loading…</div> : !edit
        ? <div className="inrow"><span className="nm">{value || "—"}</span><span className="m" style={{ marginLeft: "auto" }}>{cur ? `${cur.label} · ${cur.size} ${cur.unit}` : "not found"}</span></div>
        : sets.map((s) => (
          <label key={s.name} className="cb" style={{ display: "flex", gap: 8, alignItems: "flex-start", margin: "5px 0", cursor: s.error ? "not-allowed" : "pointer" }}>
            <input type="radio" name="rule_set" checked={s.name === value} disabled={!!s.error} onChange={() => onChange(s.name)} />
            <span style={{ flex: 1, minWidth: 0 }}><b className="mono">{s.name}</b> <Labels s={s} /><span className="m">{s.size} {s.unit} · </span><span className={`m ${STATE[s.state]?.cls}`}>{STATE[s.state]?.label}</span>
              {s.error && <div className="r" style={{ fontSize: 11.5 }}>{s.error}</div>}</span>
            {!s.uploaded && <span className="link" onClick={(x) => { x.preventDefault(); api.ruleGet(s.name).then((g) => setEd({ name: s.name, isNew: false, edit: g.edit, example: g.example })).catch((q) => toast(q.message, "err")); }}>edit</span>}
          </label>))}
      {edit && value && r && !cur && <div className="need">{value} not found: pick or make a model</div>}
      {edit && cur && type && cur.type !== type && <div className="need">{value} is a {STAGE[cur.type]?.name} model: use that stage</div>}
      {r && edit && !sets.length && <div className="note">no {STAGE[t].name} models yet</div>}
      <div className="note">running the stage builds the model · connect its box to Build Pipeline · <span className="link" onClick={() => go(`#/stage/${STAGE[t].key}`)}>all {STAGE[t].name} models →</span></div>
      {ed && <RuleEditor type={t} {...ed} sample={r?.example || ""} canBuild={false} names={(r?.rules || []).map((s) => s.name)} options={r?.options?.[t] || {}} onClose={() => setEd(null)} onSaved={(n) => { setEd(null); reload(); reloadCat(); onChange(n); }} />}
    </div>
  );
}

/** Build Pipeline's rule stages on its page (in the Flow: connect the models' boxes instead): params.rules */
export function RulePicker({ value, onChange, edit }: { value: any; onChange: (v: string[]) => void; edit: boolean }) {
  const { cat } = useApp();
  const [r] = usePoll(api.rules, 0, [ruleSig(cat)]);
  const chosen = asList(value), sets = r?.rules || [];
  return (
    <div className="sec"><h4>rule-based models of this stage</h4>
      {chosen.map((n) => { const s = sets.find((x) => x.name === n); return <div key={n} className="inrow"><span className="nm">{n}</span><span className="m" style={{ marginLeft: "auto" }}>{s ? `${STAGE[s.type]?.name} · ${s.label}` : "not found"}</span>
        {edit && <span className="x" title="remove" onClick={() => onChange(chosen.filter((x) => x !== n))}>✕</span>}</div>; })}
    </div>
  );
}
