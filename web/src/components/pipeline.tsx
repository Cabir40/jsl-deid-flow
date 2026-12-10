import { Fragment, useEffect, useRef, useState } from "react";
import { api, type AnnField, type Annotator, type PStage } from "../api";
import { annotators, brief, changeModel, changeSetting, columnsAbove, connectStages, dropInput, fieldsOf, fits, hubName, hubType, inputsOf, insertStage, modelKey, modelType, moveStage, removeStage, renameOut, rolesOf, settings, stageProblems, stageTitle, unread, type Model } from "../pipeline";
import { KIND_LABEL, toField } from "../stages";
import { FieldInput } from "./fields";
import { COL_COLOR, PipelineGraph } from "./pipegraph";
import { Select, TextIn, useApp } from "./ui";

const GROUPS = [["text", "text"], ["ner", "NER, step by step"], ["chunks", "chunks"], ["output", "output"]];

/** what can be inserted at a place: the annotators, and every model by its name */
function Inserter({ models, used, onPick, onClose }: { models: Model[]; used: Set<string>; onPick: (type: string, m?: Model) => void; onClose: () => void }) {
  const { cfg } = useApp();
  const T = Object.entries(annotators(cfg));
  return (
    <div className="pins">
      <header>insert here<span className="spacer" style={{ flex: 1 }} /><button className="btn small" onClick={onClose}>Done</button></header>
      {GROUPS.slice(0, 2).map(([g, label]) => <div key={g}><span>{label}</span><div className="row">{T.filter(([, t]) => t.group === g).map(([k, t]) => <button key={k} className="btn small" title={t.note} onClick={() => onPick(k)}>{t.title || k}</button>)}</div></div>)}
      {T.filter(([, t]) => t.kinds).map(([k, t]) => {
        const ms = models.filter((m) => fits(cfg, k, m));
        return <div key={k}><span>{t.title}</span><div className="row">{ms.map((m) => <button key={modelKey(m)} className="btn small" disabled={used.has(modelKey(m))} title={used.has(modelKey(m)) ? "in the pipeline already" : `${KIND_LABEL[m.kind]} · ${m.detail}`} onClick={() => onPick(k, m)}>{m.ref}{m.kind === "pretrained" && <i className="hubtag">hub</i>}</button>)}
          <button className="btn small hub" title="an empty stage: pick or type its model there" onClick={() => onPick(k)}>＋ by Models Hub name…</button></div></div>; })}
      {GROUPS.slice(2).map(([g, label]) => <div key={g}><span>{label}</span><div className="row">{T.filter(([, t]) => t.group === g).map(([k, t]) => <button key={k} className="btn small" title={t.note} onClick={() => onPick(k)}>{t.title || k}</button>)}</div></div>)}
    </div>
  );
}

/** a stage's model: pick one, or type the name of a JSL Models Hub model (added to the app; downloaded by the first build) */
function ModelBox({ type, t, cur, choices, used, onPick }: { type: string; t: Annotator; cur?: PStage["model"]; choices: Model[]; used: Set<string>; onPick: (m: Model) => void }) {
  const { toast, reloadCat } = useApp();
  const [q, setQ] = useState<string | null>(null);                // what is typed; null: closed
  const [busy, setBusy] = useState(false);
  const inp = useRef<HTMLInputElement>(null), has = (x: string) => !q || x.toLowerCase().includes(q.trim().toLowerCase());
  const mine = choices.filter((m) => (has(m.ref) || has(hubName(m))) && (modelKey(m) === modelKey(cur) || !used.has(modelKey(m))));
  const known = new Set(choices.filter((m) => m.kind === "pretrained").map(hubName)), hub = (t.hub || []).filter((h) => !known.has(h) && has(h));
  const typed = (q || "").trim(), other = typed.length > 4 && !known.has(typed) && !(t.hub || []).includes(typed) && !choices.some((m) => m.ref === typed) ? typed : "";
  const good = other && hubType(other) && (["hub_regex", "hub_rules", "hub_stage"].includes(hubType(other)!) === (type === "rules"));
  const done = () => { setQ(null); inp.current?.blur(); };
  const pick = (m: Model) => { onPick(m); done(); };
  const add = (name: string) => {
    const label = ({ multitask: "zero-shot multitask", zero_shot: "zero-shot NER", flashbert: "FlashBERT", hub_regex: "regex matcher", hub_rules: "rule model", hub_stage: "stage of a JSL pipeline" } as Record<string, string>)[hubType(name)!] || "clinical NER";
    setBusy(true);
    api.libImport({ kind: "pretrained", name, source: { type: "jsl", ref: name }, relink_bert: null })
      .then(() => { reloadCat(); pick({ kind: "pretrained", ref: name, source: "config", detail: `${name} · ${label}` }); toast(`${name} added: the first build downloads it`, "ok"); })
      .catch((e) => toast(e.message, "err")).finally(() => setBusy(false));
  };
  const enter = () => { const m = choices.find((x) => x.ref === typed) || choices.find((x) => x.kind === "pretrained" && hubName(x) === typed); if (m) pick(m); else if ((t.hub || []).includes(typed) || good) add(typed); else if (mine.length === 1 && !hub.length) pick(mine[0]); else if (!mine.length && hub.length === 1) add(hub[0]); };
  return (
    <div className="field pinputs"><label>model</label>
      <input ref={inp} className="in" spellCheck={false} disabled={busy} value={q ?? cur?.ref ?? ""} placeholder="pick, or type a Models Hub name" onFocus={() => setQ("")} onBlur={() => setQ(null)}
        onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") enter(); if (e.key === "Escape") done(); }} />
      <span className="mcaret">▾</span>
      {q != null && <div className="pmenu" onMouseDown={(e) => e.preventDefault()}>
        {other && (good ? <a className="hubadd" onClick={() => add(other)}>⬇ {other}<span>from the Models Hub</span></a>
          : !mine.length && !hub.length && <div className="note">{type === "rules" ? "another Models Hub name: it ends with _parser or _matcher" : "another Models Hub name: it starts with ner_, zeroshot_, flashbert_token_classifier_ner or bert_token_classifier_ner"}</div>)}
        {mine.length > 0 && <h6>in the app</h6>}
        {mine.map((m) => <a key={modelKey(m)} className={modelKey(m) === modelKey(cur) ? "on" : ""} title={m.detail} onClick={() => pick(m)}>{m.ref}<span>{KIND_LABEL[m.kind]}</span></a>)}
        {hub.length > 0 && <h6>JSL Models Hub</h6>}
        {hub.map((h) => <a key={h} onClick={() => add(h)}>⬇ {h}</a>)}
      </div>}
    </div>
  );
}

/** a stage's inputs (the annotator's inputCols): the chosen columns, and a list to tick any column above that it can take */
function InputCols({ stages, i, models, onChange }: { stages: PStage[]; i: number; models: Model[]; onChange: (s: PStage[]) => void }) {
  const { cfg, toast } = useApp();
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const f = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", f);
    return () => document.removeEventListener("mousedown", f);
  }, [open]);
  const s = stages[i], t = annotators(cfg)[s.type], roles = rolesOf(t, s, modelType(cfg, s.model, models)), has = inputsOf(cfg, s, models), many = roles.some((r) => r.many);
  if (!t.reads) return <div className="field"><label>inputs</label><div className="pcols box off"><span className="pcol">text&nbsp;</span></div></div>;
  const free = columnsAbove(cfg, stages, i).map((x, k) => ({ ...x, k })).filter((x) => roles.some((r) => r.type === x.type));
  const add = (k: number) => { const n = connectStages(cfg, stages, k, i, models); if (typeof n === "string") toast(n, "err"); else onChange(n); };
  const swap = (k: number) => { const c = has.map((x) => x.col); [c[k - 1], c[k]] = [c[k], c[k - 1]]; onChange(stages.map((x, n) => (n === i ? { ...x, in: { ...x.in, chunks: c } } : x))); };
  return (
    <div className="field pinputs" ref={box}><label>inputs{many ? " · in this order" : ""}</label>
      <div className={`pcols box ${open ? "open" : ""}`} onClick={() => setOpen(!open)}>
        {has.map((x, k) => { const ok = free.some((y) => y.col === x.col && y.type === x.type); return (
          <span key={`${x.role}:${x.col}`} className={`pcol ${ok ? "" : "gone"}`} style={ok ? { color: COL_COLOR[x.type] } : undefined} title={`${x.type} column`} onClick={(e) => e.stopPropagation()}>{many && <i>{k + 1}</i>}{x.col}
            {many && k > 0 && <button title="earlier" onClick={() => swap(k)}>↑</button>}<button title="take it out" onClick={() => onChange(dropInput(stages, i, x.col))}>✕</button></span>); })}
        {!has.length && <span className="muted">choose…</span>}<span className="caret">▾</span></div>
      {open && <div className="pmenu">
        {free.map((x) => { const on = has.some((y) => y.col === x.col); return (
          <label key={x.k}><input type="checkbox" checked={on} onChange={() => (on ? onChange(dropInput(stages, i, x.col)) : add(x.k))} /><b style={{ color: COL_COLOR[x.type] }}>{x.col}</b><span>{x.type} · {x.k + 1} {stageTitle(annotators(cfg)[stages[x.k].type], stages[x.k])}</span></label>); })}
        {!free.length && <div className="note">no {[...new Set(roles.map((r) => r.type))].join(" or ")} column above this stage</div>}
        {!many && free.length > 0 && <div className="note">{roles.length > 1 ? `one of each: ${roles.map((r) => (roles.filter((x) => x.type === r.type).length > 1 ? r.key : r.type)).join(" + ")}` : `one ${roles[0]?.type} column`}</div>}
      </div>}
    </div>
  );
}

/** a Custom Pipeline: its list of stages (a line each; click one to open its columns and settings; insert, delete, move) and, beside it,
 *  the same stages as a graph. models: what its NER / rule stages can use */
export function PipelineEditor({ stages, models, onChange }: { stages: PStage[]; models: Model[]; onChange: (s: PStage[]) => void }) {
  const { cfg, toast } = useApp();
  const [at, setAt] = useState<number | null>(null);              // the place an insert menu is open at
  const [open, setOpen] = useState<number | null>(null);          // the stage whose settings are open
  const [hover, setHover] = useState<number | null>(null);
  const [drag, setDrag] = useState<number | null>(null), [over, setOver] = useState<number | null>(null);   // a row dragged by its number
  const box = useRef<HTMLDivElement>(null);
  const T = annotators(cfg), used = new Set(stages.map((s) => modelKey(s.model)).filter(Boolean));
  const put = (i: number, s: PStage) => onChange(stages.map((x, k) => (k === i ? s : x)));
  const move = (i: number, to: number) => {
    if (to < 0 || to >= stages.length || to === i) return;
    onChange(moveStage(stages, i, to - i)); setAt(null); setHover(null);
    if (open != null) setOpen(open === i ? to : open > i && open <= to ? open - 1 : open < i && open >= to ? open + 1 : open);
  };
  const del = (i: number) => { onChange(removeStage(stages, i)); setAt(null); setHover(null); setOpen(open == null || open === i ? null : open > i ? open - 1 : open); };
  const show = (i: number | null) => { setOpen(i); if (i != null) setTimeout(() => box.current?.querySelectorAll(".pstep")[i]?.scrollIntoView?.({ block: "nearest", behavior: "smooth" }), 30); };
  const gap = (i: number) => at === i
    ? <Inserter models={models} used={used} onClose={() => setAt(null)} onPick={(type, m) => { onChange(insertStage(cfg, stages, i, type, m, models)); if (T[type].kinds && !m) { setAt(null); setOpen(i); setTimeout(() => box.current?.querySelector<HTMLInputElement>(".pstep.open .pleft input")?.focus(), 60); return; }
        if (open != null && open >= i) setOpen(open + 1); setAt(i + 1); }} />
    : <div className="pgap"><button title="insert a stage here" onClick={() => setAt(i)}>＋</button></div>;
  const body = (s: PStage, i: number, t: Annotator, mt: string) => {
    const v = settings(t, s), choices = t.kinds ? models.filter((m) => fits(cfg, s.type, m)) : [], fs = fieldsOf(t, s, mt), m = choices.find((x) => modelKey(x) === modelKey(s.model));
    const field = (f: AnnField) => <FieldInput key={f.key} compact f={{ ...toField(f), show: undefined }} params={v} art={null} onChange={(x) => onChange(changeSetting(cfg, stages, i, f.key, x))} />;
    const right = fs.filter((f) => f.side !== "left"), page = { contextual: "contextual_parser", regex: "regex_matcher", phrases: "text_matcher" }[(m?.detail || "").split(" · ")[0]];
    return (
      <div className="pb">
        <div className="pleft">
          {t.kinds && <ModelBox type={s.type} t={t} cur={s.model} choices={choices} used={used} onPick={(x) => onChange(changeModel(cfg, stages, i, x, [...models, x]))} />}
          {fs.filter((f) => f.side === "left").map(field)}
          <InputCols stages={stages} i={i} models={models} onChange={onChange} />
          <div className="field"><label>output</label><TextIn value={s.out} onChange={(x) => onChange(renameOut(stages, i, x.trim()))} /></div>
        </div>
        <div className="pright">
          <div className="note">{s.model ? `${KIND_LABEL[s.model.kind]} · ${m?.detail || "not found"}` : t.kinds ? "choose a model on the left, or type a Models Hub name" : t.note}
            {s.model?.kind === "rule_based" && page && <> · <a className="link" href={`#/stage/${page}`}>edit its rules →</a></>}</div>
          {right.length > 0 && <div className="form">{right.map(field)}</div>}
          {!t.kinds && <details className="pmore" open={!!s.more || !right.length}><summary title="one per line, named as the annotator's parameters; they win over the settings above">other parameters</summary>
            <textarea className="in" rows={2} spellCheck={false} placeholder={t.more || "parameter: value"} value={s.more || ""} onChange={(e) => put(i, { ...s, more: e.target.value })} /></details>}
        </div>
      </div>);
  };
  return (
    <div className="pipewrap"><div className="pipe2">
      <div className="pipe" ref={box} onMouseLeave={() => setHover(null)}>
        {stages.map((s, i) => {
          const t = T[s.type], mt = modelType(cfg, s.model, models), bad = stageProblems(cfg, stages, i, models), lost = !bad.length && unread(cfg, stages, i);
          const reads = inputsOf(cfg, s, models).map((x) => x.col), few = t ? [...(t.kinds ? [s.model?.kind === "pretrained" ? `${t.title} · hub` : t.title!] : []), ...brief(t, s, mt)] : [];
          return (
            <Fragment key={i}>
              {gap(i)}
              <div className={`pstep ${open === i ? "open" : ""} ${bad.length || lost ? "bad" : ""} ${drag != null && over === i && drag !== i ? (drag > i ? "dropup" : "dropdown") : ""}`} data-type={s.type} data-out={s.out} onMouseEnter={() => setHover(i)}
                onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); const k = parseInt(e.dataTransfer.getData("text/plain"), 10); if (stages[k]) move(k, i); setDrag(null); setOver(null); }} onDragEnter={() => setOver(i)}>
                <div className="pl" onClick={() => setOpen(open === i ? null : i)}>
                  <div className="pn" draggable title="drag to move" onDragStart={(e) => { e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", String(i)); setTimeout(() => setDrag(i)); }} onDragEnd={() => { setDrag(null); setOver(null); }} style={{ color: COL_COLOR[t?.makes || ""] }}>{i + 1}</div>
                  <b className="pt">{stageTitle(t, s)}</b>
                  <div className="pio" title={`${reads.join(", ") || "text"} → ${s.out}`}><span>{!t?.reads ? "text" : reads.length > 1 && s.in?.chunks ? `${reads.length} columns` : reads.join(", ") || "—"}</span> <i>→</i> <b style={{ color: COL_COLOR[t?.makes || ""] }}>{s.out}</b></div>
                  <div className="pf" title={few.join("\n")}>{few.join(" · ")}</div>
                  <div className="pact" onClick={(e) => e.stopPropagation()}><button title="move up" disabled={i === 0} onClick={() => move(i, i - 1)}>↑</button>
                    <button title="move down" disabled={i === stages.length - 1} onClick={() => move(i, i + 1)}>↓</button>
                    <button className="del" title="delete this stage" onClick={() => del(i)}>✕</button></div>
                </div>
                {bad.map((b) => <div key={b} className="need">{b}</div>)}
                {lost && <div className="need">no stage below has {s.out} as input: its chunks are not used</div>}
                {open === i && t && body(s, i, t, mt)}
              </div>
            </Fragment>);
        })}
        {gap(stages.length)}
      </div>
      <PipelineGraph stages={stages} models={models} open={open} hover={hover} onOpen={show} onCut={(a, b) => onChange(dropInput(stages, b, stages[a].out))}
        onConnect={(a, b) => { const n = connectStages(cfg, stages, a, b, models); if (typeof n === "string") toast(n, "err"); else { onChange(n); show(b); } }} />
    </div></div>
  );
}

/** the same list, short (the Flow inspector) */
export function PipelineList({ stages }: { stages: PStage[] }) {
  const { cfg } = useApp();
  const T = annotators(cfg);
  return <ol className="plist">{stages.map((s, i) => <li key={i}><span>{i + 1}</span>{s.model?.ref || T[s.type]?.title || s.type}<code title={s.out}>{s.out}</code></li>)}</ol>;
}
