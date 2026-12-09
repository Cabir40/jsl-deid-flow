import { useState } from "react";
import { api, type Artifact, type RuleSetInfo } from "../api";
import { usePoll } from "../util";
import { labelColor, Marked } from "./dataview";
import { Modal, useApp } from "./ui";
import { UploadButton } from "./upload";

const TYPE_NAME: Record<string, string> = { regex: "RegexMatcher", contextual: "ContextualParser", phrases: "TextMatcher" };
const SAMPLE = "DR GARCIA WILL BE IN MEDICAL ARTS BUILDING.\nConsent obtained, witnessed by Anna Lopez APRN/ Maria Perez / John Brown ARNP.\n"
  + "Baker, Ana RN - 06/29/2021 5:23 EDT\nCreated By: Miller, Tom R RN; Reaction Status: Active; Updated By: Miller, Tom R RN\n"
  + "Recorder: Novak, Peter W APRN; Responsible Provider: Novak, Peter W APRN\nRead by: Smith ON: 01/02/2021. Patient: Doe, Jane MRN 123. Seen by CT today.\n"
  + "Transferred to Lakeside General Emergency Room. SLIDES WERE STAINED AT ACME MOLECULAR LABS AND READ BY THE RIVERSIDE HOSPITAL OF SPRINGFIELD PATHOLOGY DEPARTMENT. Recent Labs reviewed.";

/** changes when a rule set is uploaded or removed: the lists load again */
const ruleCount = (cat: Artifact[] | null) => (cat || []).filter((a) => a.kind === "rule_based").length;
const asList = (v: any): string[] => (Array.isArray(v) ? v : String(v || "").split(",")).map((x) => String(x).trim()).filter(Boolean);

/** the stage page of the rule sets of a type (Contextual parser / Regex matcher / Text matcher) */
export const ruleStage = (type?: string) => ({ contextual: "contextual_parser", regex: "regex_matcher", phrases: "text_matcher" } as Record<string, string>)[type || ""] || "regex_matcher";

/** a rule-based stage: which rule set it builds (its name is the stage's output, the rule set box); type: only the
 *  rule sets of that type (the stage's rule_type) */
export function RuleSetSelect({ value, onChange, edit, type, stage }: { value: string; onChange: (v: string) => void; edit: boolean; type?: string; stage?: string }) {
  const { go, cat } = useApp();
  const [r] = usePoll(api.rules, 0, [ruleCount(cat)]);
  const sets = (r?.rules || []).filter((s) => !type || s.type === type || s.name === value);
  const cur = sets.find((s) => s.name === value);
  return (
    <div className="sec"><div className="lblrow"><h4>rule set</h4>{edit && <span className="uploads"><UploadButton kind="rule_based" small ruleType={type} onDone={onChange} /></span>}</div>
      {!r ? <div className="note">loading…</div> : !edit
        ? <div className="inrow"><span className="nm">{value || "—"}</span><span className="m" style={{ marginLeft: "auto" }}>{cur ? `${TYPE_NAME[cur.type] || cur.type} · ${cur.label} · ${cur.size} ${cur.unit}` : "not found"}</span></div>
        : sets.map((s) => (
          <label key={s.name} className="cb" style={{ display: "flex", gap: 8, alignItems: "flex-start", margin: "5px 0", cursor: s.error ? "not-allowed" : "pointer" }}>
            <input type="radio" name="rule_set" checked={s.name === value} disabled={!!s.error} onChange={() => onChange(s.name)} />
            <span><b className="mono">{s.name}</b> <span className="mono" style={{ color: labelColor(s.label || "?") }}>{s.label}</span>
              <span className="m"> · {TYPE_NAME[s.type] || s.type} · {s.size} {s.unit}{s.source === "yours" ? " · yours" : ""}</span>
              {s.error ? <div className="r" style={{ fontSize: 11.5 }}>{s.error}</div> : s.description && <div className="note" style={{ margin: 0 }}>{s.description}</div>}</span>
          </label>))}
      {edit && value && !cur && <div className="need">rule set {value} not found</div>}
      {edit && cur && type && cur.type !== type && <div className="need">{value} is a {TYPE_NAME[cur.type] || cur.type} rule set: use the {TYPE_NAME[cur.type] || cur.type} stage</div>}
      {r && edit && !sets.length && <div className="note">no {TYPE_NAME[type || ""] || ""} rule sets yet: make one on the stage page</div>}
      <div className="note">builds models/rule_based/{value || "<name>"}/model and tries it on an example note · connect its box to Build Pipeline · <span className="link" onClick={() => go(`#/stage/${stage && stage !== "rule_based" ? stage : ruleStage(cur?.type || type)}`)}>edit rule sets →</span></div>
    </div>
  );
}

/** Build Pipeline's rule stages on its page (in the Flow: connect rule set boxes instead): params.rules */
export function RulePicker({ value, onChange, edit }: { value: any; onChange: (v: string[]) => void; edit: boolean }) {
  const { go, cat } = useApp();
  const [r] = usePoll(api.rules, 0, [ruleCount(cat)]);
  const chosen = asList(value);
  const sets = r?.rules || [];
  const toggle = (n: string) => onChange(chosen.includes(n) ? chosen.filter((x) => x !== n) : [...chosen, n]);
  return (
    <div className="sec"><h4>rule stages</h4>
      {!r ? <div className="note">loading…</div> : !edit
        ? (chosen.length ? chosen.map((n) => { const s = sets.find((x) => x.name === n); return (
            <div key={n} className="inrow"><span className="nm">{n}</span><span className="m" style={{ marginLeft: "auto" }}>
              {s ? `${TYPE_NAME[s.type] || s.type} · ${s.label}` : "not found"}</span></div>); })
          : <div className="note">none: the base's own rules only</div>)
        : sets.map((s) => (
          <label key={s.name} className="cb" style={{ display: "flex", gap: 8, alignItems: "flex-start", margin: "5px 0", cursor: s.error ? "not-allowed" : "pointer" }}>
            <input type="checkbox" checked={chosen.includes(s.name)} disabled={!!s.error && !chosen.includes(s.name)} onChange={() => toggle(s.name)} />
            <span><b className="mono">{s.name}</b> <span className="mono" style={{ color: labelColor(s.label || "?") }}>{s.label}</span>
              <span className="m"> · {TYPE_NAME[s.type] || s.type} · {s.size} {s.unit}{s.source === "yours" ? " · yours" : ""}</span>
              {s.error ? <div className="r" style={{ fontSize: 11.5 }}>{s.error}</div> : s.description && <div className="note" style={{ margin: 0 }}>{s.description}</div>}</span>
          </label>))}
      {edit && chosen.some((n) => !sets.some((s) => s.name === n)) && <div className="need">not found: {chosen.filter((n) => !sets.some((s) => s.name === n)).join(", ")}</div>}
      <div className="note">each rule set becomes a stage before the pipeline's rule merger; its chunks are merged with the base's rule chunks · <span className="link" onClick={() => go("#/stage/regex_matcher")}>edit rule sets →</span></div>
    </div>
  );
}

/** the rule sets (of a type, on its stage's page): built-in and yours, with an editor that checks and tests them */
export function RuleSetsCard({ type }: { type?: string }) {
  const { toast, cat } = useApp();
  const [r0, reload] = usePoll(api.rules, 0, [ruleCount(cat)]);
  const r = r0 && { ...r0, rules: r0.rules.filter((s) => !type || s.type === type || (s.error && !s.type)),
    templates: Object.fromEntries(Object.entries(r0.templates).filter(([t]) => !type || t === type)) };
  const [ed, setEd] = useState<{ name: string; yaml: string; builtin: boolean; isNew: boolean } | null>(null);
  const open = (s: RuleSetInfo) => api.ruleGet(s.name).then((x) => setEd({ name: x.name, yaml: x.yaml, builtin: x.source === "built-in", isNew: false })).catch((e) => toast(e.message, "err"));
  const remove = (s: RuleSetInfo) => { if (confirm(`Delete your rule set ${s.name}?`)) api.ruleDelete(s.name).then(() => { toast(`deleted ${s.name}`); reload(); }).catch((e) => toast(e.message, "err")); };
  return (
    <div className="card mt">
      <header><span className="t">{type ? `${TYPE_NAME[type] || type} rule sets` : "Rule sets"}</span><span className="m">rule stages Build Pipeline can add · yours are kept in {r?.home || "rules/"}</span><span className="spacer" />
        {Object.keys(r?.templates || {}).map((t) => <button key={t} className="btn small" onClick={() => setEd({ name: "", yaml: r!.templates[t], builtin: false, isNew: true })}>+ new {TYPE_NAME[t]}</button>)}</header>
      {!r ? <div className="empty">loading…</div> : !r.rules.length ? <div className="empty">no {type ? `${TYPE_NAME[type] || type} ` : ""}rule sets yet: + new above</div> :
        <table><thead><tr><th>name</th><th>label</th><th>type</th><th>size</th><th>description</th><th>from</th><th></th></tr></thead>
          <tbody>{r.rules.map((s) => (
            <tr key={s.name}><td className="mono">{s.name}</td><td className="mono" style={{ color: labelColor(s.label || "?") }}>{s.label}</td>
              <td>{TYPE_NAME[s.type] || s.type || "—"}</td><td className="mono">{s.size} {s.unit}</td>
              <td>{s.error ? <span className="r">{s.error}</span> : s.description}</td><td>{s.source}</td>
              <td className="nw"><button className="btn small" onClick={() => open(s)}>Edit / test</button>{" "}
                {s.source === "yours" && <button className="btn small danger" onClick={() => remove(s)}>Delete</button>}</td></tr>))}</tbody></table>}
      {ed && <RuleEditor {...ed} onClose={() => setEd(null)} onSaved={() => { reload(); }} />}
    </div>
  );
}

function RuleEditor({ name: name0, yaml: yaml0, builtin, isNew, onClose, onSaved }: { name: string; yaml: string; builtin: boolean; isNew: boolean; onClose: () => void; onSaved: () => void }) {
  const { toast } = useApp();
  const [name, setName] = useState(name0);
  const [yaml, setYaml] = useState(yaml0);
  const [sample, setSample] = useState(SAMPLE);
  const [res, setRes] = useState<{ spans: any[]; note: string | null } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const test = () => { setBusy(true); api.ruleTest(yaml, sample, name).then((x) => { setRes(x); setErr(null); }).catch((e) => { setErr(e.message); setRes(null); }).finally(() => setBusy(false)); };
  const save = () => {
    if (!name.trim()) return setErr("give it a name (letters, digits, _ . -)");
    api.rulePut(name.trim(), yaml).then(() => { toast(`saved rule set ${name.trim()}`, "ok"); setErr(null); onSaved(); onClose(); }).catch((e) => setErr(e.message));
  };
  return (
    <Modal huge title={isNew ? "New rule set" : `Rule set · ${name0}${builtin ? " (built-in)" : ""}`} onClose={onClose}
      actions={<><button className="btn" onClick={onClose}>Close</button>
        <button className="btn primary" onClick={save}>{builtin && name.trim() === name0 ? "Save as your copy" : "Save"}</button></>}>
      <div className="rule-ed">
        <div className="rule-col">
          <div className="row" style={{ gap: 8 }}><label className="m">name</label>
            <input className="in" style={{ width: 240 }} value={name} onChange={(e) => setName(e.target.value)} placeholder="my_rules" />
            {builtin && <span className="note" style={{ margin: 0 }}>built-in: saving makes your own copy, which the app uses from then on</span>}</div>
          <textarea className="in rule-yaml" spellCheck={false} value={yaml} onChange={(e) => setYaml(e.target.value)} />
          {err && <div className="errbox">{err}</div>}
        </div>
        <div className="rule-col">
          <div className="row" style={{ gap: 8 }}><label className="m">test on a sample text (made-up names)</label><span className="spacer" />
            <button className="btn small primary" disabled={busy} onClick={test}>{busy ? "testing…" : "▶ Test"}</button></div>
          <textarea className="in" style={{ height: 130, fontFamily: "var(--mono)", fontSize: 12 }} value={sample} onChange={(e) => setSample(e.target.value)} />
          {res && (res.note ? <div className="note mt">{res.note}</div> : <>
            <div className="m mt">{res.spans.length} chunk{res.spans.length === 1 ? "" : "s"} (Python check of the same rules; the pipeline runs them in Java)</div>
            <Marked text={sample} spans={res.spans} />
            <table className="mt"><tbody>{res.spans.map((s, i) => <tr key={i}><td className="mono">{s.text}</td><td className="mono" style={{ color: labelColor(s.label) }}>{s.label}</td><td className="m">{s.source}</td></tr>)}</tbody></table></>)}
        </div>
      </div>
    </Modal>
  );
}
