import { fieldHelp, selectOptions, splitParts, type Field, type SplitPart } from "../stages";
import { ColumnSelect } from "./columns";
import { ComboIn, NumIn, Select, TextIn, useApp } from "./ui";

/** one setting of a stage (stage.yaml fields): its label, input and help. art: the input whose columns a column field lists */
export function FieldInput({ f, params, art, onChange, compact }: { compact?: boolean; f: Field; params: Record<string, any>; art: { kind: string; ref: string; source: string } | null; onChange: (v: any) => void }) {
  const { cfg } = useApp();
  const v = params[f.key], help = fieldHelp(f, params), hide = compact && !!help && !help.includes("⚠");   // compact: the help is a tooltip, a warning stays
  return (
    <div className={`field ${f.type === "parts" ? "parts" : ""} ${f.type === "textarea" && (!compact || (f.rows || 8) > 2) ? "long" : compact && (f.type === "textarea" || (f.type === "select" && selectOptions(f, v).some((x) => x.label.length > 16))) ? "two" : ""}`} title={hide ? help : undefined}><label>{f.label}{hide && <i className="q">?</i>}</label>
      {f.type === "select" ? <Select value={v} options={selectOptions(f, v)} onChange={onChange} />
        : f.type === "bool" ? <Select value={(v ?? f.def(cfg!)) ? "True" : "False"} options={["True", "False"]} onChange={(x) => onChange(x === "True")} />
        : f.type === "column" ? <ColumnSelect art={art} value={String(v || "")} onChange={onChange} />
        : f.type === "combo" ? <ComboIn value={v} options={f.options || []} onChange={onChange} />
        : f.type === "parts" ? <PartsIn value={splitParts(params)} onChange={onChange} />
        : f.type === "textarea" ? <textarea className="in" rows={f.rows || 8} spellCheck={false} style={{ font: "12px/1.5 var(--mono)", width: "100%" }} placeholder={f.placeholder}
          value={String(v ?? f.def(cfg!))} onChange={(e) => onChange(e.target.value)} />
        : f.type === "text" ? <TextIn value={v} placeholder={f.placeholder} onChange={onChange} />
          : <NumIn value={v ?? f.def(cfg!)} float={f.type === "float"} onChange={onChange} />}
      {help && !hide && <div className="help">{help}</div>}
    </div>
  );
}

const LETTERS = "ABCDEFGHIJKLMNOPQRST";
const PRESETS: { label: string; parts: SplitPart[] }[] = [
  { label: "train / test 80 / 20", parts: [{ name: "train", pct: 80 }, { name: "test", pct: 20 }] },
  { label: "train / test / dev 70 / 20 / 10", parts: [{ name: "train", pct: 70 }, { name: "test", pct: 20 }, { name: "dev", pct: 10 }] },
  ...[2, 4, 5].map((k) => ({ label: `${k} equal`, parts: equal(k) }))];
function equal(k: number): SplitPart[] {
  const base = Math.floor((100 / k) * 100) / 100;            // 3 parts: 33.34 / 33.33 / 33.33, so they add up to 100
  return Array.from({ length: k }, (_, i) => ({ name: LETTERS[i], pct: i === 0 ? +(100 - base * (k - 1)).toFixed(2) : base }));
}

/** a Data splitter's parts: a name and a % each, 100 % in all (stages/data/split_data/build.py check) */
function PartsIn({ value, onChange }: { value: SplitPart[]; onChange: (v: SplitPart[]) => void }) {
  const set = (i: number, x: Partial<SplitPart>) => onChange(value.map((y, j) => (j === i ? { ...y, ...x } : y)));
  const move = (i: number, d: number) => { const v = [...value]; [v[i], v[i + d]] = [v[i + d], v[i]]; onChange(v); };
  const total = +value.reduce((a, x) => a + (Number(x.pct) || 0), 0).toFixed(4);
  const names = value.map((x) => String(x.name).trim().toLowerCase());
  const bad = (i: number) => !/^[A-Za-z0-9][A-Za-z0-9_-]{0,19}$/.test(String(value[i].name).trim()) || names.indexOf(names[i]) !== i;
  const next = LETTERS.split("").find((l) => !names.includes(l.toLowerCase())) || `P${value.length + 1}`;
  return (
    <div className="partsin">
      <div className="presets">{PRESETS.map((p) => <button key={p.label} type="button" className="btn small" onClick={() => onChange(structuredClone(p.parts))}>{p.label}</button>)}</div>
      <table><thead><tr><th>name</th><th>%</th><th></th></tr></thead>
        <tbody>{value.map((x, i) => (
          <tr key={i}><td><input className={`in ${bad(i) ? "badin" : ""}`} value={x.name} aria-label={`part ${i + 1} name`} onChange={(e) => set(i, { name: e.target.value })} /></td>
            <td><input className={`in ${!(Number(x.pct) > 0) ? "badin" : ""}`} inputMode="decimal" value={x.pct} aria-label={`part ${i + 1} %`}
              onChange={(e) => { const s = e.target.value; set(i, { pct: s === "" || /\.$/.test(s) || isNaN(Number(s)) ? s : Number(s) }); }} /></td>
            <td className="nw"><button type="button" className="jdel mv" disabled={i === 0} title="up" onClick={() => move(i, -1)}>▲</button>
              <button type="button" className="jdel mv" disabled={i === value.length - 1} title="down" onClick={() => move(i, 1)}>▼</button>
              <button type="button" className="jdel" disabled={value.length <= 2} title="remove this part" onClick={() => onChange(value.filter((_, j) => j !== i))}>✕</button></td></tr>))}</tbody></table>
      <div className="foot"><button type="button" className="btn small" disabled={value.length >= 20} onClick={() => onChange([...value, { name: next, pct: Math.max(0, +(100 - total).toFixed(2)) || 10 }])}>+ add part</button>
        <span className={Math.abs(total - 100) < 0.01 ? "g" : "r"}>total {total}%{Math.abs(total - 100) < 0.01 ? " ✓" : " · must be 100"}</span>
        {value.some((_, i) => bad(i)) && <span className="r">names: letters, digits, _ -, each once</span>}</div>
    </div>
  );
}
