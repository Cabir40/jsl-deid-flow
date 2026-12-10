import { fieldHelp, selectOptions, type Field } from "../stages";
import { ColumnSelect } from "./columns";
import { ComboIn, NumIn, Select, TextIn, useApp } from "./ui";

/** one setting of a stage (stage.yaml fields): its label, input and help. art: the input whose columns a column field lists */
export function FieldInput({ f, params, art, onChange, compact }: { compact?: boolean; f: Field; params: Record<string, any>; art: { kind: string; ref: string; source: string } | null; onChange: (v: any) => void }) {
  const { cfg } = useApp();
  const v = params[f.key], help = fieldHelp(f, params), hide = compact && !!help && !help.includes("⚠");   // compact: the help is a tooltip, a warning stays
  return (
    <div className={`field ${f.type === "textarea" && (!compact || (f.rows || 8) > 2) ? "long" : compact && (f.type === "textarea" || (f.type === "select" && selectOptions(f, v).some((x) => x.label.length > 16))) ? "two" : ""}`} title={hide ? help : undefined}><label>{f.label}{hide && <i className="q">?</i>}</label>
      {f.type === "select" ? <Select value={v} options={selectOptions(f, v)} onChange={onChange} />
        : f.type === "bool" ? <Select value={(v ?? f.def(cfg!)) ? "True" : "False"} options={["True", "False"]} onChange={(x) => onChange(x === "True")} />
        : f.type === "column" ? <ColumnSelect art={art} value={String(v || "")} onChange={onChange} />
        : f.type === "combo" ? <ComboIn value={v} options={f.options || []} onChange={onChange} />
        : f.type === "textarea" ? <textarea className="in" rows={f.rows || 8} spellCheck={false} style={{ font: "12px/1.5 var(--mono)", width: "100%" }} placeholder={f.placeholder}
          value={String(v ?? f.def(cfg!))} onChange={(e) => onChange(e.target.value)} />
        : f.type === "text" ? <TextIn value={v} placeholder={f.placeholder} onChange={onChange} />
          : <NumIn value={v ?? f.def(cfg!)} float={f.type === "float"} onChange={onChange} />}
      {help && !hide && <div className="help">{help}</div>}
    </div>
  );
}
