import { Fragment, type ReactNode } from "react";
import { api } from "../api";
import { usePoll } from "../util";

export function DeidPreviewResult({ job, jobLink }: { job: string; jobLink?: ReactNode }) {
  const [preview, , error] = usePoll(() => api.deidPreview(job), 0, [job]);
  if (error) return <div className="errbox mt">{error}</div>;
  if (!preview) return null;
  const rows = preview.before.slice(0, 10);
  const columns = preview.columns.map((c) => ({
    ...c,
    results: c.outputs
      ? [{ label: "Obfuscated", name: c.outputs.obfuscated }, { label: "Masked", name: c.outputs.masked }]
      : [{ label: rows.some((row, i) => changedValue(c.action, row[c.column], preview.after[i]?.[c.out])) ? "De-identified" : "Kept", name: c.out }],
  }));

  return <section className="card mt" aria-label="De-identification preview">
    <header><span className="t">Preview results</span><span className="m">{preview.table} · {rows.length} of {preview.rows} sampled rows · {preview.from}</span>
      {jobLink && <><span className="spacer" />{jobLink}</>}
    </header>
    <div className="body">
      {preview.unmapped.length > 0 && <div className="note">Unmapped columns left out of the preview. {preview.unmapped.join(", ")}</div>}
      <div className="deid-preview-scroll">
        <table className="pvt">
          <thead>
            <tr><th rowSpan={2} scope="col">Row</th>{columns.map((c) => <th key={c.column} colSpan={1 + c.results.length} scope="colgroup" title={c.action}>{c.column}</th>)}</tr>
            <tr>{columns.map((c) => <Fragment key={c.column}>
              <th scope="col">Original</th>{c.results.map((out) => <th key={out.name} scope="col" title={out.name}>{out.label}</th>)}
            </Fragment>)}</tr>
          </thead>
          <tbody>{rows.map((row, i) => <tr key={i}>
            <th scope="row">{i + 1}</th>
            {columns.map((c) => <Fragment key={c.column}>
              <PreviewCell value={row[c.column]} />
              {c.results.map((out) => {
                const value = preview.after[i]?.[out.name];
                return <PreviewCell key={out.name} value={value} changed={changedValue(c.action, row[c.column], value)} />;
              })}
            </Fragment>)}
          </tr>)}</tbody>
        </table>
      </div>
      {!rows.length && <div className="empty">No rows in the sample.</div>}
      <div className="note">Green cells show changed values.</div>
    </div>
  </section>;
}

function changedValue(action: string, original: string | null | undefined, result: string | null | undefined) {
  return action !== "keep" && result !== undefined && result !== original;
}

function PreviewCell({ value, changed }: { value: string | null | undefined; changed?: boolean }) {
  return <td className={changed ? "chg" : undefined}><div className="ell" title={value ?? undefined}>
    {value ?? <span className="dim">null</span>}
  </div></td>;
}
