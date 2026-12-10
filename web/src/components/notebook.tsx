// Notebooks of a flow (server/notebook.py): make one from the saved flow, look at it, download it, run it as a job
import { Fragment, useState, type ReactNode } from "react";
import { api, type NbCell, type NbOutput, type NbSummary } from "../api";
import { Modal, Pill, useApp } from "./ui";
import { fmtTime, usePoll } from "../util";

const src = (s: string | string[] | undefined) => (Array.isArray(s) ? s.join("") : s || "");
const ANSI = /\x1b\[[0-9;]*m/g;

/** inline markdown: `code` and **bold** */
function inline(t: string): ReactNode[] {
  return t.split(/(`[^`]+`|\*\*[^*]+\*\*)/g).map((p, i) =>
    p.length > 1 && p.startsWith("`") && p.endsWith("`") ? <code key={i}>{p.slice(1, -1)}</code>
      : p.length > 3 && p.startsWith("**") && p.endsWith("**") ? <b key={i}>{p.slice(2, -2)}</b> : <Fragment key={i}>{p}</Fragment>);
}

/** the markdown the notebook generator writes: headings, paragraphs, a table, > quotes */
function Markdown({ text }: { text: string }) {
  return (
    <div className="nb-md">{text.split(/\n\s*\n/).map((b, i) => {
      const lines = b.split("\n");
      const h = /^(#{1,4}) (.*)$/.exec(lines[0]);
      if (h && lines.length === 1) return h[1].length === 1 ? <h2 key={i}>{inline(h[2])}</h2> : <h3 key={i}>{inline(h[2])}</h3>;
      if (lines.every((l) => l.trim().startsWith("|"))) {
        const rows = lines.filter((l) => !/^\s*\|[\s|:-]+\|\s*$/.test(l)).map((l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
        return (
          <table key={i} className="nb-table"><thead><tr>{rows[0].map((c, k) => <th key={k}>{inline(c)}</th>)}</tr></thead>
            <tbody>{rows.slice(1).map((r, k) => <tr key={k}>{r.map((c, m) => <td key={m}>{inline(c)}</td>)}</tr>)}</tbody></table>);
      }
      if (lines[0].startsWith(">")) return <blockquote key={i}>{inline(lines.map((l) => l.replace(/^> ?/, "")).join(" "))}</blockquote>;
      return <p key={i}>{inline(b)}</p>;
    })}</div>
  );
}

const PY = /("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')|(#.*)|\b(def|class|import|from|for|in|if|elif|else|return|try|except|finally|with|as|while|not|and|or|is|None|True|False|raise|lambda|global|continue|break|del|pass|yield)\b/g;

/** Python with strings, comments and keywords coloured */
function Py({ code }: { code: string }) {
  const out: ReactNode[] = [];
  let last = 0, k = 0;
  for (const m of code.matchAll(PY)) {
    if (m.index! > last) out.push(code.slice(last, m.index));
    out.push(<span key={k++} className={m[1] ? "s" : m[2] ? "c" : "k"}>{m[0]}</span>);
    last = m.index! + m[0].length;
  }
  out.push(code.slice(last));
  return <>{out}</>;
}

function Output({ o }: { o: NbOutput }) {
  if (o.output_type === "stream") return <pre className={`nb-out ${o.name === "stderr" ? "stderr" : ""}`}>{src(o.text)}</pre>;
  if (o.output_type === "error") return <pre className="nb-out err">{(o.traceback || [`${o.ename}: ${o.evalue}`]).join("\n").replace(ANSI, "")}</pre>;
  const t = o.data?.["text/plain"];
  return t ? <pre className="nb-out">{src(t)}</pre> : null;
}

function CodeCell({ cell, running }: { cell: NbCell; running: boolean }) {
  const code = src(cell.source), lines = code.split("\n");
  const [all, setAll] = useState(lines.length <= 40);
  const part = cell.metadata?.deidflow?.part;
  return (
    <div className={`nb-cell code ${part === "params" ? "params" : ""}`}>
      <div className="nb-n">{running ? "[*]" : `[${cell.execution_count ?? " "}]`}</div>
      <div className="nb-body">
        <pre className="nb-src"><Py code={all ? code : lines.slice(0, 24).join("\n")} /></pre>
        {!all && <div className="nb-more" onClick={() => setAll(true)}>show all {lines.length} lines ↓</div>}
        {(cell.outputs || []).map((o, i) => <Output key={i} o={o} />)}
      </div>
    </div>
  );
}

/** a notebook's cells with their outputs; next: the cell that runs now */
export function NbCells({ cells, next }: { cells: NbCell[]; next?: NbCell | null }) {
  return <div className="nb-cells">{cells.map((c, i) => c.cell_type === "markdown"
    ? <div key={i} className="nb-cell md"><div className="nb-n" /><div className="nb-body"><Markdown text={src(c.source)} /></div></div>
    : c.cell_type === "code" ? <CodeCell key={i} cell={c} running={!!next && c === next} /> : null)}</div>;
}

/** JupyterLab next to the app (Docker): a link to a path under the app home, with its token */
function useJupyter() {
  const [j] = usePoll(() => api.jupyter(), 0, []);
  const url = (path: string) => j?.up ? `${location.protocol}//${location.hostname}:${j.port}/lab/tree/${path}?token=${j.token}` : null;
  return { j, url };
}

/** a notebook, cell by cell (updates while it runs) */
function NotebookView({ name, onDeleted }: { name: string; onDeleted: () => void }) {
  const { toast, go } = useApp();
  const [d, reload, err] = usePoll(() => api.notebook(name), 3000, [name]);
  const { j, url } = useJupyter();
  if (!d) return <div className="nb-view"><div className="note" style={{ padding: 16 }}>{err || "reading…"}</div></div>;
  const s = d.summary, running = !!s.job;
  const code = d.notebook.cells.filter((c) => c.cell_type === "code");
  const next = running ? code.find((c) => c.execution_count == null && !(c.outputs || []).length) : undefined;
  const status = running ? "running" : s.run?.status || "notrun";
  const run = () => {
    const outs = s.stages.flatMap((x) => x.outputs).join(", ");
    if (!confirm(`Run ${name}?\n\nIt runs every stage (${s.stages.map((x) => x.name).join(" → ")}) in the app's Python and writes ${outs}.`)) return;
    api.runNotebook(name).then((j) => { toast(`started ${j.name}`, "ok"); reload(); }).catch((e) => toast(e.message, "err"));
  };
  const del = () => {
    if (!confirm(`Delete ${name} (and the job folders of its runs)? Its outputs in models/ and data/ stay.`)) return;
    api.deleteNotebook(name).then(() => { toast(`deleted ${name}`, "ok"); onDeleted(); }).catch((e) => toast(e.message, "err"));
  };
  return (
    <div className="nb-view">
      <div className="nb-head">
        <div style={{ minWidth: 0 }}>
          <div className="nb-title">{name} <Pill status={status === "running" ? "run" : status} /></div>
          <div className="mono muted" style={{ fontSize: 11.5 }}>
            flow {s.flow} · made {fmtTime(s.made)} · {s.stages.length} stages · outputs {s.suffix ? `+ ${s.suffix}` : "= the flow's names"} · {s.cells} code cells
            {s.run && <> · last run <span className="link" onClick={() => go(`#/jobs/${s.run!.job}`)}>{s.run.job}</span>{running ? ` · cell ${s.ran + 1}/${s.cells}` : ` · ${s.ran}/${s.cells} cells`}</>}
          </div>
        </div>
        <span className="spacer" />
        {url(`notebooks/${name}`) && <a className="btn" href={url(`notebooks/${name}`)!} target="_blank" rel="noreferrer"
          title={`JupyterLab on port ${j!.port} of this machine (forward that port too if you reach the app by an SSH tunnel)`}>Open in JupyterLab ↗</a>}
        <a className="btn" href={api.notebookFileUrl(name)} download={name}>⬇ .ipynb</a>
        {running ? <button className="btn" onClick={() => go(`#/jobs/${s.job}`)}>Open job ↗</button>
          : <button className="btn primary" onClick={run}>▶ Run notebook</button>}
        <button className="btn danger" disabled={running} onClick={del}>Delete</button>
      </div>
      <NbCells cells={d.notebook.cells} next={next} />
    </div>
  );
}

function JupyterCard() {
  const { j, url } = useJupyter();
  if (!j) return null;
  return (
    <div className="sec">
      <h4>JupyterLab</h4>
      {j.up ? <>
        <div className="note" style={{ marginBottom: 8 }}>Runs next to the app, in the app's Python, on port {j.port} of this machine; its files are the app
          home ({j.root}): notebooks/, models/, data/. Forward port {j.port} too if you reach the app by an SSH tunnel.</div>
        <a className="btn" href={url("notebooks")!} target="_blank" rel="noreferrer">Open JupyterLab ↗</a>
      </> : <div className="note">not running here (it runs in the Docker image; JUPYTER=0 turns it off)</div>}
    </div>
  );
}

/** Notebooks of a flow: make one (the flow as saved), the list, and the one picked */
export function NotebookDialog({ flow, dirty, onClose }: { flow: string; dirty: boolean; onClose: () => void }) {
  const { toast } = useApp();
  const [list, reload] = usePoll(() => api.notebooks(flow), 5000, [flow]);
  const [sel, setSel] = useState<string | null>(null);
  const [useSfx, setUseSfx] = useState(true);
  const [sfx, setSfx] = useState("_nb");
  const [busy, setBusy] = useState(false);
  const shown = sel || list?.[0]?.name || null;
  const make = () => {
    setBusy(true);
    api.makeNotebook(flow, useSfx ? sfx : "").then((r) => { toast(`made notebooks/${r.name}`, "ok"); setSel(r.name); reload(); })
      .catch((e) => toast(e.message, "err")).finally(() => setBusy(false));
  };
  return (
    <Modal huge title={`Notebooks · flow ${flow}`} onClose={onClose}>
      <div className="nb-layout">
        <div className="nb-side">
          <div className="sec">
            <h4>make a notebook of this flow</h4>
            <div className="note" style={{ marginBottom: 8 }}>Every stage in flow order, with the app's own step code and the settings the flow starts
              its jobs with: it saves the same pipelines, predictions and models as a flow run.</div>
            <label className="cb"><input type="radio" checked={useSfx} onChange={() => setUseSfx(true)} />
              <span>outputs saved as the flow's names + <input className="in" style={{ width: 70, padding: "1px 6px", display: "inline-block" }} value={sfx}
                onChange={(e) => { setSfx(e.target.value); setUseSfx(true); }} /> next to the flow's (compare them)</span></label>
            <label className="cb"><input type="radio" checked={!useSfx} onChange={() => setUseSfx(false)} />
              <span>the flow's own output names (running it writes the flow's outputs)</span></label>
            <button className="btn primary mt" disabled={dirty || busy} title={dirty ? "save the flow first" : ""} onClick={make}>
              {busy ? "making…" : "📓 Make notebook"}</button>
            {dirty && <div className="need mt">unsaved changes: save the flow first (the notebook is made from the saved flow)</div>}
          </div>
          <JupyterCard />
          <div className="sec">
            <h4>notebooks of {flow} <span className="muted">· notebooks/</span></h4>
            {!list ? <div className="note">reading…</div> : !list.length ? <div className="note">none yet</div>
              : list.map((n) => (
                <div key={n.name} className={`nb-item ${n.name === shown ? "on" : ""}`} onClick={() => setSel(n.name)}>
                  <div className="ell">{n.name}</div>
                  <div className="mono muted" style={{ fontSize: 11 }}>{fmtTime(n.made)} · {n.stages.length} stages{n.suffix ? ` · ${n.suffix}` : ""} ·{" "}
                    {n.job ? <b className="y">running</b> : n.run ? <span className={n.run.status === "done" ? "g" : n.run.status === "failed" ? "r" : ""}>{n.run.status}</span> : "not run"}</div>
                </div>))}
          </div>
        </div>
        {shown ? <NotebookView key={shown} name={shown} onDeleted={() => { setSel(null); reload(); }} />
          : <div className="nb-view"><div className="note" style={{ padding: 16 }}>Make a notebook to see it here.</div></div>}
      </div>
    </Modal>
  );
}
