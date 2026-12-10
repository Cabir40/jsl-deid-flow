import { useState } from "react";
import { api, type AppVersion } from "../api";
import { fmtTime, usePoll } from "../util";
import { Modal, useApp } from "./ui";

/** the side menu's "Update" entry: a badge when the remote has new commits; its dialog pulls them and restarts the app */
export function UpdateApp({ nav }: { nav: (onClick: () => void, badge?: string) => JSX.Element }) {
  const [v, reload] = usePoll(() => api.appVersion(), 600000);
  const [open, setOpen] = useState(false);
  return <>{nav(() => setOpen(true), v?.behind ? String(v.behind) : undefined)}{open && <UpdateDialog onClose={() => { setOpen(false); reload(); }} />}</>;
}

function UpdateDialog({ onClose }: { onClose: () => void }) {
  const { toast } = useApp();
  const [fetchNow, setFetchNow] = useState(0);
  const [v, , err] = usePoll<AppVersion>(() => api.appVersion(true), 0, [fetchNow]);
  const [busy, setBusy] = useState<string | null>(null);
  const update = () => {
    setBusy("pulling…");
    api.appUpdate().then((r) => {
      if (!r.pulled) { setBusy(null); toast("already up to date", "ok"); return; }
      r.notes.forEach((n) => toast(n, "err"));
      setBusy(`updated ${r.from} → ${r.to}${r.web ? " · web app rebuilt" : ""} · restarting…`);
      const t0 = Date.now();
      const wait = () => api.appVersion().then((x) => (x.head?.hash === r.to ? location.reload() : Promise.reject())).catch(() => {
        if (Date.now() - t0 > 120000) setBusy("the app did not come back: start it again with ./run.sh"); else setTimeout(wait, 1500); });
      setTimeout(wait, 2500);
    }).catch((e) => { setBusy(null); toast(e.message, "err"); });
  };
  const blocked = v && (v.running?.length || v.dirty?.length || v.ahead || v.error || !v.upstream);
  return (
    <Modal title="Update the app" wide onClose={busy ? () => {} : onClose} actions={<><button className="btn" disabled={!!busy} onClick={onClose}>Close</button>
      <button className="btn" disabled={!!busy || !v?.git} onClick={() => setFetchNow(fetchNow + 1)}>Check again</button>
      <button className="btn primary" disabled={!!busy || !v?.git || !v.behind || !!blocked} onClick={update}>{v?.behind ? `Update and restart (${v.behind} new)` : "Update and restart"}</button></>}>
      {err ? <p className="r">{err}</p> : !v ? <p className="dim">asking the remote…</p> : !v.git ? <>
        <p>{v.why}.</p>{v.docker && <p>In Docker: on the machine, <span className="mono">git pull</span> in the repo, then <span className="mono">docker compose up -d --build</span>. The data volume stays.</p>}</> : <>
        <div className="kv">
          <span>this app</span><span className="mono">{v.branch} · {v.head?.hash} · {v.head?.subject} <span className="dim">({fmtTime(v.head?.time)})</span></span>
          <span>remote</span><span className="mono">{v.upstream || "none"}{v.fetched ? <span className="dim"> · checked {fmtTime(v.fetched)}</span> : null}</span>
        </div>
        {busy && <div className="need mt">{busy}</div>}
        {v.error && <div className="errbox mt">{v.error}</div>}
        {!v.error && v.upstream && !v.behind && !v.ahead && <p className="g mt">Up to date.</p>}
        {!!v.behind && <><h4 className="mt">{v.behind} new commit{v.behind > 1 ? "s" : ""}</h4>
          <div className="jobdel">{v.new!.map((c) => <div key={c.hash}><b className="mono">{c.hash}</b> {c.subject} <span className="dim">· {c.author} · {fmtTime(c.time)}</span></div>)}</div>
          <p className="note">{v.files?.length} files change{v.files?.some((f) => f.startsWith("web/")) ? " · the web app is rebuilt" : ""}{v.files?.some((f) => f.endsWith("requirements.txt")) ? " · ⚠ the Python packages change: install them after" : ""}. The server restarts; running jobs, data, models and results are not touched.</p></>}
        {!!v.running?.length && <div className="need mt">⚠ {v.running.length} job{v.running.length > 1 ? "s" : ""} running ({v.running.slice(0, 3).join(", ")}): they read the app's code. Update when {v.running.length > 1 ? "they are" : "it is"} done.</div>}
        {!!v.dirty?.length && <div className="need mt">⚠ files of the app were changed on this machine: <span className="mono">{v.dirty.slice(0, 8).join(", ")}</span>. Commit or undo them (<span className="mono">git stash</span>) first.</div>}
        {!!v.ahead && <div className="need mt">⚠ this machine has {v.ahead} commit{v.ahead > 1 ? "s" : ""} the remote does not have: push them first.</div>}
      </>}
    </Modal>
  );
}
