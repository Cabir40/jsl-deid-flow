import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type Config, type System } from "./api";
import { AppCtx } from "./components/ui";
import { FlowPage } from "./flow/FlowPage";
import { LibraryPage } from "./pages/library";
import { ConfigPage } from "./pages/config";
import { DeidRunsPage, DeidSetupPage } from "./pages/deid";
import { UpdateApp } from "./components/update";
import { JobsPage, Overview, StagePage } from "./pages/pages";
import { stageOfJob, stagePage } from "./stages";
import { usePoll } from "./util";

function useHash() {
  const [h, setH] = useState(location.hash || "#/flow");
  useEffect(() => {
    const f = () => setH(location.hash || "#/flow");
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);
  return h;
}

function TopBar({ sys, cfg, running, go, page }: { sys: System | null; cfg: Config | null; running: number; go: (h: string) => void; page: string }) {
  const cpu = sys?.cpu_pct ?? 0, ram = sys ? (100 * sys.ram_used_gb) / sys.ram_total_gb : 0;
  return (
    <div className="top">
      <div className="brand" onClick={() => go("#/flow")}><i />deidflow <span>/ control</span></div>
      <span className="seg pages">
        <a className={page === "flow" ? "on" : ""} onClick={() => page !== "flow" && go("#/flow")} title="the flow canvas">◈ Flow</a>
        <a className={page === "overview" ? "on" : ""} onClick={() => page !== "overview" && go("#/overview")} title={running ? `${running} job${running === 1 ? "" : "s"} running` : "running jobs and today's results"}>
          ⌂ Overview{running > 0 && <span className="cnt">● {running}</span>}</a>
      </span>
      <div className="meter">host <b>{sys?.host ?? "…"}</b></div>
      <div className="meter">CPU <div className="bar"><div style={{ width: `${cpu}%`, background: cpu > 90 ? "var(--amber)" : undefined }} /></div><b>{cpu.toFixed(0)}%</b><span>of {sys?.cpus ?? "…"}</span></div>
      <div className="meter">RAM <div className="bar"><div style={{ width: `${ram}%`, background: ram > 90 ? "var(--red)" : "var(--blue)" }} /></div><b>{sys?.ram_used_gb?.toFixed(0) ?? "…"}</b>/{sys?.ram_total_gb?.toFixed(0) ?? "…"} GB</div>
      <span className="spacer" />
      {cfg && !cfg.license?.present && <span className="chip warn" style={{ cursor: "pointer", color: "var(--red)", borderColor: "#5a2522" }} onClick={() => go("#/config")}>no JSL licence</span>}
      {cfg?.license?.present && cfg.license.libs && !cfg.license.libs.ok && <span className="chip warn" style={{ cursor: "pointer" }} title="Spark jobs fail until the libraries match the licence" onClick={() => go("#/config")}>update libraries to {cfg.license.libs.licence?.[0]}</span>}
      {cfg && <span className={`chip ${cfg.ok === cfg.total ? "ok" : "warn"}`} style={{ cursor: "pointer" }} onClick={() => go("#/config")} title={cfg.path}>
        config.yaml {cfg.ok === cfg.total ? "✓" : "!"} {cfg.ok}/{cfg.total}</span>}
      <button className="btn primary" onClick={() => (page === "flow" ? window.dispatchEvent(new Event("deidflow:edit")) : go("#/flow/edit"))}>+ New stage</button>
    </div>
  );
}

export function App() {
  const hash = useHash();
  const parts = hash.replace(/^#\/?/, "").split("/");
  const page = parts[0] || "flow";
  const [cfg, reloadCfg] = usePoll(api.config, 30000);
  const [cat, reloadCat] = usePoll(api.catalog, 20000);
  const [jobs, reloadJobs] = usePoll(() => api.jobs(), 4000);
  const [sys] = usePoll(api.system, 3000);
  const [toasts, setToasts] = useState<{ id: number; msg: string; kind: string }[]>([]);
  // the side menu on the Flow page: collapsed to icons, or wide (remembered in this browser)
  const [wide, setWideState] = useState(() => localStorage.getItem("deidflow.sideWide") === "1");
  const setWide = (w: boolean) => { setWideState(w); localStorage.setItem("deidflow.sideWide", w ? "1" : "0"); };
  const toast = useCallback((msg: string, kind: "ok" | "err" | "" = "") => {
    const id = Math.random();
    setToasts((t) => [...t.slice(-3), { id, msg, kind }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), kind === "err" ? 7000 : 3500);
  }, []);
  const go = useCallback((h: string) => { location.hash = h; }, []);

  // a job finished -> new outputs: refresh the catalog
  const doneKey = useRef("");
  useEffect(() => {
    const k = (jobs || []).filter((j) => j.status !== "running").map((j) => j.name).join(",");
    if (doneKey.current && k !== doneKey.current) reloadCat();
    doneKey.current = k;
  }, [jobs, reloadCat]);

  const running = (jobs || []).filter((j) => j.status === "running");
  const runningOf = (stage: string) => running.filter((j) => stageOfJob(cfg, j) === stage).length;
  const slim = page === "flow" && !wide;
  const nav = (h: string, n: string, label: string, badge?: number | string, gray?: boolean) => {
    const on = hash === h || (h !== "#/flow" && hash.startsWith(h + "/")) || (h === "#/flow" && page === "flow");
    return (
      <a key={h} className={`nav ${on ? "on" : ""}`} href={h} title={label}>
        <span className="n">{n}</span><span className="lbl">{label}</span>
        {badge ? <span className={`badge ${gray ? "gray" : ""}`}>{badge}</span> : null}
      </a>
    );
  };

  let body;
  if (page === "overview") body = <Overview />;
  else if (page === "stage" && cfg?.stages[parts[1]]) body = <StagePage stage={parts[1]} item={parts.slice(2).map(decodeURIComponent).join("/")} />;
  else if (page === "jobs") body = <JobsPage name={parts[1] ? decodeURIComponent(parts[1]) : undefined} />;
  else if (page === "data") body = <LibraryPage />;
  else if (page === "config") body = <ConfigPage />;
  else if (page === "deid") body = <DeidSetupPage />;
  else if (page === "deid-runs") body = <DeidRunsPage />;
  else body = <FlowPage edit={parts[1] === "edit"} />;

  return (
    <AppCtx.Provider value={{ cfg, cat, jobs, reloadCat, reloadJobs, reloadCfg, toast, go }}>
      <div className={`app ${slim ? "slim" : ""}`}>
        <TopBar sys={sys} cfg={cfg} running={running.length} go={go} page={page} />
        <nav className="side">
          <h6>Flow</h6>
          {nav("#/flow", "◈", "Flow")}
          {nav("#/overview", "⌂", "Overview", running.length || undefined)}
          {nav("#/data", "◫", "Data & models")}
          {nav("#/deid", "⛨", "De-identification")}
          {nav("#/deid-runs", "▶", "De-id runs")}
          {(cfg?.groups || []).filter((g) => g.stages.length).map((g) => <Fragment key={g.key}>
            <h6>{g.label}</h6>
            {g.stages.map((s) => nav(`#/stage/${s}`, cfg!.stages[s].icon, stagePage(cfg, s)!.title, runningOf(s) || undefined))}
          </Fragment>)}
          <h6>Workspace</h6>
          {nav("#/jobs", "≡", "All jobs", jobs?.length, true)}
          {nav("#/config", "⚙", "Config", cfg && cfg.ok !== cfg.total ? "!" : undefined)}
          <UpdateApp nav={(onClick, badge) => <a className="nav" href="#" title="Update the app: pull the latest commit" onClick={(e) => { e.preventDefault(); onClick(); }}>
            <span className="n">⟳</span><span className="lbl">Update</span>{badge ? <span className="badge" title={`${badge} new commit(s)`}>{badge}</span> : null}</a>} />
          <div className="foot">
            <span className="tg" title="expand / collapse" onClick={() => setWide(!wide)}>{slim ? "»" : "«"}</span>
            <span className="txt">{sys ? `${sys.cpus} vCPU · ${sys.ram_total_gb?.toFixed(0)} GB` : ""}</span>
          </div>
        </nav>
        <main>{body}</main>
      </div>
      <NewVersion />
      <div className="toasts">{toasts.map((t) => <div key={t.id} className={`toast ${t.kind}`}>{t.msg}</div>)}</div>
    </AppCtx.Provider>
  );
}

/** the server serves a newer web build than this page runs (the app was rebuilt / restarted): offer a reload */
function NewVersion() {
  const mine = useMemo(() => /\/assets\/(index-[^"'/]+\.js)/.exec([...document.scripts].map((x) => x.src).join(" "))?.[1] || null, []);
  const [newer, setNewer] = useState<string | null>(null);
  useEffect(() => {
    if (!mine) return;                                   // not a built page (vite dev)
    const check = () => { if (!document.hidden) api.version().then((v) => { if (v.build && v.build !== mine) setNewer(v.build); }).catch(() => { /* restarting */ }); };
    check();
    const id = setInterval(check, 30000);
    window.addEventListener("focus", check);
    document.addEventListener("visibilitychange", check);
    return () => { clearInterval(id); window.removeEventListener("focus", check); document.removeEventListener("visibilitychange", check); };
  }, [mine]);
  if (!newer) return null;
  return (
    <div className="newver" title={`this page: ${mine} · the server: ${newer}`}>
      <span>⟳ A new version of the app is on the server; this page still runs the old one.</span>
      <button className="btn primary small" onClick={() => location.reload()}>Reload</button>
      <span className="muted">unsaved flow changes: the browser asks first</span>
    </div>
  );
}
