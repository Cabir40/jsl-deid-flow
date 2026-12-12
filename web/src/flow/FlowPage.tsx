import * as S2 from "../stages";
import { useUpdateNodeInternals,
  Background, BackgroundVariant, Controls, Handle, MiniMap, Position, ReactFlow, ReactFlowProvider, useEdgesState, useNodesState, useReactFlow,
  type Connection, type Edge, type Node, type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Fragment, createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, type Config, type Derived, type FlowEdge, type FlowNode, type FlowView, type PlanItem, type PStage } from "../api";
import { Params } from "../components/jobs";
import { InfoPanel } from "../components/info";
import { DataViewer, VIEWABLE } from "../components/dataview";
import { RulePicker, RuleSetSelect } from "../components/rules";
import { GuardNote, otherUploads, StageUploads, UploadButton, UPLOADABLE } from "../components/upload";
import { NotebookDialog } from "../components/notebook";
import { FieldInput } from "../components/fields";
import { PipelineEditor, PipelineList } from "../components/pipeline";
import { fillPicks, insertStage, modelKey, placeFor, typeFor, type Model } from "../pipeline";
import { TrainMapPanel } from "./TrainMapPanel";
import { Modal, Pill, ProgressBar, Select, Spark, TextIn, useApp } from "../components/ui";
import { DND, Palette } from "./Palette";
import { connectionProblem, defaults, fieldHelp, isTraining, stageFields, KIND_BG, KIND_COLOR, KIND_IC, KIND_LABEL, missingInputs, predictionOutputs, PREDICTION_INPUTS, PRODUCED, shown, splitOutputs } from "../stages";
import { fmtDur, fmtTime, uid, usePoll } from "../util";

type Mode = "monitor" | "edit";
interface FlowCtxT {
  defs: Record<string, FlowNode>; derived: Record<string, Derived>; mode: Mode; sel: string | null; cfg: Config | null;
  missing: (id: string) => string[]; producer: Record<string, string>; askDelete: (id: string) => void; duplicate: (id: string, force?: boolean) => void;
}
const FlowCtx = createContext<FlowCtxT>(null as any);

// ---------------------------------------------------------------- nodes
function stageStatus(fx: FlowCtxT, id: string): string {
  const def = fx.defs[id], d = fx.derived[id];
  if (!fx.cfg?.stages[def.stage!]) return "soon";
  if (d?.status && ["run", "done", "failed", "stopped"].includes(d.status)) return d.status;
  return fx.missing(id).length ? "new" : "notrun";
}

/** a box's dots can appear after it was first drawn (the stage list arrives later, a box's kind changes): xyflow keeps the dots it
 *  measured first, so a line to a new dot would not be drawn; tell it to measure them again */
function useDotsChanged(id: string, key: string) {
  const update = useUpdateNodeInternals();
  useEffect(() => { update(id); }, [id, key, update]);
}

function StageNode({ id }: NodeProps) {
  const fx = useContext(FlowCtx);
  const def = fx.defs[id];
  useDotsChanged(id, `${!!def}:${!!(def && (fx.cfg?.stages[def.stage!]?.out || def.stage === "split_data"))}`);
  if (!def) return null;
  const d = fx.derived[id] || {};
  const status = stageStatus(fx, id);
  const spec = fx.cfg?.stages[def.stage!];
  const pct = d.progress ? Math.round(d.progress.pct * 100) : 0;
  const sub = status === "run" ? (d.progress?.text || "starting…") : status === "done" ? (d.result || "done") : status === "failed" ? "failed" :
    status === "stopped" ? (def.stage === "prediction" ? `stopped · ${d.progress?.text || "resumable"}` : "stopped") :
      status === "new" ? "needs input" : status === "soon" ? "next version" : "not run yet";
  let badge: ReactNode = null;
  if (status === "done" && spec?.step === "audit" && d.result) badge = <span className="nbadge red">{d.result.replace("flagged ", "").split(" / ")[0]}</span>;
  else if (status === "stopped" && def.stage === "prediction") badge = <span className="nbadge gray">resume</span>;
  else if (status === "failed") badge = <span className="nbadge red">!</span>;
  else if (status === "new") badge = <span className="nbadge">!</span>;
  const c = 2 * Math.PI * 13;
  return (
    <div className={`fnode stage ${status} ${fx.sel === id ? "sel" : ""}`} title={d.error || undefined}>
      <Dots side="in" pill />
      {status === "run"
        ? <svg className="ring" viewBox="0 0 32 32"><circle cx="16" cy="16" r="13" fill="#11161d" stroke="#2a2414" strokeWidth="4" />
          <circle cx="16" cy="16" r="13" fill="none" stroke="#f2b441" strokeWidth="4" strokeLinecap="round" strokeDasharray={`${(c * pct) / 100} ${c}`} transform="rotate(-90 16 16)" />
          <text x="16" y="19.5" textAnchor="middle" fontFamily="IBM Plex Mono" fontSize="9" fill="#f2b441">{pct}</text></svg>
        : <div className="ic">{{ done: "✓", failed: "✕", stopped: "■", new: "!", soon: "…" }[status] || spec?.icon || "·"}</div>}
      <div className="t">{def.name}</div>
      <div className="s">{sub}</div>
      {badge}
      {(spec?.out || def.stage === "split_data") && <Dots side="out" pill />}
      <span className="xdel nodrag" title="delete" onClick={(e) => { e.stopPropagation(); fx.askDelete(id); }}>✕</span>
      <span className="xdup nodrag" title="duplicate (Ctrl+D): the same settings and inputs, its own outputs" onClick={(e) => { e.stopPropagation(); fx.duplicate(id); }}>⧉</span>
    </div>
  );
}

function DataNode({ id }: NodeProps) {
  const fx = useContext(FlowCtx);
  const def = fx.defs[id];
  useDotsChanged(id, `${!!def}:${def?.kind}`);
  if (!def) return null;
  const d = fx.derived[id];
  const made = fx.producer[id];
  const state = d?.state || (made ? "planned" : "ready");
  const sub = state === "missing" ? "missing on disk" : state === "planned" ? `made by ${fx.defs[made]?.name || "a stage"}` :
    state === "partial" ? `partial · ${d?.detail || ""}` : (d?.detail || KIND_LABEL[def.kind!]);
  return (
    <div className={`fnode data ${state} ${fx.sel === id ? "sel" : ""}`} title={d?.path || undefined}>
      {PRODUCED.has(def.kind!) && <Dots side="in" />}
      <div className="ic" style={{ background: KIND_BG[def.kind!], color: KIND_COLOR[def.kind!] }}>{KIND_IC[def.kind!]}</div>
      <div className="t">{def.ref || "(pick one)"}</div>
      <div className="s">{sub}</div>
      <Dots side="out" />
      <span className="xdel nodrag" title="remove" onClick={(e) => { e.stopPropagation(); fx.askDelete(id); }}>✕</span>
      <span className="xdup nodrag" title="duplicate (Ctrl+D): another box of the same item, to connect it elsewhere" onClick={(e) => { e.stopPropagation(); fx.duplicate(id); }}>⧉</span>
    </div>
  );
}
const nodeTypes = { stage: StageNode, data: DataNode };
const MINI: Record<string, string> = { notes: "#5aa9f2", preannotation: "#5aa9f2", conll: "#f0884a", pipeline: "#41c9b4", base_pipeline: "#41c9b4", bert: "#41c9b4", ner: "#41c9b4", pretrained: "#a78bfa", rule_based: "#e3b341" };

/** stage ids in run order (same rule as server/flows.py order): a stage after the stages that make its inputs; of those that can
 *  run, the lowest "order", then left / top in the drawing */
function runOrder(defs: Record<string, FlowNode>, edges: { source: string; target: string }[], pos: Record<string, { x: number; y: number }>): string[] {
  const st = Object.values(defs).filter((d) => d.type === "stage").map((d) => d.id);
  const makes: Record<string, string> = {}, deps: Record<string, Set<string>> = Object.fromEntries(st.map((s) => [s, new Set<string>()]));
  edges.forEach((e) => { if (defs[e.source]?.type === "stage") makes[e.target] = e.source; });
  edges.forEach((e) => { if (deps[e.target] && makes[e.source]) deps[e.target].add(makes[e.source]); });
  const rank = (s: string) => [defs[s].order ?? 1e9, pos[s]?.x ?? 0, pos[s]?.y ?? 0];
  const cmp = (a: string, b: string) => { const x = rank(a), y = rank(b); return x[0] - y[0] || x[1] - y[1] || x[2] - y[2]; };
  const done = new Set<string>(), out: string[] = [];
  while (out.length < st.length) {
    const ready = st.filter((s) => !done.has(s) && [...deps[s]].every((d) => done.has(d))).sort(cmp);
    if (!ready.length) { out.push(...st.filter((s) => !done.has(s)).sort(cmp)); break; }
    out.push(ready[0]); done.add(ready[0]);
  }
  return out;
}

/** every node reachable from `from` along the edges (its outputs, and everything made from them) */
function downstream(from: string, edges: { source: string; target: string }[]): Set<string> {
  const seen = new Set<string>([from]), todo = [from];
  while (todo.length) {
    const n = todo.pop()!;
    for (const e of edges) if (e.source === n && !seen.has(e.target)) { seen.add(e.target); todo.push(e.target); }
  }
  return seen;
}

/** a box's connection dots for one side: inputs = the left middle + the top and bottom edge 15 % in from the left corner;
 * outputs = the right middle + the top and bottom edge 15 % in from the right corner (ids in-t / in-m / in-b, out-t / ...);
 * each line uses the pair that faces the other box (edgeDots) */
function Dots({ side }: { side: "in" | "out"; pill?: boolean }) {
  const type = side === "in" ? "target" : "source", x = side === "in" ? "15%" : "85%";
  return <>
    <Handle id={`${side}-t`} type={type} position={Position.Top} className="corner" style={{ left: x }} />
    <Handle id={`${side}-m`} type={type} position={side === "in" ? Position.Left : Position.Right} />
    <Handle id={`${side}-b`} type={type} position={Position.Bottom} className="corner" style={{ left: x }} />
  </>;
}

/** which dots a line uses: the target box below the source -> the source's bottom edge to the target's top edge; above ->
 * top edge to bottom edge; side by side (they overlap in height) -> right middle to left middle */
function edgeDots(s?: Node, t?: Node): { sourceHandle: string; targetHandle: string } {
  if (!s || !t) return { sourceHandle: "out-m", targetHandle: "in-m" };
  const sh = s.measured?.height ?? 52, th = t.measured?.height ?? 52;
  if (t.position.y > s.position.y + sh) return { sourceHandle: "out-b", targetHandle: "in-t" };
  if (t.position.y + th < s.position.y) return { sourceHandle: "out-t", targetHandle: "in-b" };
  return { sourceHandle: "out-m", targetHandle: "in-m" };
}

const toEdge = (e: FlowEdge): Edge => ({ id: `${e.from}__${e.to}`, source: e.from, target: e.to, data: { role: e.role }, label: e.role === "eval" ? "eval" : undefined } as any);

// ---------------------------------------------------------------- page
export function FlowPage({ edit = false }: { edit?: boolean }) {
  return <ReactFlowProvider><FlowEditor edit={edit} /></ReactFlowProvider>;
}

function FlowEditor({ edit }: { edit: boolean }) {
  const { cfg, cat, toast, reloadJobs, go } = useApp();
  const rf = useReactFlow();
  const wrap = useRef<HTMLDivElement>(null);
  const [flows, reloadFlows] = usePoll(api.flows, 0);
  const [name, setName] = useState<string>(() => localStorage.getItem("deidflow.flow") || "");
  const [mode, setMode] = useState<Mode>("monitor");
  const [defs, setDefs] = useState<Record<string, FlowNode>>({});
  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const [derived, setDerived] = useState<Record<string, Derived>>({});
  const [inspW, setInspW] = useState(() => Number(localStorage.getItem("deidflow.inspW")) || INSP_W);
  useEffect(() => { localStorage.setItem("deidflow.inspW", String(inspW)); }, [inspW]);
  const [plan, setPlan] = useState<PlanItem[]>([]);
  const [runner, setRunner] = useState<string | null>(null);
  const [savedAt, setSavedAt] = useState(0);
  const [sel, setSel] = useState<string | null>(null);
  const [dirty, setDirty] = useState(false);
  const [modal, setModal] = useState<ReactNode>(null);
  const hist = useRef<{ snap: string; tag?: string; t: number }[]>([]);
  const [histN, setHistN] = useState(0);
  const S = useRef({ defs, nodes, edges });
  S.current = { defs, nodes, edges };
  useEffect(() => { if (edit) { setMode("edit"); history.replaceState(null, "", "#/flow"); } }, [edit]);
  useEffect(() => { const f = () => setMode("edit"); window.addEventListener("deidflow:edit", f); return () => window.removeEventListener("deidflow:edit", f); }, []);

  // ------------------------------------------------ load + poll
  useEffect(() => {
    if (!flows || !flows.length) return;
    if (!name || !flows.some((f) => f.name === name)) setName(flows[0].name);
  }, [flows, name]);

  const applyView = useCallback((v: FlowView) => {
    const ds: Record<string, FlowNode> = {};
    v.flow.nodes.forEach((n) => { ds[n.id] = n; });
    setDefs(ds);
    setNodes(v.flow.nodes.map((n) => ({ id: n.id, type: n.type, position: { x: n.x, y: n.y }, data: {} })));
    setEdges(v.flow.edges.map((e) => toEdge(e)));
    setDerived(v.derived); setPlan(v.plan); setRunner(v.runner); setSavedAt(v.flow.saved); setDirty(false);
  }, [setNodes, setEdges]);
  // a stage saved with none of its settings (added by a page that didn't know the stage yet): its defaults
  useEffect(() => {
    if (!cfg) return;
    const fill: Record<string, FlowNode> = {}, names: string[] = [];
    for (const d of Object.values(defs)) {
      const keys = d.type === "stage" ? stageFields(cfg, d.stage!).map((f) => f.key).filter((k) => k !== "output") : [];
      const p_ = d.params || {};
      if (keys.length && keys.every((k) => p_[k] === undefined)) {
        fill[d.id] = { ...d, params: { ...defaults(d.stage!, cfg), ...Object.fromEntries(Object.entries(p_).filter(([, v]) => v !== "" && v != null)) } };
        names.push(d.name || d.stage!);
      }
    }
    // a Prediction's older "ignored labels" setting (it had a fixed default list): those labels become O (not scored) in
    // its label map, which is now the one way to leave a label out of the scores
    const moved: string[] = [];
    for (const d of Object.values(defs)) {
      const ig = d.type === "stage" && d.stage === "prediction" ? d.params?.ignore : undefined;
      if (ig === undefined) continue;
      const labels = (Array.isArray(ig) ? ig : String(ig).split(",")).map((x) => String(x).trim()).filter(Boolean);
      const base = fill[d.id] || d, { ignore: _drop, ...rest } = base.params || {};
      fill[d.id] = { ...base, params: { ...rest, ...(labels.length ? { label_map: { ...Object.fromEntries(labels.map((l) => [l, "O"])), ...(rest.label_map || {}) } } : {}) } };
      if (labels.length) moved.push(`${d.name}: ${labels.join(", ")}`);
      else if (!names.includes(d.name || "")) names.push(d.name || d.stage!);
    }
    if (!names.length && !moved.length) return;
    setDefs((ds) => ({ ...ds, ...fill })); setDirty(true);
    if (names.length) toast(`${names.join(", ")}: settings updated · Save to keep them`);
    if (moved.length) toast(`ignored labels → "O (not scored)" in the label map (change them there): ${moved.join(" · ")} · Save to keep it`);
  }, [cfg, defs]);   // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!name) return;
    localStorage.setItem("deidflow.flow", name);
    api.flow(name).then((v) => {
      preSig.current = {};
      applyView(v); hist.current = []; setHistN(0); setSel(null);
      setTimeout(() => rf.fitView({ padding: 0.15, duration: 250 }), 80);
    }).catch((e) => toast(e.message, "err"));
  }, [name]);   // eslint-disable-line react-hooks/exhaustive-deps

  const refreshStatus = useCallback(() => {
    if (!name) return;
    api.flowStatus(name).then((s) => { setDerived(s.derived); setPlan(s.plan); setRunner(s.runner); }).catch(() => { /* next tick */ });
  }, [name]);
  useEffect(() => {
    const id = setInterval(() => { if (!document.hidden) refreshStatus(); }, 3000);
    return () => clearInterval(id);
  }, [refreshStatus]);

  // ------------------------------------------------ derived helpers
  const flowEdges: FlowEdge[] = useMemo(() => edges.map((e) => ({ from: e.source, to: e.target, role: (e.data as any)?.role })), [edges]);
  const producer = useMemo(() => {
    const p: Record<string, string> = {};
    for (const e of flowEdges) if (defs[e.from]?.type === "stage" && defs[e.to]?.type === "data") p[e.to] = e.from;
    return p;
  }, [flowEdges, defs]);
  const missing = useCallback((id: string) => missingInputs(cfg, defs[id]?.stage || "", id, defs, flowEdges, cat), [cfg, defs, flowEdges, cat]);

  // ------------------------------------------------ history
  const snapshot = () => JSON.stringify({
    defs: S.current.defs, nodes: S.current.nodes.map((n) => ({ id: n.id, type: n.type, position: n.position })),
    edges: S.current.edges.map((e) => ({ id: e.id, source: e.source, target: e.target, data: e.data, label: e.label })),
  });
  const pushHist = (tag?: string) => {
    const now = Date.now(), last = hist.current[hist.current.length - 1];
    if (tag && last && last.tag === tag && now - last.t < 2000) { last.t = now; return; }
    hist.current.push({ snap: snapshot(), tag, t: now });
    if (hist.current.length > 100) hist.current.shift();
    setHistN(hist.current.length);
  };
  const undo = () => {
    const h = hist.current.pop();
    if (!h) return;
    const s = JSON.parse(h.snap);
    setDefs(s.defs);
    setNodes(s.nodes.map((n: any) => ({ ...n, data: {} })));
    setEdges(s.edges);
    setHistN(hist.current.length); setDirty(true);
    if (sel && !s.defs[sel]) setSel(null);
  };

  // ------------------------------------------------ edits
  const center = (dx = 0, dy = 0) => {
    const b = wrap.current!.getBoundingClientRect();
    const p = rf.screenToFlowPosition({ x: b.left + b.width / 2 + 60, y: b.top + b.height / 2 - 40 });
    const n = S.current.nodes.length % 5;
    return { x: Math.round(p.x + dx + n * 14), y: Math.round(p.y + dy + n * 14) };
  };
  const addStage = (stage: string, at?: { x: number; y: number }) => {
    if (!cfg) return;
    pushHist();
    const spec = cfg.stages[stage], params = defaults(stage, cfg), id = uid("s"), pos = at || center();
    const newDefs: Record<string, FlowNode> = { [id]: { id, x: 0, y: 0, type: "stage", stage, name: spec.label, params } };
    const newNodes: Node[] = [{ id, type: "stage", position: pos, data: {} }];
    const newEdges: Edge[] = [];
    if (spec.out) {
      const oid = uid("d");
      newDefs[oid] = { id: oid, x: 0, y: 0, type: "data", kind: spec.out, source: "app", ref: params.output };
      newNodes.push({ id: oid, type: "data", position: { x: pos.x + 200, y: pos.y }, data: {} });
      newEdges.push(toEdge({ from: id, to: oid }));
    }
    setDefs((d) => ({ ...d, ...newDefs })); setNodes((n) => [...n, ...newNodes]); setEdges((e) => [...e, ...newEdges]);
    setSel(id); setDirty(true);
    toast(`added ${spec.label}: drag from an input's right ● onto it`);
  };
  const addData = (kind: string, at?: { x: number; y: number }, item?: { ref: string; source: "config" | "app" }) => {
    const items = (cat || []).filter((a) => a.kind === kind && a.exists !== false);
    const first = item || items.find((a) => a.source === "config") || items[0];
    const there = item && Object.values(defs).find((d) => d.type === "data" && d.kind === kind && d.ref === item.ref && d.source === item.source);
    if (there) { setSel(there.id); toast(`${item.ref} is already in this flow: connect that box, or ⧉ duplicate it for another place`); return; }
    pushHist();
    const id = uid("d");
    setDefs((d) => ({ ...d, [id]: { id, x: 0, y: 0, type: "data", kind, source: first?.source || "config", ref: first?.ref || "" } }));
    setNodes((n) => [...n, { id, type: "data", position: at || center(-260), data: {} }]);
    setSel(id); setDirty(true);
  };
  // a palette item dropped on the canvas: the new box where it was dropped (its top-left corner near the pointer)
  const onDrop = (e: React.DragEvent) => {
    const raw = e.dataTransfer.getData(DND);
    if (!raw || mode !== "edit") return;
    e.preventDefault();
    const { type, key, item } = JSON.parse(raw) as { type: "stage" | "data"; key: string; item?: { ref: string; source: "config" | "app" } };
    const p_ = rf.screenToFlowPosition({ x: e.clientX, y: e.clientY });
    const at = { x: Math.round(p_.x - 70), y: Math.round(p_.y - 24) };
    if (type === "stage") addStage(key, at); else addData(key, at, item);
  };
  // inspector buttons: a new input box already connected to the stage, or connect a box that is on the canvas
  const addInput = (kind: string, stageId: string, role?: string | null, item?: { ref: string; source: "config" | "app" }) => {
    const items = (cat || []).filter((a) => a.kind === kind && a.exists !== false);
    const first = item || items.find((a) => a.source === "config") || items[0];
    pushHist();
    const id = uid("d"), st = nodes.find((n) => n.id === stageId)?.position || center();
    const k = edges.filter((e) => e.target === stageId).length;
    setDefs((d) => ({ ...d, [id]: { id, x: 0, y: 0, type: "data", kind, source: first?.source || "config", ref: first?.ref || "" } }));
    setNodes((ns) => [...ns, { id, type: "data", position: { x: st.x - 220, y: st.y - 30 + k * 72 }, data: {} }]);
    setEdges((es) => [...es, toEdge({ from: id, to: stageId, role: role || undefined })]);
    setSel(id); setDirty(true);
    toast(`added ${KIND_LABEL[kind]} ${first?.ref || ""} and connected it · pick another one in the inspector if needed`);
  };
  // a Custom Pipeline's list of stages: the boxes of the models it uses are connected (or added), the others disconnected
  const setStages = (id: string, stages: PStage[]) => {
    pushHist(`${id}:stages`);
    const { defs: D, edges: E } = S.current, before: PStage[] = D[id]?.params?.stages || [], keyOf = (n?: FlowNode) => `${n?.kind}:${n?.ref}`;
    const want = stages.flatMap((s) => (s.model?.ref ? [s.model] : [])), had = new Set(before.map((s) => modelKey(s.model)));
    const ins = E.filter((e) => e.target === id), after = downstream(id, E), st = nodes.find((n) => n.id === id)?.position || center();
    const drop = new Set(ins.filter((e) => had.has(keyOf(D[e.source])) && !want.some((m) => modelKey(m) === keyOf(D[e.source]))).map((e) => e.id));
    const add: FlowNode[] = [], link: string[] = [];
    for (const m of want.filter((x) => !ins.some((e) => keyOf(D[e.source]) === modelKey(x)))) {
      const box = Object.values(D).find((n) => n.type === "data" && keyOf(n) === modelKey(m) && !after.has(n.id));
      const nid = box?.id || uid("d");
      if (!box) add.push({ id: nid, x: st.x - 220, y: st.y - 30 + (ins.length + add.length) * 72, type: "data", kind: m.kind, source: m.source, ref: m.ref } as FlowNode);
      link.push(nid);
    }
    setDefs((d) => ({ ...d, ...Object.fromEntries(add.map((n) => [n.id, { ...n, x: 0, y: 0 }])), [id]: { ...d[id], params: { ...(d[id].params || {}), stages } } }));
    if (add.length) setNodes((ns) => [...ns, ...add.map((n) => ({ id: n.id, type: "data", position: { x: n.x, y: n.y }, data: {} }))]);
    if (drop.size || link.length) setEdges((es) => [...es.filter((e) => !drop.has(e.id)), ...link.map((from) => toEdge({ from, to: id }))]);
    setDirty(true);
  };
  const connectInput = (dataId: string, stageId: string, role?: string | null) => {
    if (edges.some((e) => e.source === dataId && e.target === stageId)) return;
    if (downstream(stageId, edges).has(dataId)) { toast(`that makes a loop: ${defs[dataId]?.ref} is made from ${defs[stageId]?.name}`, "err"); return; }
    pushHist();
    setEdges((es) => [...es, toEdge({ from: dataId, to: stageId, role: role || roleFor(defs[dataId]?.kind, defs[stageId]) })]);
    setDirty(true);
    toast(`connected ${defs[dataId]?.ref} → ${defs[stageId]?.name}`);
  };
  // a data box's own label map -> into every training stage it feeds (the stage's map wins on the same label)
  const moveMap = (dataId: string) => {
    const m = defs[dataId]?.label_map || {};
    const stages = edges.filter((e) => e.source === dataId && (isTraining(cfg, defs[e.target]?.stage) || defs[e.target]?.stage === "prediction")).map((e) => e.target);
    if (!stages.length || !Object.keys(m).length) return;
    pushHist();
    setDefs((ds) => {
      const n = { ...ds, [dataId]: { ...ds[dataId], label_map: {} } };
      for (const sid of stages) n[sid] = { ...n[sid], params: { ...(n[sid].params || {}), label_map: { ...m, ...((n[sid].params || {}).label_map || {}) } } };
      return n;
    });
    setDirty(true);
    toast(`moved the label map into ${stages.length} stage${stages.length > 1 ? "s" : ""} · Save to keep it`);
  };
  // a Prediction stage's output boxes follow its datasets and split (predictionOutputs): connecting, disconnecting,
  // picking another dataset, renaming the output or changing the split all update them. Only such a change does: a box
  // you delete stays deleted (preSig = what decided each stage's outputs when last looked at; reset when a flow loads)
  const preSig = useRef<Record<string, string>>({});
  const reconcilePreOutputs = () => {
    const cur = S.current;
    const nd: Record<string, FlowNode> = { ...cur.defs };
    const addN: Node[] = [], addE: Edge[] = [], drop: string[] = [], said: string[] = [];
    for (const st of Object.values(cur.defs)) {
      if (st.type === "stage" && st.stage === "conll_generator") {
        const edge = cur.edges.find((e) => e.target === st.id && cur.defs[e.source]?.kind === "alab");
        const src = edge && cur.defs[edge.source];
        const file = src && cat?.find((a) => a.kind === "alab" && a.ref === src.ref && a.source === src.source);
        const name = S2.conllName(file?.path || src?.ref || "");
        const prev = preSig.current[st.id];
        preSig.current[st.id] = name;
        if (name && name !== prev && (!st.params?.output || st.params.output === prev)) {
          nd[st.id] = { ...st, params: { ...st.params, output: name } };
          for (const e of cur.edges) if (e.source === st.id && nd[e.target]?.kind === "conll")
            nd[e.target] = { ...nd[e.target], ref: name };
          said.push(`${st.name} saves as ${name}.conll`);
        }
        continue;
      }
      if (st.type !== "stage" || (st.stage !== "prediction" && st.stage !== "split_data")) continue;
      const p_ = st.params || {}, out = String(p_.output || "");
      const ins_ = cur.edges.filter((e) => e.target === st.id && cur.defs[e.source]?.type === "data" && PREDICTION_INPUTS.includes(cur.defs[e.source]?.kind || ""));
      const refs = ins_.map((e) => cur.defs[e.source].ref || "");
      const pipes = cur.edges.filter((e) => e.target === st.id && ["pipeline", "base_pipeline"].includes(cur.defs[e.source]?.kind || "")).map((e) => cur.defs[e.source].ref || "");
      // Prediction: pre-annotations named after its save as and datasets; Data splitter: <out>_train / _test (/ _dev), the input's kind
      const split = st.stage === "split_data", kind = split ? cur.defs[ins_[0]?.source]?.kind : "preannotation";
      const parts = split ? S2.splitParts(p_) : [];
      let out_ = out;
      if (split && !out_.trim() && kind && refs[0]) {                        // the splitter's save as, if empty: the input's name
        out_ = refs[0];
        nd[st.id] = { ...nd[st.id], params: { ...p_, output: out_ } };
        said.push(`${st.name}: save as ${out_}`);
      }
      const sig = JSON.stringify(split ? [out_, kind, parts.map((x) => String(x.name).trim())] : [out, refs, p_.split || "all", pipes]), prev = preSig.current[st.id];
      preSig.current[st.id] = sig;
      const auto = !split && !out.trim();
      if (auto && (!refs.length || !pipes.length || [...refs, ...pipes].some((r) => !r))) continue;
      const have = cur.edges.filter((e) => e.source === st.id && cur.defs[e.target]?.type === "data").map((e) => e.target);
      if (prev === sig || (prev === undefined && have.length && !auto)) continue;         // first look, or nothing that decides its outputs changed
      if (!split && ((refs.length > 1 && refs.some((r) => !r)) || (pipes.length > 1 && pipes.some((r) => !r)))) continue;   // one not picked yet
      if (split && !kind) continue;                                        // no input yet: its kind decides the outputs'
      const want = split ? Object.values(splitOutputs(out_, parts)) : predictionOutputs(out.trim(), refs, p_.split, pipes).flat();
      const used = new Set<string>(), free: string[] = [];
      for (const id of have) {
        const r = nd[id].ref || "";
        if (nd[id].kind !== kind) { free.push(id); continue; }             // another kind (the splitter's input changed): replaced
        if (want.includes(r) && !used.has(r)) used.add(r); else free.push(id);
      }
      const need = want.filter((w) => !used.has(w));
      if (!need.length && !free.length) continue;
      need.forEach((w, i) => { if (i < free.length) nd[free[i]] = { ...nd[free[i]], ref: w, kind, source: "app" }; });
      const pos = cur.nodes.find((n) => n.id === st.id)?.position || { x: 0, y: 0 };
      const last = cur.nodes.find((n) => n.id === have[have.length - 1])?.position;
      need.slice(free.length).forEach((w, i) => {
        const nid = uid("d");
        nd[nid] = { id: nid, x: 0, y: 0, type: "data", kind: kind!, source: "app", ref: w };
        addN.push({ id: nid, type: "data", position: last ? { x: last.x, y: last.y + 90 * (i + 1) } : { x: pos.x + 220, y: pos.y + 90 * i }, data: {} });
        addE.push(toEdge({ from: st.id, to: nid }));
      });
      free.slice(need.length).forEach((id) => { drop.push(id); delete nd[id]; });
      said.push(`${st.name}: ${want.length === 1 ? "output" : `${want.length} outputs`} ${want.join(", ")}`);
    }
    if (!said.length) return;
    setDefs(nd);
    setNodes((ns) => [...ns.filter((n) => !drop.includes(n.id)), ...addN]);
    setEdges((es) => [...es.filter((e) => !drop.includes(e.source) && !drop.includes(e.target)), ...addE]);
    setDirty(true);
    toast(said.join(" · "));
  };
  useEffect(() => { if (mode === "edit") reconcilePreOutputs(); }, [defs, edges, mode, cat]);   // eslint-disable-line react-hooks/exhaustive-deps
  const updateDef = (id: string, patch: Partial<FlowNode>, tag?: string) => {
    pushHist(tag || `${id}:${Object.keys(patch).join(",")}`);
    const curDef = S.current.defs[id];
    if (curDef?.type === "stage" && (curDef.stage === "prediction" || curDef.stage === "split_data") && patch.params) {
      const np = { ...patch.params };
      if (np.split === "test_train" && (np.test_size === undefined || np.test_size === "")) np.test_size = cfg?.split?.test_size ?? 0.25;
      setDefs((ds) => ({ ...ds, [id]: { ...ds[id], ...patch, params: np } }));   // its output boxes: reconcilePreOutputs
      setDirty(true);
      return;
    }
    setDefs((ds) => {
      const n = { ...ds, [id]: { ...ds[id], ...patch } };
      const out = patch.params?.output;
      if (out !== undefined && ds[id].type === "stage")
        for (const e of S.current.edges) if (e.source === id && n[e.target]?.type === "data") n[e.target] = { ...n[e.target], ref: String(out) };
      for (const e of S.current.edges) {                       // a model box with another model: the Custom Pipeline stages that use it follow
        const was = ds[e.source], now = n[e.source], to = n[e.target];
        if (to?.stage === "custom_pipeline" && was?.type === "data" && modelKey(was as any) !== modelKey(now as any) && now.ref)
          n[e.target] = { ...to, params: { ...to.params, stages: (to.params?.stages || []).map((s: PStage) => (modelKey(s.model) === modelKey(was as any) ? { ...s, model: { kind: now.kind!, ref: now.ref!, source: now.source || "app" } } : s)) } };
      }
      return n;
    });
    setDirty(true);
  };
  const setRole = (edgeId: string, role: string) => {
    pushHist();
    setEdges((es) => es.map((e) => (e.id === edgeId ? { ...e, data: { ...(e.data || {}), role }, label: role === "eval" ? "eval" : undefined } : e)));
    setDirty(true);
  };
  const disconnect = (edgeId: string) => { pushHist(); setEdges((es) => es.filter((e) => e.id !== edgeId)); setDirty(true); };
  // CoNLL / pre-annotation into a training stage: the first one is train data, later ones eval (switch it in the inspector)
  const roleFor = (kind: string | undefined, dst: FlowNode) =>
    isTraining(cfg, dst.stage) && TRAIN_DATA.includes(kind || "")
      ? (edges.some((e) => e.target === dst.id && TRAIN_DATA.includes(defs[e.source]?.kind || "") && ((e.data as any)?.role || "train") === "train") ? "eval" : "train")
      : undefined;
  // stage -> stage: through the first stage's output (the one it already has, or a new output node)
  const connectThroughOutput = (src: FlowNode, dst: FlowNode) => {
    const spec = cfg?.stages[src.stage!];
    if (!spec?.out) { toast(`${spec?.label || src.name} makes no output file to pass on`, "err"); return; }
    let outId = edges.find((e) => e.source === src.id && defs[e.target]?.type === "data" && defs[e.target]?.kind === spec.out)?.target;
    const outDef: FlowNode = outId ? defs[outId]
      : { id: uid("d"), x: 0, y: 0, type: "data", kind: spec.out, source: "app", ref: String(src.params?.output || src.name || "output") };
    const prob = connectionProblem(cfg, outDef, dst, false);
    if (prob) { toast(prob, "err"); return; }
    if (outId && edges.some((e) => e.source === outId && e.target === dst.id)) return;
    pushHist();
    const add: Edge[] = [];
    if (!outId) {
      outId = outDef.id;
      const a = nodes.find((n) => n.id === src.id)!.position, b = nodes.find((n) => n.id === dst.id)!.position;
      setDefs((d) => ({ ...d, [outDef.id]: outDef }));
      setNodes((ns) => [...ns, { id: outDef.id, type: "data", position: { x: Math.round((a.x + b.x) / 2), y: Math.round((a.y + b.y) / 2) + 80 }, data: {} }]);
      add.push(toEdge({ from: src.id, to: outDef.id }));
    }
    const role = roleFor(spec.out, dst);
    add.push(toEdge({ from: outId, to: dst.id, role }));
    setEdges((es) => [...es, ...add]);
    setDirty(true);
    toast(`connected through ${outDef.ref}${role ? ` as ${role} data` : ""} · Save to keep it`);
  };
  const onConnect = (c: Connection) => {
    const src = defs[c.source!], dst = defs[c.target!];
    if (src?.type === "stage" && dst?.type === "stage") return connectThroughOutput(src, dst);
    if (downstream(c.target!, edges).has(c.source!)) { toast(`that makes a loop: ${src?.ref || src?.name} is made from ${dst?.name || dst?.ref}`, "err"); return; }
    const prob = connectionProblem(cfg, src, dst, !!producer[c.target!]);
    if (prob) { toast(prob, "err"); return; }
    if (edges.some((e) => e.source === c.source && e.target === c.target)) return;
    pushHist();
    const role = roleFor(src.kind, dst);
    setEdges((es) => [...es, toEdge({ from: c.source!, to: c.target!, role })]);
    setDirty(true);
    if (role) toast(`connected as ${role} data · click the role in the inspector to switch`);
  };
  const doDelete = (ids: string[]) => {
    pushHist();
    const gone = new Set(ids);
    setDefs((ds) => { const n = { ...ds }; gone.forEach((g) => delete n[g]); return n; });
    setNodes((ns) => ns.filter((n) => !gone.has(n.id)));
    setEdges((es) => es.filter((e) => !gone.has(e.source) && !gone.has(e.target)));
    setSel(null); setDirty(true); setModal(null);
    toast(`deleted ${ids.length} node${ids.length > 1 ? "s" : ""} · ↶ Undo or Ctrl+Z brings ${ids.length > 1 ? "them" : "it"} back`);
  };
  const askDelete = (id: string) => {
    const n = S.current.defs[id];
    if (!n) return;
    const es = S.current.edges;
    const ins = es.filter((e) => e.target === id).length, outs = es.filter((e) => e.source === id).map((e) => e.target);
    const made = n.type === "stage" ? outs.filter((o) => S.current.defs[o]?.type === "data") : [];
    const users = [...new Set(made.flatMap((o) => es.filter((e) => e.source === o).map((e) => S.current.defs[e.target]?.name || e.target)))];
    const running = derived[id]?.status === "run";
    let withOuts = false;
    setModal(
      <Modal title={n.type === "stage" ? `Delete stage "${n.name}"?` : `Remove "${n.ref}" from the flow?`} onClose={() => setModal(null)}
        actions={<><button className="btn" onClick={() => setModal(null)}>Cancel</button>
          <button className="btn dangerfill" onClick={() => doDelete(withOuts ? [id, ...made] : [id])}>{n.type === "stage" ? "Delete stage" : "Remove"}</button></>}>
        {running && <div className="need">This stage's job is running. Deleting the stage from the drawing does not stop the job.</div>}
        It has <b>{ins}</b> input{ins === 1 ? "" : "s"} and <b>{outs.length}</b> output{outs.length === 1 ? "" : "s"}; those connections go.
        {made.length > 0 && <>
          <ul>{made.map((o) => <li key={o}>{S.current.defs[o]?.ref}</li>)}</ul>
          <label className="cb"><input type="checkbox" onChange={(e) => { withOuts = e.target.checked; }} />
            <span>also remove its outputs from the flow{users.length ? <> (then <b>{users.join(", ")}</b> lose{users.length === 1 ? "s" : ""} an input)</> : null}</span></label>
        </>}
        <div className="note mt">Files on disk are never deleted: runs/, models/ and data/ stay as they are. Save to keep the change.</div>
      </Modal>);
  };
  /** a copy of a box. Data / model: another box of the same item (to feed more stages without long lines), made by the same stage
   *  if a stage makes it. Stage: its settings and its inputs (with their roles), a name of its own, and its own output names
   *  (<save as>_copy, _copy2 ...: two stages never write the same file); its outputs are new boxes */
  const duplicate = (id: string, force = false) => {           // force: from the stage list (it switches to Edit as well)
    const cur = S.current, n = cur.defs[id], pos = cur.nodes.find((x) => x.id === id)?.position;
    if (!n || !pos || (mode !== "edit" && !force)) return;
    pushHist();
    const nd: Record<string, FlowNode> = {}, nn: Node[] = [], ne: Edge[] = [], nid = uid(n.type === "stage" ? "s" : "d");
    if (n.type === "data") {
      nd[nid] = { ...structuredClone(n), id: nid };
      nn.push({ id: nid, type: "data", position: { x: pos.x + 30, y: pos.y + 90 }, data: {} });
      const maker = producer[id];
      if (maker) ne.push(toEdge({ from: maker, to: nid }));
      toast(`another box of ${n.ref}${maker ? `, made by ${cur.defs[maker]?.name}` : ""}: connect it where you need it · Save to keep it`);
    } else {
      const names = new Set(Object.values(cur.defs).map((d) => d.name)), taken = new Set([...Object.values(cur.defs).map((d) => d.ref), ...(cat || []).map((a) => a.ref)]);
      let name = `${n.name} copy`;
      for (let i = 2; names.has(name); i++) name = `${n.name} copy ${i}`;
      const params = structuredClone(n.params || {}), spec = cfg?.stages[n.stage!];
      const outs = cur.edges.filter((e) => e.source === id && cur.defs[e.target]?.type === "data").map((e) => cur.defs[e.target]);
      if (n.stage === "prediction" && !params.output && outs.length)
        params.output = outs.length === 1 ? outs[0].ref : "prediction";
      if (params.output) {                                     // its own output name: none of its files is in use already
        const base = String(params.output);
        const clash = (o: string) => taken.has(o) || [...taken].some((t) => t && t.startsWith(`${o}_`));
        let o = `${base}_copy`;
        for (let i = 2; clash(o); i++) o = `${base}_copy${i}`;
        params.output = o;
      }
      nd[nid] = { ...structuredClone(n), id: nid, name, params };
      nn.push({ id: nid, type: "stage", position: { x: pos.x, y: pos.y + 140 }, data: {} });
      cur.edges.filter((e) => e.target === id).forEach((e) => ne.push(toEdge({ from: e.source, to: nid, role: (e.data as any)?.role })));
      // its outputs: Prediction and Data splitter get theirs from "save as" (as a new stage does); others one new box
      if (spec?.out && n.stage !== "prediction" && n.stage !== "split_data" && outs.length) {
        const oid = uid("d"), o0 = outs[0], at = cur.nodes.find((x) => x.id === o0.id)?.position || { x: pos.x + 220, y: pos.y };
        nd[oid] = { ...structuredClone(o0), id: oid, ref: String(params.output || `${o0.ref}_copy`) };
        delete nd[oid].label_map;
        nn.push({ id: oid, type: "data", position: { x: at.x, y: at.y + 140 }, data: {} });
        ne.push(toEdge({ from: nid, to: oid }));
      }
      toast(`duplicated ${n.name} as "${name}"${params.output ? `, saves as ${params.output}` : ""} · Save to keep it`);
    }
    setDefs((d) => ({ ...d, ...nd })); setNodes((x) => [...x, ...nn]); setEdges((x) => [...x, ...ne]);
    setSel(nid); setDirty(true);
  };
  /** the stage list's ▲ ▼: ids in the wanted order -> each stage's "order"; a stage still runs after the stages that make its inputs */
  const reorder = (ids: string[], moved: string) => {
    pushHist();
    setDefs((ds) => { const n = { ...ds }; ids.forEach((id, i) => { n[id] = { ...n[id], order: i }; }); return n; });
    setDirty(true);
    const pos = Object.fromEntries(S.current.nodes.map((x) => [x.id, x.position]));
    const after = runOrder(Object.fromEntries(Object.entries(S.current.defs).map(([k, v]) => [k, ids.includes(k) ? { ...v, order: ids.indexOf(k) } : v])), S.current.edges, pos);
    if (after.indexOf(moved) !== ids.indexOf(moved)) toast(`${S.current.defs[moved]?.name} needs another stage's output: it runs after that stage`, "err");
  };
  const autoLayout = () => {
    pushHist();
    const depth: Record<string, number> = {};
    const preds: Record<string, string[]> = {};
    flowEdges.forEach((e) => { (preds[e.to] ||= []).push(e.from); });
    const dfs = (id: string, seen: Set<string>): number => {
      if (depth[id] !== undefined) return depth[id];
      if (seen.has(id)) return 0;
      seen.add(id);
      return (depth[id] = Math.max(-1, ...(preds[id] || []).map((p) => dfs(p, seen))) + 1);
    };
    nodes.forEach((n) => dfs(n.id, new Set()));
    const cols: Record<number, Node[]> = {};
    [...nodes].sort((a, b) => a.position.y - b.position.y).forEach((n) => { (cols[depth[n.id]] ||= []).push(n); });
    const pos: Record<string, { x: number; y: number }> = {};
    Object.entries(cols).forEach(([d, ns]) => ns.forEach((n, i) => { pos[n.id] = { x: 30 + Number(d) * 200, y: 30 + i * 92 }; }));
    setNodes((ns) => ns.map((n) => ({ ...n, position: pos[n.id] || n.position })));
    setDirty(true);
    setTimeout(() => rf.fitView({ padding: 0.15, duration: 250 }), 50);
  };

  // ------------------------------------------------ save / run
  const save = () => {
    const body = {
      nodes: Object.values(defs).map((d) => { const n = nodes.find((x) => x.id === d.id); return { ...d, x: n?.position.x ?? 0, y: n?.position.y ?? 0 }; }),
      edges: flowEdges,
    };
    api.saveFlow(name, body).then((v) => {
      setDerived(v.derived); setPlan(v.plan); setRunner(v.runner); setSavedAt(v.flow.saved); setDirty(false);
      toast(`saved flows/${name}.yaml`, "ok"); reloadFlows();
    }).catch((e) => toast(e.message, "err"));
  };
  const runFlow = () => {
    if (dirty) return toast("save the flow first", "err");
    api.runFlow(name).then((j) => { toast(`▶ running the flow · job ${j.name}`, "ok"); refreshStatus(); reloadJobs(); }).catch((e) => toast(e.message, "err"));
  };
  const runStage = (id: string, existing?: "continue" | "replace") => {
    if (dirty) return toast("save the flow first", "err");
    // Prediction: outputs that hold saved batches -> continue them, or replace them (Resume of a stopped run: continue)
    const status = derived[id]?.status;
    const have = Object.keys(producer).filter((o) => producer[o] === id && derived[o]?.exists);
    if (!existing && defs[id]?.stage === "split_data" && have.length && defs[id]?.params?.existing !== "replace") {
      const names = have.map((o) => defs[o]?.ref || o);
      setModal(
        <Modal title={`${names.join(", ")} already exist${names.length === 1 ? "s" : ""}`} onClose={() => setModal(null)}
          actions={<><button className="btn" onClick={() => setModal(null)}>Cancel</button>
            <button className="btn primary" onClick={() => { setModal(null); runStage(id, "replace"); }}>Replace them</button></>}>
          <ul>{have.map((o) => <li key={o}>{defs[o]?.ref} · {derived[o]?.detail || "on disk"}</li>)}</ul>
          <div><b>Replace</b>: split again with the settings as they are now and write these parts over the old ones.
            To keep them, change the stage's "save as" instead.</div>
        </Modal>);
      return;
    }
    if (!existing && defs[id]?.stage === "prediction" && have.length && status !== "stopped") {
      const names = have.map((o) => defs[o]?.ref || o), go_ = (x: "continue" | "replace") => { setModal(null); runStage(id, x); };
      setModal(
        <Modal title={`${names.join(", ")} already exist${names.length === 1 ? "s" : ""}`} onClose={() => setModal(null)}
          actions={<><button className="btn" onClick={() => setModal(null)}>Cancel</button>
            <button className="btn" onClick={() => go_("continue")}>Continue them</button>
            <button className="btn primary" onClick={() => go_("replace")}>Replace them</button></>}>
          <ul>{have.map((o) => <li key={o}>{defs[o]?.ref} · {derived[o]?.detail || "on disk"}</li>)}</ul>
          <div><b>Replace</b>: delete their saved batches and predict again with the settings as they are now
            (N sample, split, test size, input).</div>
          <div className="mt"><b>Continue</b>: keep the saved batches and predict only the missing ones, e.g. after a crash.
            Works only with the same notes and settings as the run that saved them; otherwise the job stops within seconds and
            changes nothing.</div>
        </Modal>);
      return;
    }
    api.runNode(name, id, existing).then((j) => { toast(`started ${j.name}`, "ok"); refreshStatus(); reloadJobs(); }).catch((e) => toast(e.message, "err"));
  };
  const stopJob = (job: string) => api.stop(job).then(() => { toast(`stopped ${job}`); refreshStatus(); reloadJobs(); }).catch((e) => toast(e.message, "err"));
  const newFlow = () => {
    let nm = "", tpl = true;
    setModal(
      <Modal title="New flow" onClose={() => setModal(null)}
        actions={<><button className="btn" onClick={() => setModal(null)}>Cancel</button>
          <button className="btn primary" onClick={() => api.createFlow(nm.trim(), tpl).then(() => { setModal(null); reloadFlows(); setName(nm.trim()); toast(`created flows/${nm.trim()}.yaml`, "ok"); }).catch((e) => toast(e.message, "err"))}>Create</button></>}>
        <div className="field"><label>name (letters, digits, _ . -)</label><input className="in" autoFocus placeholder="round_11" onChange={(e) => { nm = e.target.value; }} /></div>
        <label className="cb"><input type="checkbox" defaultChecked onChange={(e) => { tpl = e.target.checked; }} /><span>start from the starter flow (teacher → pre-annotate → audit, and training), built from config.yaml</span></label>
      </Modal>);
  };
  const showYaml = () => api.flowYaml(name).then((t) => setModal(
    <Modal wide title={`flows/${name}.yaml`} onClose={() => setModal(null)}><pre className="log" style={{ borderRadius: 5, maxHeight: "65vh" }}>{t}</pre>
      {dirty && <div className="need mt">unsaved changes are not in the file yet</div>}</Modal>)).catch((e) => toast(e.message, "err"));

  // ------------------------------------------------ keys
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (["INPUT", "TEXTAREA", "SELECT"].includes(tag) || modal) return;
      if (e.key === "Escape") setSel(null);
      if (mode !== "edit") return;
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); return; }
      if (e.key === "Delete" || e.key === "Backspace") {
        const se = S.current.edges.filter((x) => x.selected);
        if (se.length) { pushHist(); setEdges((es) => es.filter((x) => !x.selected)); setDirty(true); return; }
        if (sel) askDelete(sel);
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "d" && sel) { e.preventDefault(); duplicate(sel); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (dirty) { e.preventDefault(); e.returnValue = ""; } };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  // ------------------------------------------------ view
  const byId = useMemo(() => Object.fromEntries(nodes.map((n) => [n.id, n])), [nodes]);
  const viewEdges = useMemo(() => edges.map((e) => {
    const live = derived[e.source]?.status === "run" || derived[e.target]?.status === "run";
    const ts = derived[e.target]?.status, planned = !live && (ts === "notrun" || ts === "new" || derived[e.target]?.state === "planned" || !derived[e.target]);
    const hl = sel && (e.source === sel || e.target === sel);
    return {
      ...e, ...edgeDots(byId[e.source], byId[e.target]), animated: live,
      style: { stroke: live ? "#f2b441" : hl ? "#8193ad" : planned ? "#2f3a4a" : "#3a475a", strokeWidth: hl ? 2.2 : 1.6, strokeDasharray: planned && !live ? "4 5" : undefined },
      labelBgPadding: [4, 2] as [number, number], labelBgBorderRadius: 3,
    };
  }), [edges, derived, sel, byId]);
  const stageIds = Object.values(defs).filter((d) => d.type === "stage").map((d) => d.id);
  const fx: FlowCtxT = { defs, derived, mode, sel, cfg, missing, producer, askDelete, duplicate };
  const count = (st: string) => stageIds.filter((id) => stageStatus(fx, id) === st).length;

  // the inspector's width: drag its left edge (300 px to 60 % of the window), remembered; double-click = the default
  const startResize = (e: { preventDefault: () => void }) => {
    e.preventDefault();
    const clamp = (w: number) => Math.round(Math.max(300, Math.min(w, window.innerWidth * 0.6)));
    const move = (ev: MouseEvent) => setInspW(clamp(window.innerWidth - ev.clientX));
    const up = () => { window.removeEventListener("mousemove", move); window.removeEventListener("mouseup", up); document.body.classList.remove("resizing"); };
    window.addEventListener("mousemove", move); window.addEventListener("mouseup", up); document.body.classList.add("resizing");
  };

  return (
    <FlowCtx.Provider value={fx}>
      <div className={`flowpage ${mode === "edit" ? "editing" : "monitor"}`} style={{ gridTemplateColumns: `minmax(0, 1fr) ${inspW}px` }}>
        <div className="ftool">
          <h1>Flow</h1>
          <div style={{ width: 170 }}>
            <Select value={name} options={[...(flows || []).map((f) => ({ value: f.name, label: `${f.name}.yaml` })), { value: "__new", label: "+ new flow…" }]}
              onChange={(v) => { if (v === "__new") newFlow(); else if (!dirty || confirm("Discard unsaved changes?")) setName(v); }} />
          </div>
          <div className="seg"><a className={mode === "monitor" ? "on" : ""} onClick={() => setMode("monitor")}>◉ Monitor</a>
            <a className={`edit ${mode === "edit" ? "on" : ""}`} onClick={() => setMode("edit")}>✎ Edit</a></div>
          {dirty && <span className="dirty">● unsaved changes</span>}
          <span className="spacer" />
          <button className="btn" style={{ marginRight: 22 }} title="a Jupyter notebook of this flow: the same stages, code and settings" onClick={() => setModal(
            <NotebookDialog flow={name} dirty={dirty} onClose={() => setModal(null)} />)}>📓 Notebook</button>
          {mode === "edit" && <>
            <button className="btn" onClick={autoLayout}>Auto-layout</button>
            <button className="btn" disabled={!histN} onClick={undo}>↶ Undo</button>
          </>}
          <button className={`btn ${dirty ? "blue" : ""}`} disabled={!dirty} onClick={save}>Save</button>
          {runner
            ? <button className="btn danger" onClick={() => stopJob(runner)}>■ Stop flow run</button>
            : <button className="btn primary" disabled={dirty} onClick={runFlow} title={dirty ? "save first" : "run every stage that isn't done, in order"}>▶ Run flow</button>}
        </div>
        <div className="canvas" ref={wrap} onDrop={onDrop}
          onDragOver={(e) => { if (mode === "edit" && e.dataTransfer.types.includes(DND)) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; } }}>
          <ReactFlow nodes={nodes} edges={viewEdges} nodeTypes={nodeTypes} onNodesChange={onNodesChange} onEdgesChange={onEdgesChange}
            onConnect={onConnect} onNodeClick={(_, n) => setSel(n.id)} onPaneClick={() => setSel(null)}
            onNodeDragStart={() => pushHist()} onNodeDragStop={() => setDirty(true)}
            nodesDraggable={mode === "edit"} nodesConnectable={mode === "edit"} elementsSelectable edgesFocusable={mode === "edit"}
            deleteKeyCode={null} selectionKeyCode={null} multiSelectionKeyCode={null}
            minZoom={0.25} maxZoom={1.8} proOptions={{ hideAttribution: true }}>
            <Background variant={BackgroundVariant.Dots} gap={18} size={1} color={mode === "edit" ? "#26344a" : "#1c2430"} />
            <Controls showInteractive={false} position="bottom-right" style={{ marginRight: 222 }} />
            <MiniMap pannable zoomable position="bottom-right" maskColor="rgba(10,13,18,.72)" style={{ width: 190, height: 120 }}
              nodeColor={(n) => (n.type === "stage" ? "#3a475a" : MINI[defs[n.id]?.kind || ""] || "#41c9b4")} />
          </ReactFlow>
          {mode === "edit" && cfg && <Palette cfg={cfg} defs={defs} addStage={addStage} addData={addData} />}
          {runner && <div className="banner">▶ the flow is running · job <span className="link" onClick={() => go(`#/jobs/${runner}`)}>{runner}</span></div>}
          <div className="legend"><span><i style={{ background: "var(--blue)" }} />notes / pre-ann.</span><span><i style={{ background: "var(--orange)" }} />CoNLL</span>
            <span><i style={{ background: "var(--teal)" }} />model / pipeline</span><span><i style={{ background: "#2c3746", borderRadius: "50%" }} />stage</span></div>
          <div className="statusline">{Object.keys(defs).length} nodes · {stageIds.length} stages · <b className="g">{count("done")} done</b> · <b className="y">{count("run")} running</b>
            {count("stopped") > 0 && <> · {count("stopped")} stopped</>}{count("failed") > 0 && <> · <b className="r">{count("failed")} failed</b></>} · {count("notrun")} not run
            {count("new") > 0 && <> · <b className="y">{count("new")} need input</b></>}</div>
          <div className="insp-drag" title="drag: the panel's width · double-click: default" onMouseDown={startResize} onDoubleClick={() => setInspW(INSP_W)} />
        </div>
        <Inspector name={name} sel={sel} mode={mode} defs={defs} edges={edges} derived={derived} plan={plan} runner={runner} savedAt={savedAt} dirty={dirty}
          fx={fx} setSel={setSel} setMode={setMode} updateDef={updateDef} setRole={setRole} disconnect={disconnect}
          runStage={runStage} stopJob={stopJob} showYaml={showYaml} reorder={reorder} positions={Object.fromEntries(nodes.map((x) => [x.id, x.position]))} addInput={addInput} setStages={setStages} connectInput={connectInput} moveMap={moveMap}
          save={save} reloadFlow={() => api.flow(name).then((v) => { preSig.current = {}; applyView(v); }).catch((e) => toast(e.message, "err"))} />
      </div>
      {modal}
    </FlowCtx.Provider>
  );
}

// ---------------------------------------------------------------- inspector
interface InspProps {
  name: string; sel: string | null; mode: Mode; defs: Record<string, FlowNode>; edges: Edge[]; derived: Record<string, Derived>; plan: PlanItem[];
  runner: string | null; savedAt: number; dirty: boolean; fx: FlowCtxT; setSel: (s: string | null) => void; setMode: (m: Mode) => void;
  updateDef: (id: string, p: Partial<FlowNode>, tag?: string) => void; setRole: (edgeId: string, role: string) => void; disconnect: (edgeId: string) => void;
  runStage: (id: string) => void; stopJob: (job: string) => void; showYaml: () => void;
  reorder: (ids: string[], moved: string) => void; positions: Record<string, { x: number; y: number }>;
  setStages: (id: string, stages: PStage[]) => void;
  addInput: (kind: string, stageId: string, role?: string | null, item?: { ref: string; source: "config" | "app" }) => void; connectInput: (dataId: string, stageId: string, role?: string | null) => void;
  moveMap: (dataId: string) => void; reloadFlow: () => void; save: () => void;
}

/** the inspector's ✎ Edit (in Monitor mode) and Save, at its top and at its bottom (then ▶ Run / the box's other buttons) */
function SaveEdit({ p }: { p: InspProps }) {
  return <>
    {p.mode !== "edit" && <button className="btn" onClick={() => p.setMode("edit")}>✎ Edit</button>}
    <button className={`btn ${p.dirty ? "blue" : ""}`} disabled={!p.dirty} title={p.dirty ? `save flows/${p.name}.yaml` : "no unsaved changes"} onClick={p.save}>Save</button>
  </>;
}

/** a data box's name: renames its file / folder, its library entry, and the boxes that use it in every flow (server/rename.py) */
function RenameBox({ node, maker, origin, dirty, onDone }: { node: FlowNode; maker?: string; origin?: string; dirty: boolean; onDone: () => void }) {
  const { toast, reloadCat } = useApp();
  const [nm, setNm] = useState(node.ref || "");
  useEffect(() => setNm(node.ref || ""), [node.ref]);
  const blocked = node.kind === "base_pipeline" || node.kind === "pretrained" ? "a pretrained model or pipeline keeps its name"
    : node.kind === "rule_based" ? "rename it on its Rule-based models page (Edit)"
      : node.source !== "app" && origin === "config" ? "an entry of config.yaml: rename it on the Config page" : null;
  const b = { kind: node.kind!, ref: node.ref!, source: node.source || "config", new: nm.trim() };
  const go_ = () => api.rename({ ...b, dry: true }).then((pl) => {
    const lines = [
      pl.move ? `• ${pl.move[0]}\n   → ${pl.move[1]}` : "• not on disk yet: only the name",
      ...(pl.library ? ["• its library entry"] : []),
      ...pl.flows.map((f) => `• flow ${f.flow}: ${f.boxes} box${f.boxes > 1 ? "es" : ""}${f.save_as.length ? ` · ${f.save_as.join(", ")}'s save as` : ""}`),
      ...pl.relink.map((r) => `• pipeline ${r.pipeline}: its ModernBERT stage is pointed at the new folder`)];
    if (!confirm(`Rename ${pl.old} → ${pl.new}?\n\n${lines.join("\n")}\n\nJobs that ran before keep the old path in their record; notebooks made before need to be made again.`)) return;
    return api.rename(b).then(() => { toast(`renamed ${pl.old} → ${pl.new}`, "ok"); reloadCat(); onDone(); });
  }).catch((e) => toast(e.message, "err"));
  const same = !nm.trim() || nm.trim() === node.ref;
  return (
    <div className="sec"><div className="field"><label>name</label>
      <div className="row" style={{ gap: 6 }}><div style={{ flex: 1 }}><TextIn value={nm} onChange={setNm} /></div>
        <button className="btn" disabled={same || dirty || !!blocked} onClick={go_}>Rename</button></div>
      <div className="help">{blocked || (dirty && !same ? "save the flow first" : `renames its file / folder and the boxes that use it, in every flow${maker ? `, and ${maker}'s save as` : ""}`)}</div>
    </div></div>
  );
}

/** the stage's job: CPU / RAM and its log; while it runs a longer live log (+ the progress bar when the inspector has none) */
/** Train ModernBERT: how much of a CoNLL input to use (a random part, the same each run), next to the file's size */
function UseRow({ node, value, edit, onChange, predict, nSample }: { node: FlowNode; value: string; edit: boolean; onChange: (v: string) => void; predict?: boolean; nSample?: number }) {
  // predict: a Prediction's dataset (notes: every row; CoNLL: its notes; pre-annotation: each text once), sampled before the split;
  // else a training input (CoNLL: by note, or by sentence when it holds one note; pre-annotation: made a CoNLL first)
  const kind = node.kind, pre = kind === "preannotation";
  const [inf] = usePoll(() => api.info(kind!, node.ref!, node.source || "config"), 0, [kind, node.ref, node.source]);
  const fact = (k: string) => inf?.facts.find((f) => f[0] === k)?.[1] || "";
  const num = (s_: string | undefined) => Number((s_ || "").replace(/,/g, "")) || 0;
  const rows = num(fact("notes (rows)").split(" ")[0]), uniq = num(/([\d,]+) unique texts/.exec(fact("notes (rows)"))?.[1]);
  const notes = kind === "notes" ? rows : pre ? (uniq || rows) : num(fact("notes")), sents = kind === "conll" ? num(fact("sentences")) : 0;
  const bySent = !predict && kind === "conll" && notes < 2;              // training: a 1-note CoNLL is sampled by sentence
  const unit = bySent ? "sentences" : "notes", total = bySent ? sents : notes;
  const v = value.trim().toLowerCase(), m = /^(\d+(?:\.\d+)?)\s*%$|^(\d+)$/.exec(v);
  const bad = !!v && v !== "all" && (!m || (m[1] != null ? !(+m[1] > 0 && +m[1] <= 100) : +m[2] < 1));
  const k = !m || !total ? null : m[1] != null ? Math.max(1, Math.round((total * +m[1]) / 100)) : Math.min(+m[2], total);
  const size = !inf ? "…" : `${notes.toLocaleString()} notes` + (kind === "conll" ? ` · ${sents.toLocaleString()} sentences`
    : pre ? (predict ? " (each text once)" : " · made a CoNLL when training starts") : "");
  const ns = predict && !v && nSample && nSample > 0 && total ? Math.min(nSample, total) : null;   // empty: the stage's N sample applies
  const say = bad ? "a share like 25% or a number of notes like 300"
    : ns != null && ns < total ? `→ ${ns.toLocaleString()} of ${total.toLocaleString()} notes (the stage's N sample), before the split`
      : k != null && k < total ? `→ ${k.toLocaleString()} of ${total.toLocaleString()} ${unit}${predict ? ", before the split" : ""}` : `all · ${size}`;
  const what = predict ? "dataset (taken before the test / train split)"
    : pre ? "pre-annotation (of the CoNLL made from it: repeated texts dropped, clinical codes set to O, as the Code filter stage does)" : "CoNLL";
  return (
    <div className="userow" title={`a random part of this ${what}, the same each run; empty / all / 100% = all of it`}>
      <span>use</span>
      {edit ? <input className={`in ${bad ? "bad" : ""}`} value={value} placeholder="all" onChange={(e) => onChange(e.target.value)} />
        : <b>{value || "all"}</b>}
      <span className={bad ? "r" : "muted"}>{say}</span>
    </div>
  );
}

const INSP_W = 420;
const TRAIN_DATA = ["conll", "preannotation"];                    // Train ModernBERT's data inputs (a pre-annotation is made a CoNLL)                                               // the inspector's default width (px)

function JobMini({ job, running, progress }: { job: string; running?: boolean; progress?: Derived["progress"] }) {
  const { go } = useApp();
  const [j] = usePoll(() => api.job(job, 30), 3000, [job]);
  const pre = useRef<HTMLPreElement>(null);
  const tail = (j?.log || "").split("\n").slice(running ? -20 : -6).join("\n");
  useEffect(() => { if (running && pre.current) pre.current.scrollTop = pre.current.scrollHeight; }, [tail, running]);   // follow the end
  if (!j) return null;
  const res = j.resources || [], last = res[res.length - 1];
  return (
    <div className="sec">
      <h4>{running ? "job log · live" : "job"} <span className="a" onClick={() => go(`#/jobs/${j.name}`)}>full log ↗</span></h4>
      {progress && <div style={{ marginBottom: 8 }}><ProgressBar p={progress} status="running" /></div>}
      <div className="kv"><span>job</span><span>{j.name}</span><span>started</span><span>{fmtTime(j.started)} · {fmtDur(j.duration)}</span>
        {last && <><span>job CPU · RAM</span><span>{last.job_cores.toFixed(1)} cores · {last.job_ram_gb.toFixed(1)} GB</span></>}</div>
      {res.length > 1 && <div className="mt"><Spark pts={res.map((r) => [r.t, r.job_cores])} color="#f2b441" height={46} /></div>}
      <pre ref={pre} className="tail mt" style={running ? { maxHeight: 300 } : undefined}>{tail || "(no output yet)"}</pre>
    </div>
  );
}

/** Custom Pipeline in the inspector: its stages, and the editor in a window */
function PipelineSec({ node, edit, boxes, canvas, onStages }: { node: FlowNode; edit: boolean; boxes: FlowNode[]; canvas: FlowNode[]; onStages: (s: PStage[]) => void }) {
  const { cfg, cat, toast } = useApp();
  const [open, setOpen] = useState(false);
  const [pipes] = usePoll(api.pipes, 0, [node.id]);
  const stages: PStage[] = node.params?.stages || [], kinds = cfg?.stages.custom_pipeline?.inputs.flatMap((i) => i.kinds) || [];
  const models: Model[] = (cat || []).filter((a) => kinds.includes(a.kind) && a.exists !== false);
  for (const b of canvas) if (b.type === "data" && b.ref && kinds.includes(b.kind!) && !models.some((m) => modelKey(m) === `${b.kind}:${b.ref}`))   // made by another stage, not made yet
    models.push({ kind: b.kind!, ref: b.ref, source: b.source || "app", detail: "on the canvas, not made yet" });
  useEffect(() => { const n = edit && cat && fillPicks(cfg, stages, (cat as Model[]).filter((a) => (a as any).exists !== false)); if (n) onStages(n); }, [edit, cat, cfg, node.id]);   // eslint-disable-line  a new box: the default list's models
  const idle = boxes.filter((b) => b.ref && !stages.some((s) => modelKey(s.model) === `${b.kind}:${b.ref}`));
  return (
    <div className="sec"><h4>stages · {stages.length}</h4>
      <PipelineList stages={stages} />
      {edit && idle.map((b) => { const m = models.find((x) => modelKey(x) === `${b.kind}:${b.ref}`)!, type = typeFor(cfg, m);
        return <button key={b.id} className="btn small" style={{ margin: "0 6px 6px 0" }} onClick={() => onStages(insertStage(cfg, stages, placeFor(stages, type), type, m, models))}>＋ add {b.ref} as a stage</button>; })}
      {edit && <div className="row" style={{ gap: 8 }}><button className="btn blue" onClick={() => setOpen(true)}>✎ Edit stages</button>
        <Select value="" options={[{ value: "", label: "use a saved pipeline's…" }, ...(pipes?.pipelines || []).map((x) => ({ value: x.name, label: x.name }))]} onChange={(v) => v && api.pipeGet(v).then((x) => onStages(x.stages)).catch((e) => toast(e.message, "err"))} /></div>}
      {open && <Modal huge title={`${node.name} · stages`} onClose={() => setOpen(false)}><div style={{ overflow: "auto", padding: 14 }}><PipelineEditor stages={stages} models={models} onChange={onStages} /></div></Modal>}
    </div>
  );
}

/** a finished stage's results in the inspector, and the button to its full report */
function StageReport({ stage, job, status }: { stage: string; job: string; status: string }) {
  const { go } = useApp();
  const [cf] = usePoll(() => (stage === "code_filter" && status === "done" ? api.codes(job) : Promise.resolve(null as any)), 0, [job, stage, status]);
  const [tr] = usePoll(() => (stage === "train_bert" && status === "done" ? api.training(job) : Promise.resolve(null as any)), 0, [job, stage, status]);
  const [ev] = usePoll(() => (stage === "prediction" && status !== "run" ? api.evalReport(job) : Promise.resolve(null as any)), 0, [job, stage, status]);
  const label = ev?.datasets?.length ? "Open evaluation report →" : { audit: "Open audit report →", phi_guard_check: "Open audit report →", code_filter: "Open code filter report →", train_bert: "Open training report →",
    build_pipeline: "Open pipeline report →", custom_pipeline: "Open pipeline report →", prediction: "Open prediction job →", rule_based: "Open rule-based model job →", split_data: "Open split job →" }[stage] || "Open job →";
  const f3 = (x: number | null | undefined) => (x == null ? "—" : x.toFixed(3));
  const S = cf?.summary;
  const best = tr?.evals?.length ? tr.evals.reduce((a: any, b: any) => ((b.f1 ?? 0) > (a.f1 ?? 0) ? b : a)) : null;
  return (
    <div className="sec">
      <h4>results</h4>
      {S && <div className="kv" style={{ marginBottom: 10 }}>
        <span>codes set to O</span><span>{S.codes} in {S.notes_with_codes} of {S.notes} notes</span>
        <span>entities</span><span>{S.entities_before} → {S.entities_after}</span>
        <span>cleaned CoNLL</span><span>{String(S.conll).split("/").slice(-1)[0]}</span></div>}
      {tr && <div className="kv" style={{ marginBottom: 10 }}>
        <span>best dev tok F1</span><span className="g">{(tr.meta?.best_dev_tok_f1 ?? best?.f1)?.toFixed?.(3) ?? "—"}</span>
        <span>P · R</span><span>{best ? `${best.p?.toFixed(3)} · ${best.r?.toFixed(3)}` : "—"}</span>
        <span>model</span><span>{tr.model.ready ? `${tr.output} · ${tr.model.size_mb} MB` : "not saved"}</span>
        {tr.model.new_labels.length > 0 && <><span>new labels</span><span className="y">{tr.model.new_labels.join(", ")}</span></>}</div>}
      {ev?.datasets?.length > 0 && <table className="ctable" style={{ marginBottom: 10 }}>
        <thead><tr>{ev.pipelines?.length > 1 && <th>pipeline</th>}<th>dataset</th><th title="all labels, over the tokens (without O)">F1</th><th>R</th><th>P</th><th title="PHI or not, whatever the label">PHI F1</th><th title="ground-truth PHI tokens no prediction touches">leaked tokens</th></tr></thead>
        <tbody>{ev.datasets.map((d: any) => { const a = d.scores[d.scores.length - 1]; return (
          <tr key={d.k}>{ev.pipelines?.length > 1 && <td className="mono">{d.pipeline}</td>}<td className="mono" title={`${d.notes} notes · ${d.kind}`}>{d.dataset || d.name}</td><td className="mono g">{f3(a.F1)}</td><td className="mono">{f3(a.R)}</td>
            <td className="mono">{f3(a.P)}</td><td className="mono">{f3(a.PHI_F1)}</td><td className={`mono ${a.leaked_tokens ? "r" : ""}`}>{a.leaked_tokens}</td></tr>); })}</tbody></table>}
      <div className="acts">
        <button className="btn primary" onClick={() => go(`#/jobs/${job}`)}>{label}</button>
        {stage === "code_filter" && status === "done" && <a className="btn" href={api.conllFileUrl(job)} download>⬇ cleaned CoNLL</a>}
      </div>
    </div>
  );
}

function Inspector(p: InspProps) {
  const { cfg, cat, go } = useApp();
  const [viewing, setViewing] = useState<{ kind: string; ref: string; source: string } | null>(null);
  const [drag, setDrag] = useState<{ id: string; at: number | null } | null>(null);   // the stage list: a row dragged to a new place
  const { sel, defs, mode, derived, fx } = p;
  const edit = mode === "edit";
  if (!sel || !defs[sel]) {
    const ids = runOrder(defs, p.edges, p.positions), stages = ids.map((id) => defs[id]);
    const move = (i: number, d: number) => { const v = [...ids]; [v[i], v[i + d]] = [v[i + d], v[i]]; p.reorder(v, ids[i]); };
    const drop = () => {                                       // the dragged stage goes before row `at` (at = length: last)
      if (!drag || drag.at === null) return setDrag(null);
      const from = ids.indexOf(drag.id), v = ids.filter((x) => x !== drag.id);
      v.splice(drag.at > from ? drag.at - 1 : drag.at, 0, drag.id);
      setDrag(null);
      if (v.join() !== ids.join()) p.reorder(v, drag.id);
    };
    return (
      <aside className="insp">
        <header><div className="kind">flow</div><h2>{p.name}.yaml</h2>
          <div className="st">{stages.length} stages · saved {fmtTime(p.savedAt)}{p.dirty && <span className="y"> · unsaved changes</span>}</div></header>
        <div className="insp-top"><SaveEdit p={p} /></div>
        <div className="sec"><h4>stages · in run order</h4>
          {stages.map((s, i) => { const st = stageStatus(fx, s.id); return (
            <div key={s.id} className={`inrow click drow ${drag?.id === s.id ? "dragging" : ""} ${drag && drag.at === i ? "dropbefore" : ""} ${drag && drag.at === stages.length && i === stages.length - 1 ? "dropafter" : ""}`}
              draggable title="drag to change the run order" onClick={() => p.setSel(s.id)}
              onDragStart={(e) => { e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", s.id); setDrag({ id: s.id, at: null }); }}
              onDragOver={(e) => { if (!drag) return; e.preventDefault(); const r = e.currentTarget.getBoundingClientRect(); const at = e.clientY < r.top + r.height / 2 ? i : i + 1; if (at !== drag.at) setDrag({ ...drag, at }); }}
              onDrop={(e) => { e.preventDefault(); drop(); }} onDragEnd={() => setDrag(null)}>
              <span className="dim mono" style={{ width: 18 }}>{i + 1}</span>
              <span style={{ display: "flex", flex: "none", gap: 0 }} onClick={(e) => e.stopPropagation()}>
                <button className="jdel mv" disabled={i === 0} title="run it earlier" aria-label={`move ${s.name} up`} onClick={() => move(i, -1)}>▲</button>
                <button className="jdel mv" disabled={i === stages.length - 1} title="run it later" aria-label={`move ${s.name} down`} onClick={() => move(i, 1)}>▼</button></span>
              <span className="nm">{s.name}</span>
              <span style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 2, flex: "none" }} onClick={(e) => e.stopPropagation()}>
                {st === "run" && derived[s.id]?.job
                  ? <button className="jdel stopb" title="stop its job" aria-label={`stop ${s.name}`} onClick={() => p.stopJob(derived[s.id].job!)}>■</button>
                  : <button className="jdel go" disabled={st === "soon" || !!fx.missing(s.id).length || p.dirty || !!p.runner} aria-label={`start ${s.name}`}
                      title={p.dirty ? "save the flow first" : fx.missing(s.id).length ? `needs input: ${fx.missing(s.id).join("; ")}` : p.runner ? "the whole flow is running" : st === "done" || st === "failed" || st === "stopped" ? "run it again" : "run this stage"}
                      onClick={() => p.runStage(s.id)}>▶</button>}
                <button className="jdel mv" title="duplicate it (opens Edit): the same settings and inputs, its own name and outputs" aria-label={`duplicate ${s.name}`} onClick={() => { p.setMode("edit"); fx.duplicate(s.id, true); }}>⧉</button>
                <button className="jdel mv" title="edit its settings" aria-label={`edit ${s.name}`} onClick={() => { p.setMode("edit"); p.setSel(s.id); }}>✎</button>
                <Pill status={st} /></span></div>); })}
          {stages.length > 1 && <div className="note">drag a stage, or ▲ ▼: the order ▶ Run flow takes them in (Save to keep it); a stage always runs after the stages that make its inputs · ▶ / ■ start / stop one stage · ⧉ duplicate · ✎ edit</div>}
          {!stages.length && <div className="note">no stages yet: switch to ✎ Edit and add one</div>}
        </div>
        <div className="sec"><h4>▶ run flow would</h4>
          {p.plan.length ? p.plan.map((x, i) => <div key={x.node} className="note">{i + 1}. {x.action} · <span style={{ color: "var(--text)" }}>{x.name}</span></div>)
            : <div className="note g">nothing to do: every stage is done</div>}
          <div className="note mt">done stages are skipped; each stage runs as its own job, one after another</div>
        </div>
        <div className="sec acts">
          <SaveEdit p={p} />
          <button className="btn" onClick={p.showYaml}>View YAML</button>
          <button className="btn" onClick={() => go("#/jobs")}>All jobs</button>
        </div>
      </aside>
    );
  }
  const n = defs[sel];
  const d = derived[sel] || {};
  const ins = p.edges.filter((e) => e.target === sel), outs = p.edges.filter((e) => e.source === sel);

  if (n.type === "data") {
    const made = fx.producer[sel];
    const options = (cat || []).filter((a) => a.kind === n.kind);
    return (
      <aside className="insp">
        <header><div className="kind" style={{ color: KIND_COLOR[n.kind!] }}>{KIND_LABEL[n.kind!]} · {n.kind === "base_pipeline" || n.kind === "pretrained" ? "JSL Models Hub" : n.source === "app" ? "app output" : "imported / config.yaml"}</div>
          <h2>{n.ref || "(pick one)"}</h2><div className="st">{d.state || "—"}{d.detail ? ` · ${d.detail}` : ""}</div></header>
        <div className="insp-top"><SaveEdit p={p} /></div>
        {edit && !made && <div className="sec"><div className="field"><label>which {KIND_LABEL[n.kind!]}</label>
          <Select value={`${n.source}:${n.ref}`} options={[...(n.ref && !options.some((o) => o.ref === n.ref && o.source === n.source) ? [{ value: `${n.source}:${n.ref}`, label: `${n.ref} (not found)` }] : []),
            ...options.map((o) => ({ value: `${o.source}:${o.ref}`, label: `${o.ref} · ${o.source === "app" ? "app" : "config"}${o.exists === false ? " · missing" : ""}` }))]}
            onChange={(v) => { const [source, ...r] = v.split(":"); p.updateDef(sel, { source: source as any, ref: r.join(":") }); }} /></div>
          {UPLOADABLE[n.kind!] && <div className="row" style={{ gap: 8, alignItems: "center", marginTop: 8 }}>
            <UploadButton kind={n.kind!} small onDone={(name) => p.updateDef(sel, { source: "config", ref: name })} />
            <span className="note" style={{ margin: 0 }}>{UPLOADABLE[n.kind!].what}</span></div>}</div>}
        {edit && made && defs[made]?.stage === "prediction" && <div className="sec note">the name is set by <b style={{ color: "var(--text)" }}>{defs[made]?.name}</b>'s "save as"</div>}
        {edit && n.ref && !(made && defs[made]?.stage === "prediction") && <RenameBox node={n} maker={made ? defs[made]?.name : undefined}
          origin={(cat || []).find((a) => a.kind === n.kind && a.ref === n.ref && a.source === n.source)?.origin} dirty={p.dirty} onDone={p.reloadFlow} />}
        {n.ref && <InfoPanel kind={n.kind!} refName={n.ref} source={n.source || "config"} />}
        <div className="sec"><div className="kv">
          <span>path</span><span>{d.path || "—"}</span>
          <span>made by</span><span>{made ? defs[made]?.name : n.kind === "base_pipeline" || n.kind === "pretrained" ? "pretrained (John Snow Labs)" : "config.yaml / on disk"}</span>
          <span>used by</span><span>{outs.map((e) => defs[e.target]?.name || defs[e.target]?.ref).join(", ") || "—"}</span>
        </div></div>
        <div className="sec acts">
          <SaveEdit p={p} />
          {VIEWABLE.includes(n.kind!) && n.ref && d.exists && <button className="btn primary" onClick={() => setViewing({ kind: n.kind!, ref: n.ref!, source: n.source || "config" })}>View data</button>}
          {edit && <button className="btn" title="another box of the same item (Ctrl+D)" onClick={() => fx.duplicate(sel)}>⧉ Duplicate</button>}
          {edit && <button className="btn danger" onClick={() => fx.askDelete(sel)}>Remove from flow</button>}
        </div>
        {viewing && <DataViewer kind={viewing.kind} refName={viewing.ref} source={viewing.source} onClose={() => setViewing(null)} />}
      </aside>
    );
  }

  // stage
  const spec = cfg?.stages[n.stage!];
  const st = stageStatus(fx, sel);
  const miss = fx.missing(sel);
  const params = n.params || {};
  const fields = stageFields(cfg, n.stage!).map((f) => n.stage === "prediction" && f.key === "output"
    ? S2.predictionField(f, params, ins.map((e) => defs[e.source]).filter(Boolean)) : f);
  const roleable = isTraining(cfg, n.stage);
  // the inputs with a "use" line (a random part): training data, and a Prediction's datasets
  const usable = (s: FlowNode) => !!s.ref && (roleable ? TRAIN_DATA.includes(s.kind!) : n.stage === "prediction" && PREDICTION_INPUTS.includes(s.kind!));
  return (
    <aside className="insp">
      <header><div className="kind">stage · {spec?.label || cfg?.coming[n.stage!] || n.stage}<span style={{ marginLeft: "auto" }}><Pill status={st} /></span></div>
        <h2>{n.name}</h2><div className="st">{d.runs ? `${d.runs} run${d.runs > 1 ? "s" : ""} · last ${d.job}` : "never run"}</div></header>
      <div className="insp-top"><SaveEdit p={p} /></div>
      {edit && <div className="sec"><div className="field"><label>stage name</label><TextIn value={n.name} onChange={(v) => p.updateDef(sel, { name: v })} /></div></div>}
      {!edit && (st === "run" || st === "stopped" || st === "failed" || st === "done") && (
        <div className="sec">
          {d.progress ? <ProgressBar p={d.progress} status={st === "run" ? "running" : st} /> : <div className="mono muted">{st === "run" ? "starting…" : ""}</div>}
          {d.result && <div className="mono mt">result <b>{d.result}</b></div>}
          {d.error && <div className="errbox">{d.error}</div>}
        </div>)}
      <div className="sec"><h4>inputs</h4>
        {ins.map((e) => { const s = defs[e.source]; if (!s) return null; const role = (e.data as any)?.role || "train"; return (
          <Fragment key={e.id}>
          <div className={`inrow ${usable(s) ? "withuse" : ""}`}><i style={{ background: KIND_COLOR[s.kind!] || "#8592a3" }} /><span className="nm">{s.ref || s.name}</span>
            {roleable && TRAIN_DATA.includes(s.kind!) && (edit
              ? <span className={`role ${role}`} title="click: train ↔ eval" onClick={() => p.setRole(e.id, role === "eval" ? "train" : "eval")}>{role}</span>
              : <span className={`role ${role}`}>{role}</span>)}
            {edit && <span className="x" title="disconnect" onClick={() => p.disconnect(e.id)}>✕</span>}
          </div>
          {usable(s) && <UseRow node={s} edit={edit} predict={n.stage === "prediction"} nSample={Number(params.n_sample) || 0} value={String((params.use || {})[s.ref!] ?? "")}
            onChange={(v) => p.updateDef(sel, { params: { ...params, use: { ...(params.use || {}), [s.ref!]: v } } }, `${sel}:use`)} />}
          </Fragment>); })}
        {!edit && miss.map((m) => <div key={m} className="need">{m}</div>)}
        {edit && spec && spec.inputs.map((i) => {
          const n_ = ins.filter((e) => { const s_ = defs[e.source]; return s_?.type === "data" && i.kinds.includes(s_.kind!) && (i.role == null || ((e.data as any)?.role || "train") === i.role); }).length;
          const need = n_ < i.min, more = !need && n_ < i.max;
          if (!need && !more) return null;
          const after = downstream(sel, p.edges);                 // its own outputs and what they feed: would be a loop
          const ready = (id: string) => (derived[id]?.state || "ready") !== "planned" && derived[id]?.exists !== false;
          const onCanvas = Object.values(defs).filter((d_) => d_.type === "data" && i.kinds.includes(d_.kind!) && !after.has(d_.id)
            && !ins.some((e) => e.source === d_.id)).sort((a_, b_) => Number(ready(b_.id)) - Number(ready(a_.id)));
          const what = i.kinds.map((k) => KIND_LABEL[k]).join(" / ");
          return (
            <div key={i.key} className={need ? "need" : "addrow"}>
              <div className="lblrow"><span>{i.key}{i.role ? ` (${i.role})` : ""}: {need ? `needs ${i.min === 1 ? "a" : i.min} ${what}` : i.min === 0 && n_ === 0 ? `optional ${what}` : `add another ${what}`}</span>
                <StageUploads key={sel} stage={n.stage!} kinds={i.kinds} onDone={(kind, name) => p.addInput(kind, sel, i.role, { ref: name, source: kind === "rule_based" ? "app" : "config" })} /></div>
              <div className="row" style={{ marginTop: 6, gap: 6 }}>
                {onCanvas.slice(0, 4).map((d_) => <button key={d_.id} className="btn small" title={ready(d_.id) ? "on disk" : "made by another stage, not made yet"}
                  onClick={() => p.connectInput(d_.id, sel, i.role)}>↳ connect {d_.ref || d_.name}{ready(d_.id) ? "" : " (not made yet)"}</button>)}
                {i.kinds.map((k) => <button key={k} className="btn small" onClick={() => p.addInput(k, sel, i.role)}>+ new {KIND_LABEL[k]}</button>)}
              </div>
            </div>);
        })}
        {!ins.length && !miss.length && !edit && <div className="note">none</div>}
        {edit && n.stage === "audit" && !ins.some((e) => defs[e.source]?.kind === "guard") && <div style={{ marginTop: 8 }}><GuardNote /></div>}
        {edit && otherUploads(spec).length > 0 && <div style={{ marginTop: 8 }}><StageUploads key={sel} stage={n.stage!} kinds={otherUploads(spec)} onDone={() => {}} /></div>}
      </div>
      {roleable && <TrainMapPanel noBase={!spec?.inputs.some((i) => i.kinds.includes("bert"))}
        inputs={ins.map((e) => ({ node: defs[e.source], role: (e.data as any)?.role || "train" })).filter((x) => TRAIN_DATA.includes(x.node?.kind || "") && x.node.ref)}
        base={ins.map((e) => defs[e.source]).find((x) => x?.kind === "bert" && x.ref) || null}
        map={params.label_map || {}} edit={true}
        onMap={(m) => p.updateDef(sel, { params: { ...params, label_map: m } }, `${sel}:label_map`)} />}
      {spec?.step === "rule_based" && <RuleSetSelect type={spec.rule_type} value={String(params.output || "")} edit={edit} onChange={(v) => p.updateDef(sel, { params: { ...params, output: v } }, `${sel}:output`)} />}
      {n.stage === "build_pipeline" && (params.rules || []).length > 0 && <RulePicker value={params.rules} edit={edit} onChange={(v) => p.updateDef(sel, { params: { ...params, rules: v } }, `${sel}:rules`)} />}
      {n.stage === "prediction" && params.mode === "eval" && <TrainMapPanel mode="eval"
        inputs={ins.map((e) => ({ node: defs[e.source], role: "data" })).filter((x) => (x.node?.kind === "conll" || x.node?.kind === "preannotation") && x.node.ref)}
        base={ins.map((e) => defs[e.source]).find((x) => (x?.kind === "pipeline" || x?.kind === "base_pipeline") && x.ref) || null}
        bases={ins.map((e) => defs[e.source]).filter((x) => (x?.kind === "pipeline" || x?.kind === "base_pipeline") && x.ref)}
        ignore={String(params.ignore ?? "").split(",").map((x) => x.trim()).filter(Boolean)}
        map={params.label_map || {}} edit={true}
        onMap={(m) => p.updateDef(sel, { params: { ...params, label_map: m } }, `${sel}:label_map`)} />}
      {n.stage === "custom_pipeline" && <PipelineSec node={n} edit={edit} boxes={ins.map((e) => defs[e.source]).filter((x) => x?.type === "data")} canvas={Object.values(defs)} onStages={(v) => p.setStages(sel, v)} />}
      <div className="sec"><h4>parameters</h4>
        {edit
          ? fields.filter((f) => f.type !== "pipeline" && shown(f, params, ins.map((e) => defs[e.source]?.kind))).map((f) => {
            const src = ins.map((e) => defs[e.source]).find((x) => x?.type === "data" && x.ref);
            return <FieldInput key={f.key} f={f} params={params} art={src ? { kind: src.kind!, ref: src.ref!, source: src.source || "config" } : null}
              onChange={(v) => p.updateDef(sel, { params: { ...params, [f.key]: v } }, `${sel}:${f.key}`)} />; })
          : <div className="kv">{fields.filter((f) => f.type !== "pipeline" && shown(f, params, ins.map((e) => defs[e.source]?.kind))).map((f) =>
              <Fragment key={f.key}><span>{f.label.replace(/ \(.*\)$/, "")}</span><span>{params[f.key] === undefined || params[f.key] === "" ? "—" : f.optionLabels?.[params[f.key]] || (f.type === "parts" ? S2.splitParts(params).map((x) => `${x.name} ${x.pct}%`).join(" · ") : f.type === "bool" ? (params[f.key] ? "True" : "False") : f.key === "zs_labels" ? String(params[f.key]).split("\n").map((x) => x.split(":")[0].trim()).filter(Boolean).join(", ") : String(params[f.key]).slice(0, 160))}{f.key === "output" && fieldHelp(f, params) ? ` ${fieldHelp(f, params)}` : ""}</span></Fragment>)}</div>}
        {edit && d.status === "run" && <div className="note">running: changes apply to the next run</div>}
      </div>
      {d.job && (!edit || st === "run") && <JobMini job={d.job} running={st === "run"} progress={edit && st === "run" ? d.progress : undefined} />}   {/* edit mode: while it runs */}
      <div className="sec acts">
        <SaveEdit p={p} />
        {st === "run" && d.job && <button className="btn danger" onClick={() => p.stopJob(d.job!)}>■ Stop</button>}
        {st === "run" && d.job && <button className="btn" title={`the running job ${d.job}: progress and live log`} onClick={() => go(`#/jobs/${d.job}`)}>Open job ↗</button>}
        {st !== "run" && st !== "soon" && (
          <button className={`btn ${st === "stopped" && n.stage === "prediction" ? "primary" : ""}`} disabled={!!miss.length || p.dirty || !!p.runner}
            title={p.dirty ? "save first" : miss.length ? "needs input" : p.runner ? "the whole flow is running" : ""} onClick={() => p.runStage(sel)}>
            {st === "stopped" && n.stage === "prediction" ? "▶ Resume" : st === "done" || st === "failed" || st === "stopped" ? "▶ Run again" : "▶ Run this stage"}</button>)}
        {edit && d.job && st !== "run" && <button className="btn" title={`its last run (${d.job}): the log, and its report (evaluation, training, audit …)`} onClick={() => go(`#/jobs/${d.job}`)}>{n.stage === "prediction" && n.params?.mode === "eval" ? "Open evaluation report ↗" : "Open last run ↗"}</button>}
        {edit && <button className="btn" title="the same settings and inputs, its own name and outputs (Ctrl+D)" onClick={() => fx.duplicate(sel)}>⧉ Duplicate</button>}
        {edit && <button className="btn danger" onClick={() => fx.askDelete(sel)}>Delete stage</button>}
      </div>
      {!edit && d.job && st !== "run" && <StageReport stage={n.stage!} job={d.job} status={st} />}
    </aside>
  );
}
