import { BaseEdge, Controls, EdgeLabelRenderer, getBezierPath, Handle, Position, ReactFlow, ReactFlowProvider, useReactFlow, useStore, type Edge, type EdgeProps, type Node } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { createContext, useContext, useEffect, useMemo } from "react";
import type { PStage } from "../api";
import { annotators, graphLayout, links, NODE_H, NODE_W, stageProblems, stageTitle, unread, type Model } from "../pipeline";
import { useApp } from "./ui";

/** a colour per type of column */
export const COL_COLOR: Record<string, string> = { document: "var(--blue)", token: "#7d8ba0", embeddings: "#c98bd8", chunk: "var(--amber)", named_entity: "var(--violet)", deid: "var(--green)" };
const Ctx = createContext<{ cut: (from: number, to: number) => void }>({ cut: () => {} });

function GNode({ data: d }: { data: any }) {
  return (
    <div className={`gnode ${d.on ? "on" : ""} ${d.near ? "near" : ""} ${d.bad ? "bad" : ""} ${d.lost ? "lost" : ""}`} style={{ width: NODE_W, height: NODE_H, borderLeftColor: COL_COLOR[d.makes] }} title={d.tip} data-i={d.i}>
      {d.reads && <Handle type="target" position={Position.Top} />}
      <i>{d.i + 1}</i><b>{d.title}</b><span style={{ color: COL_COLOR[d.makes] }}>{d.out}</span>
      <Handle type="source" position={Position.Bottom} />
    </div>
  );
}

function GEdge({ id, sourceX, sourceY, targetX, targetY, data }: EdgeProps) {
  const d = data as any, { cut } = useContext(Ctx);
  let [path, x, y] = getBezierPath({ sourceX, sourceY, targetX, targetY, sourcePosition: Position.Bottom, targetPosition: Position.Top });
  if (d.beside) [path, x, y] = [`M ${sourceX + NODE_W / 2} ${sourceY - NODE_H / 2} H ${targetX - NODE_W / 2}`, (sourceX + targetX) / 2, sourceY - NODE_H / 2];   // a MedicalNerModel and its converter
  else if (d.side) {                                                    // a model in a stack: out of its side, down beside the boxes, into the merger
    const bus = sourceX + d.side * (NODE_W / 2 + 7), from = sourceY - NODE_H / 2, turn = targetY - 14;
    [path, x, y] = [`M ${sourceX + (d.side * NODE_W) / 2} ${from} H ${bus} V ${turn} H ${targetX} V ${targetY}`, sourceX + d.side * (NODE_W / 2 - 10), from - 9];   // ✕ in its own box: two models can share the way down
  }
  return <>
    <BaseEdge id={id} path={path} style={{ stroke: COL_COLOR[d.type], strokeWidth: d.on ? 2.4 : d.type === "chunk" ? 1.8 : 1.2, opacity: d.on ? 1 : d.faded ? 0.12 : d.type === "chunk" ? 0.75 : 0.3 }} />
    {d.on && d.many && <EdgeLabelRenderer><button className="gcut nodrag nopan" style={{ transform: `translate(-50%, -50%) translate(${x}px, ${y}px)` }} title={`take ${d.col} out of the inputs`} onClick={() => cut(d.from, d.to)}>✕</button></EdgeLabelRenderer>}
  </>;
}
const nodeTypes = { s: GNode }, edgeTypes = { c: GEdge };
// the boxes have a fixed size: told to the graph, not measured (a list that changes while it measures would lose its lines)
const IN = { type: "target" as const, position: Position.Top, x: NODE_W / 2 - 4, y: -4, width: 8, height: 8 }, OUT = { type: "source" as const, position: Position.Bottom, x: NODE_W / 2 - 4, y: NODE_H - 4, width: 8, height: 8 };

function Graph({ stages, models, open, hover, onOpen, onConnect, onCut }: GraphProps) {
  const { cfg } = useApp(), rf = useReactFlow(), T = annotators(cfg), at = hover ?? open, size = useStore((x) => `${Math.round(x.width)}x${Math.round(x.height)}`);
  const all = useMemo(() => links(cfg, stages, models), [cfg, stages, models]);
  const pos = useMemo(() => graphLayout(cfg, stages, models), [cfg, stages, models]);
  const near = new Set(all.filter((l) => l.from === at || l.to === at).flatMap((l) => [l.from, l.to]));
  const nodes: Node[] = stages.map((s, i) => {
    const bad = stageProblems(cfg, stages, i, models), t = T[s.type];
    return { id: String(i), type: "s", position: pos[i], width: NODE_W, height: NODE_H, measured: { width: NODE_W, height: NODE_H }, handles: t?.reads ? [IN, OUT] : [OUT], draggable: false, selectable: false,
      data: { i, title: stageTitle(t, s), out: s.out, makes: t?.makes, reads: !!t?.reads, on: i === at, near: near.has(i), bad: bad.length > 0, lost: !bad.length && unread(cfg, stages, i), tip: bad.join("\n") || `${t?.title || s.type} → ${s.out}` } };
  });
  const edges: Edge[] = all.map((l) => ({ id: `${l.from}-${l.to}-${l.role}`, source: String(l.from), target: String(l.to), type: "c", selectable: false, 
    data: { ...l, beside: l.role === "tags" && pos[l.from].y === pos[l.to].y && pos[l.from].x < pos[l.to].x, side: !(stages[l.from].model || stages[l.from].type === "NerConverterInternal") || !l.many || pos[l.to].y <= pos[l.from].y || Math.abs(pos[l.to].x - pos[l.from].x) > 1.2 * NODE_W ? 0 : pos[l.to].x >= pos[l.from].x ? 1 : -1, on: l.from === at || l.to === at, faded: at != null } }));
  useEffect(() => { const t = setTimeout(() => rf.fitView({ padding: 0.04, maxZoom: 1.15, duration: 200 }), 40); return () => clearTimeout(t); }, [stages.length, rf, size]);
  return (
    <Ctx.Provider value={{ cut: onCut }}>
      <ReactFlow id="pipegraph" nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes} fitView fitViewOptions={{ padding: 0.04, maxZoom: 1.15 }} minZoom={0.2} maxZoom={2}
        nodesDraggable={false} elementsSelectable={false} deleteKeyCode={null} selectionKeyCode={null} multiSelectionKeyCode={null} zoomOnScroll={false} preventScrolling={false} zoomOnDoubleClick={false}
        onNodeClick={(_, n) => onOpen(Number(n.id))} onPaneClick={() => onOpen(null)} onConnect={(c) => onConnect(Number(c.source), Number(c.target))}>
        <Controls showInteractive={false} position="top-right" orientation="horizontal" />
      </ReactFlow>
    </Ctx.Provider>
  );
}

interface GraphProps { stages: PStage[]; models: Model[]; open: number | null; hover: number | null; onOpen: (i: number | null) => void; onConnect: (from: number, to: number) => void; onCut: (from: number, to: number) => void }
/** a Custom Pipeline as a graph: a box per stage, a line per input. Click a box to open the stage, drag from box to box to connect */
export function PipelineGraph(p: GraphProps) {
  return (
    <div className="pgraph">
      <div className="glegend">{[["document", "text"], ["token", "tokens"], ["embeddings", "word vectors"], ["chunk", "chunks"], ["named_entity", "tags"], ["deid", "de-identified"]].map(([k, l]) => <span key={k}><i style={{ background: COL_COLOR[k] }} />{l}</span>)}</div>
      <ReactFlowProvider><Graph {...p} /></ReactFlowProvider>
    </div>
  );
}
