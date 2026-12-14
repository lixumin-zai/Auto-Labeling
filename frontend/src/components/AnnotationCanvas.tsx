import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Crosshair,
  Eraser,
  Eye,
  EyeOff,
  Hand,
  Hexagon,
  Layers,
  Maximize2,
  MousePointer2,
  Paintbrush,
  Redo2,
  Spline,
  Tag,
  Undo2,
  Wand2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type { Point } from "../types/common";
import type { Element, GroundingTool, ImageRecord, SamPoint } from "../types/grounding";
import type {
  QuestionDetDocument,
  QuestionDetPageAnnotation,
  QuestionDetRegion,
  QuestionDetTool,
  QuestionDetViewMode,
} from "../types/questionDet";
import {
  CanvasLabelPlacer,
  drawShape,
  hitGroundingElement,
  hitQuestionRegion,
  pointsBounds,
} from "../utils/geometry";

type GroundingCanvasProps = {
  mode: "grounding";
  image: ImageRecord | null;
  tool: GroundingTool;
  onToolChange: (t: GroundingTool) => void;
  selectedId: string | null;
  highlightedIds: Set<string>;
  onSelectId: (id: string | null) => void;
  onAddPolygon: (points: Point[]) => void;
  onAddPoint: (point: Point) => void;
  onAddLine: (points: Point[]) => void;
  onAddStroke: (points: Point[], radius: number, operation: "add" | "subtract") => void;
  onUpdateElementPoints: (elementId: string, shapeIndex: number, points: Point[]) => void;
  onRunSam?: (points: SamPoint[], box: [number, number, number, number] | null) => Promise<void>;
  samAvailable?: boolean;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
};

type QuestionDetCanvasProps = {
  mode: "question-det";
  image: ImageRecord | null;
  document: QuestionDetDocument | null;
  page: QuestionDetPageAnnotation | null;
  tool: QuestionDetTool;
  onToolChange: (t: QuestionDetTool) => void;
  viewMode: QuestionDetViewMode;
  onViewModeChange: (m: QuestionDetViewMode) => void;
  selectedRegionId: string | null;
  onSelectRegionId: (id: string | null) => void;
  onAddRegionPolygon: (points: Point[]) => void;
  onUpdateRegionPoints: (regionId: string, points: Point[]) => void;
  highlightBboxNorm?: [number, number, number, number] | null;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
};

import type { AnnotationLink } from "./useAnnotationLink";

export type AnnotationCanvasProps = (GroundingCanvasProps | QuestionDetCanvasProps) & { link: AnnotationLink };

function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace("#", "");
  if (clean.length !== 6) return `rgba(15, 118, 110, ${alpha})`;
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

function categoryStrokeStyle(category: string): { dash: number[]; width: number; overrideColor?: string } {
  switch (category) {
    case "sub_question":
      return { dash: [6, 3], width: 2.0 };
    case "figure":
    case "table":
      return { dash: [4, 4], width: 2.0 };
    case "shared_stem":
    case "shared_figure":
    case "shared_table":
      return { dash: [3, 3], width: 2.2 };
    case "handwritten_answer":
      return { dash: [8, 4], width: 2.0, overrideColor: "#d97706" };
    case "example_question":
    case "printed_solution":
      return { dash: [], width: 2.4 };
    default:
      return { dash: [], width: 2.2 };
  }
}

export function AnnotationCanvas(props: AnnotationCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [imgLoaded, setImgLoaded] = useState(false);

  const [viewport, setViewport] = useState({ width: 800, height: 600 });
  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [showOverlay, setShowOverlay] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showGuides, setShowGuides] = useState(true);
  const [brushRadius, setBrushRadius] = useState(20);

  const { canvasHover, setCanvasHover: setHoveredId, cardTargets } = props.link;
  const hoveredId = cardTargets[0] ?? canvasHover;
  const [cursorImg, setCursorImg] = useState<Point | null>(null);
  const [draftPoints, setDraftPoints] = useState<Point[]>([]);
  const [strokeDraft, setStrokeDraft] = useState<Point[] | null>(null);
  const [spaceDown, setSpaceDown] = useState(false);

  // SAM interactive prompts (Grounding mode only)
  const [samPoints, setSamPoints] = useState<SamPoint[]>([]);
  const [samBox, setSamBox] = useState<[number, number, number, number] | null>(null);
  const [samDraggingStart, setSamDraggingStart] = useState<Point | null>(null);
  const [samBusy, setSamBusy] = useState(false);

  // Pan & vertex drag state
  const dragRef = useRef<
    | null
    | { kind: "pan"; startClientX: number; startClientY: number; startOffX: number; startOffY: number }
    | { kind: "vertex"; targetId: string; shapeIndex: number; vertexIndex: number }
  >(null);

  const image = props.image;

  // Observe container resize
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setViewport({
          width: Math.max(100, Math.round(entry.contentRect.width)),
          height: Math.max(100, Math.round(entry.contentRect.height)),
        });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fitImage = useCallback(
    (imgW: number, imgH: number) => {
      const pad = 44;
      const availW = Math.max(120, viewport.width - pad * 2);
      const availH = Math.max(120, viewport.height - pad * 2 - 24);
      const nextScale = Math.min(availW / imgW, availH / imgH, 2.5);
      setScale(nextScale);
      setOffset({
        x: (viewport.width - imgW * nextScale) / 2,
        y: (viewport.height - imgH * nextScale) / 2 + 12,
      });
    },
    [viewport.width, viewport.height],
  );

  // Load current image
  useEffect(() => {
    setDraftPoints([]);
    setStrokeDraft(null);
    setSamPoints([]);
    setSamBox(null);
    if (!image) {
      imgRef.current = null;
      setImgLoaded(false);
      return;
    }
    let cancelled = false;
    const el = new Image();
    el.crossOrigin = "anonymous";
    el.onload = () => {
      if (cancelled) return;
      imgRef.current = el;
      setImgLoaded(true);
    };
    el.onerror = () => {
      if (!cancelled) setImgLoaded(false);
    };
    el.src = image.src;
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [image?.id, image?.src]);

  useEffect(() => {
    if (image && imgLoaded) {
      fitImage(image.width, image.height);
    }
  }, [image?.id, image?.src, image?.width, image?.height, imgLoaded, fitImage]);

  // Screen <-> Image coordinate transforms
  const toScreen = useCallback(
    (pt: Point): Point => ({ x: pt.x * scale + offset.x, y: pt.y * scale + offset.y }),
    [scale, offset],
  );

  const toImage = useCallback(
    (clientX: number, clientY: number): Point => {
      const rect = canvasRef.current?.getBoundingClientRect();
      if (!rect) return { x: 0, y: 0 };
      const sx = clientX - rect.left;
      const sy = clientY - rect.top;
      return { x: (sx - offset.x) / scale, y: (sy - offset.y) / scale };
    },
    [scale, offset],
  );

  // Commit draft polygon or line
  const commitDraft = useCallback(() => {
    if (props.mode === "grounding") {
      if (props.tool === "polygon" && draftPoints.length >= 3) {
        props.onAddPolygon(draftPoints);
        setDraftPoints([]);
      } else if (props.tool === "line" && draftPoints.length >= 2) {
        props.onAddLine(draftPoints);
        setDraftPoints([]);
      }
    } else if (props.tool === "polygon" && draftPoints.length >= 3) {
      props.onAddRegionPolygon(draftPoints);
      setDraftPoints([]);
    }
  }, [props, draftPoints]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.code === "Space") {
        e.preventDefault();
        setSpaceDown(true);
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) props.onRedo();
        else props.onUndo();
        return;
      }
      if (e.key === "Escape") {
        setDraftPoints([]);
        setSamPoints([]);
        setSamBox(null);
        return;
      }
      if (e.key === "Enter" && draftPoints.length >= 2) {
        e.preventDefault();
        commitDraft();
        return;
      }
      if (e.key === "0" && image) {
        fitImage(image.width, image.height);
        return;
      }
      const k = e.key.toLowerCase();
      if (props.mode === "grounding") {
        if (k === "v") props.onToolChange("select");
        else if (k === "p") props.onToolChange("polygon");
        else if (k === "o") props.onToolChange("point");
        else if (k === "l") props.onToolChange("line");
        else if (k === "b") props.onToolChange("brush");
        else if (k === "e") props.onToolChange("erase");
        else if (k === "h") props.onToolChange("pan");
      } else {
        if (k === "v") props.onToolChange("select");
        else if (k === "p") props.onToolChange("polygon");
        else if (k === "h") props.onToolChange("pan");
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") setSpaceDown(false);
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [props, draftPoints, commitDraft, fitImage, image]);

  // Compute Macro boxes fallback for QuestionDet macro mode
  const macroBoxes = useMemo(() => {
    if (props.mode !== "question-det" || !props.page || !image) return [];
    const page = props.page;
    const fromDoc = (props.document?.macro_boxes ?? []).filter(
      (b) => b.page_index === page.page_index && (b.bbox_norm || b.polygon_norm),
    );
    if (fromDoc.length > 0) return fromDoc;
    // Synthesize clean macro envelopes from regions grouped by root_bind_id
    const groups = new Map<string, QuestionDetRegion[]>();
    for (const r of page.regions) {
      const root = r.root_bind_id || r.bind_id;
      if (!groups.has(root)) groups.set(root, []);
      groups.get(root)!.push(r);
    }
    return Array.from(groups.entries()).map(([root, regs]) => {
      const primary =
        regs.find((r) => ["question", "question_stem", "example_question", "shared_stem"].includes(r.category)) ??
        regs[0];
      const allPts = regs.flatMap((r) => r.polygon_norm);
      const xs = allPts.map(([x]) => x);
      const ys = allPts.map(([, y]) => y);
      return {
        box_id: `macro_${page.page_index}_${root}`,
        page_index: page.page_index,
        root_bind_id: root,
        q_label: primary.q_label,
        display_tag: primary.q_label,
        entity_kind: primary.category,
        color: primary.color,
        bbox_norm: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] as [number, number, number, number],
        is_cross_page: false,
        completeness: primary.completeness,
      };
    });
  }, [props, image]);

  // Main Render Loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(viewport.width * dpr);
    canvas.height = Math.round(viewport.height * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, viewport.width, viewport.height);

    if (!image || !imgRef.current || !imgLoaded) return;

    const imgX = offset.x;
    const imgY = offset.y;
    const imgW = image.width * scale;
    const imgH = image.height * scale;

    // Crisp image drop shadow + photo
    ctx.save();
    ctx.shadowColor = "rgba(15, 23, 42, 0.14)";
    ctx.shadowBlur = 18;
    ctx.shadowOffsetY = 4;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(imgX, imgY, imgW, imgH);
    ctx.restore();
    ctx.drawImage(imgRef.current, imgX, imgY, imgW, imgH);

    const labelPlacer = new CanvasLabelPlacer(viewport.width, viewport.height, 4);
    const pendingLabels: { text: string; color: string; anchorX: number; anchorY: number; active: boolean }[] = [];

    if (showOverlay && props.mode === "grounding") {
      const focusActive = Boolean(props.selectedId || hoveredId || props.highlightedIds.size > 0);
      const isFocused = (el: Element) => cardTargets.length
        ? cardTargets.includes(el.id)
        : !focusActive || el.id === props.selectedId || el.id === hoveredId || props.highlightedIds.has(el.id);

      for (const el of image.elements) {
        if (!el.visible) continue;
        const focused = isFocused(el);
        const selected = el.id === props.selectedId && !cardTargets.length;
        const emphasized = selected || (focused && cardTargets.length > 0);
        const fillAlpha = emphasized ? 0.34 : focused ? 0.24 : 0.04;
        const strokeAlpha = focused ? 0.95 : 0.18;

        const hasComposite = el.shapes.some((s) => s.operation === "subtract" || s.kind === "stroke");
        if (hasComposite) {
          const off = document.createElement("canvas");
          off.width = image.width;
          off.height = image.height;
          const octx = off.getContext("2d")!;
          el.shapes.forEach((s) => drawShape(octx, s, el.color));
          ctx.save();
          ctx.globalAlpha = fillAlpha * 1.4;
          ctx.drawImage(off, imgX, imgY, imgW, imgH);
          ctx.restore();
        }

        let labelAnchor: Point | null = null;
        for (const shape of el.shapes) {
          if (shape.kind === "polygon" && shape.points.length >= 3) {
            ctx.save();
            ctx.beginPath();
            shape.points.forEach((pt, idx) => {
              const sp = toScreen(pt);
              if (idx === 0) ctx.moveTo(sp.x, sp.y);
              else ctx.lineTo(sp.x, sp.y);
            });
            ctx.closePath();
            if (!hasComposite) {
              ctx.fillStyle = hexToRgba(el.color, fillAlpha);
              ctx.fill();
            }
            ctx.strokeStyle = hexToRgba(el.color, strokeAlpha);
            ctx.lineWidth = emphasized ? 2.6 : 1.8;
            if (shape.operation === "subtract") ctx.setLineDash([4, 3]);
            ctx.stroke();
            ctx.restore();
            if (!labelAnchor && shape.operation === "add") {
              const [bx1, by1] = pointsBounds(shape.points);
              labelAnchor = toScreen({ x: bx1, y: by1 });
            }
          } else if (shape.kind === "point" && shape.points[0]) {
            const sp = toScreen(shape.points[0]);
            ctx.save();
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 3.2;
            ctx.beginPath();
            ctx.arc(sp.x, sp.y, emphasized ? 9 : 7, 0, Math.PI * 2);
            ctx.stroke();
            ctx.fillStyle = hexToRgba(el.color, strokeAlpha);
            ctx.beginPath();
            ctx.arc(sp.x, sp.y, emphasized ? 6 : 4.5, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
            labelAnchor = { x: sp.x + 8, y: sp.y - 6 };
          } else if (shape.kind === "line" && shape.points.length >= 2) {
            ctx.save();
            ctx.beginPath();
            shape.points.forEach((pt, idx) => {
              const sp = toScreen(pt);
              if (idx === 0) ctx.moveTo(sp.x, sp.y);
              else ctx.lineTo(sp.x, sp.y);
            });
            ctx.strokeStyle = hexToRgba(el.color, strokeAlpha);
            ctx.lineWidth = emphasized ? 3.5 : 2.5;
            ctx.lineCap = "round";
            ctx.lineJoin = "round";
            ctx.stroke();
            for (const endPt of [shape.points[0], shape.points[shape.points.length - 1]]) {
              const ep = toScreen(endPt);
              ctx.fillStyle = el.color;
              ctx.beginPath();
              ctx.arc(ep.x, ep.y, 4, 0, Math.PI * 2);
              ctx.fill();
            }
            ctx.restore();
            labelAnchor = toScreen(shape.points[0]);
          }
        }

        // Draw editable vertices for selected element
        if (selected && props.tool === "select") {
          for (const shape of el.shapes) {
            if (shape.kind === "polygon" || shape.kind === "line" || shape.kind === "point") {
              for (const pt of shape.points) {
                const sp = toScreen(pt);
                ctx.fillStyle = "#ffffff";
                ctx.strokeStyle = el.color;
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.arc(sp.x, sp.y, 4.5, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();
              }
            }
          }
        }

        if (showLabels && labelAnchor && focused) {
          pendingLabels.push({
            text: el.name,
            color: el.color,
            anchorX: labelAnchor.x,
            anchorY: labelAnchor.y,
            active: emphasized || el.id === hoveredId || props.highlightedIds.has(el.id),
          });
        }
      }

      // Draw active SAM prompt box / points
      if (props.tool === "sam") {
        if (samBox) {
          const p1 = toScreen({ x: samBox[0], y: samBox[1] });
          const p2 = toScreen({ x: samBox[2], y: samBox[3] });
          ctx.save();
          ctx.strokeStyle = "#0f766e";
          ctx.lineWidth = 2;
          ctx.setLineDash([6, 4]);
          ctx.fillStyle = "rgba(15, 118, 110, 0.1)";
          ctx.fillRect(p1.x, p1.y, p2.x - p1.x, p2.y - p1.y);
          ctx.strokeRect(p1.x, p1.y, p2.x - p1.x, p2.y - p1.y);
          ctx.restore();
        }
        for (const sp of samPoints) {
          const pt = toScreen(sp);
          ctx.fillStyle = sp.label === 1 ? "#16a34a" : "#dc2626";
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 5.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
    }

    if (showOverlay && props.mode === "question-det" && props.page) {
      const page = props.page;

      // Optional subtle column split lines
      if (showGuides && page.column_splits_norm.length > 0) {
        ctx.save();
        ctx.strokeStyle = "rgba(37, 99, 235, 0.28)";
        ctx.lineWidth = 1.2;
        ctx.setLineDash([6, 6]);
        for (const split of page.column_splits_norm) {
          const sx = imgX + (split / 1000) * imgW;
          ctx.beginPath();
          ctx.moveTo(sx, imgY);
          ctx.lineTo(sx, imgY + imgH);
          ctx.stroke();
        }
        ctx.restore();
      }

      if (props.viewMode === "macro" && !cardTargets.length) {
        for (const mb of macroBoxes) {
          const b = mb.bbox_norm;
          if (!b) continue;
          const p1 = toScreen({ x: (b[0] * image.width) / 1000, y: (b[1] * image.height) / 1000 });
          const p2 = toScreen({ x: (b[2] * image.width) / 1000, y: (b[3] * image.height) / 1000 });
          ctx.save();
          ctx.fillStyle = hexToRgba(mb.color, 0.13);
          ctx.strokeStyle = mb.color;
          ctx.lineWidth = 2.6;
          drawRoundedRect(ctx, p1.x, p1.y, p2.x - p1.x, p2.y - p1.y, 4);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
          if (showLabels) {
            pendingLabels.push({
              text: mb.display_tag || mb.q_label,
              color: mb.color,
              anchorX: p1.x,
              anchorY: p1.y,
              active: false,
            });
          }
        }
      } else {
        const activeRegionId = props.selectedRegionId || hoveredId;
        const activeRegion = page.regions.find((r) => r.region_id === activeRegionId) ?? null;
        const relatedBindIds = new Set<string>();
        if (activeRegion && props.document) {
          relatedBindIds.add(activeRegion.bind_id);
          if (activeRegion.parent_bind_id) relatedBindIds.add(activeRegion.parent_bind_id);
          for (const rel of props.document.relations) {
            if (rel.source_bind_id === activeRegion.bind_id) relatedBindIds.add(rel.target_bind_id);
            if (rel.target_bind_id === activeRegion.bind_id) relatedBindIds.add(rel.source_bind_id);
          }
        }

        for (const reg of page.regions) {
          const pts = reg.polygon_norm.map(([nx, ny]) =>
            toScreen({ x: (nx * image.width) / 1000, y: (ny * image.height) / 1000 }),
          );
          if (pts.length < 3) continue;
          const selected = reg.region_id === props.selectedRegionId;
          const hovered = reg.region_id === hoveredId;
          const related = !activeRegionId || selected || hovered || relatedBindIds.has(reg.bind_id);
          const style = categoryStrokeStyle(reg.category);
          const strokeColor = style.overrideColor ?? reg.color;

          ctx.save();
          ctx.beginPath();
          pts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
          ctx.closePath();
          ctx.fillStyle = hexToRgba(strokeColor, selected || hovered ? 0.25 : related ? 0.14 : 0.04);
          ctx.fill();
          ctx.strokeStyle = hexToRgba(strokeColor, related ? 0.96 : 0.26);
          ctx.lineWidth = selected || hovered ? style.width + 1.0 : style.width;
          if (style.dash.length) ctx.setLineDash(style.dash);
          ctx.stroke();
          ctx.restore();

          if (selected && props.tool === "select") {
            for (const p of pts) {
              ctx.fillStyle = "#ffffff";
              ctx.strokeStyle = strokeColor;
              ctx.lineWidth = 2;
              ctx.beginPath();
              ctx.arc(p.x, p.y, 4.5, 0, Math.PI * 2);
              ctx.fill();
              ctx.stroke();
            }
          }

          if (showLabels && related) {
            const minX = Math.min(...pts.map((p) => p.x));
            const minY = Math.min(...pts.map((p) => p.y));
            const tag =
              reg.completeness && reg.completeness !== "complete"
                ? `${reg.q_label} !`
                : reg.q_label;
            pendingLabels.push({
              text: tag,
              color: strokeColor,
              anchorX: minX,
              anchorY: minY,
              active: selected || hovered,
            });
          }
        }

        // Draw curved relation arcs for active/hovered region on same page
        if (activeRegion && props.document) {
          const regionCenter = (r: QuestionDetRegion): Point => {
            const pts = r.polygon_norm.map(([nx, ny]) =>
              toScreen({ x: (nx * image.width) / 1000, y: (ny * image.height) / 1000 }),
            );
            const cx = pts.reduce((s, p) => s + p.x, 0) / Math.max(1, pts.length);
            const cy = pts.reduce((s, p) => s + p.y, 0) / Math.max(1, pts.length);
            return { x: cx, y: cy };
          };
          const byBind = new Map<string, QuestionDetRegion>();
          for (const r of page.regions) {
            if (!byBind.has(r.bind_id)) byBind.set(r.bind_id, r);
          }
          for (const rel of props.document.relations) {
            if (rel.source_bind_id !== activeRegion.bind_id && rel.target_bind_id !== activeRegion.bind_id) {
              continue;
            }
            const src = byBind.get(rel.source_bind_id);
            const dst = byBind.get(rel.target_bind_id);
            if (!src || !dst || src.region_id === dst.region_id) continue;
            const p1 = regionCenter(src);
            const p2 = regionCenter(dst);
            const mx = (p1.x + p2.x) / 2 + (p2.y - p1.y) * 0.14;
            const my = (p1.y + p2.y) / 2 - (p2.x - p1.x) * 0.14;
            ctx.save();
            ctx.strokeStyle = "#2563eb";
            ctx.lineWidth = 1.8;
            ctx.setLineDash([5, 3]);
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.quadraticCurveTo(mx, my, p2.x, p2.y);
            ctx.stroke();
            ctx.fillStyle = "#2563eb";
            ctx.beginPath();
            ctx.arc(p2.x, p2.y, 3.8, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }
        }
      }

      // Highlight pixel-audit diagnostic bbox if selected
      if (props.highlightBboxNorm) {
        const [x1, y1, x2, y2] = props.highlightBboxNorm;
        const p1 = toScreen({ x: (x1 * image.width) / 1000, y: (y1 * image.height) / 1000 });
        const p2 = toScreen({ x: (x2 * image.width) / 1000, y: (y2 * image.height) / 1000 });
        ctx.save();
        ctx.strokeStyle = "#dc2626";
        ctx.fillStyle = "rgba(220, 38, 38, 0.14)";
        ctx.lineWidth = 2.6;
        ctx.setLineDash([7, 4]);
        ctx.fillRect(p1.x, p1.y, p2.x - p1.x, p2.y - p1.y);
        ctx.strokeRect(p1.x, p1.y, p2.x - p1.x, p2.y - p1.y);
        ctx.restore();
      }
    }

    // Render 2D collision-avoiding pill labels (active labels prioritized first)
    if (showLabels && pendingLabels.length > 0) {
      ctx.save();
      ctx.font = "600 11.5px 'Plus Jakarta Sans', 'Noto Sans SC', sans-serif";
      const ordered = [...pendingLabels].sort((a, b) => Number(b.active) - Number(a.active));
      for (const lbl of ordered) {
        const text = lbl.text.length > 22 ? lbl.text.slice(0, 21) + "…" : lbl.text;
        const tw = ctx.measureText(text).width;
        const pw = Math.ceil(tw + 12);
        const ph = 20;
        const placed = labelPlacer.place(lbl.anchorX, lbl.anchorY, pw, ph);
        if (placed.moved) {
          ctx.strokeStyle = hexToRgba(lbl.color, 0.72);
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(placed.anchorX, placed.anchorY);
          ctx.lineTo(placed.x + placed.w * 0.5, placed.y + placed.h * 0.5);
          ctx.stroke();
        }
        ctx.fillStyle = lbl.active ? lbl.color : "rgba(255, 255, 255, 0.94)";
        ctx.strokeStyle = lbl.color;
        ctx.lineWidth = lbl.active ? 1.5 : 1.1;
        drawRoundedRect(ctx, placed.x, placed.y, placed.w, placed.h, 5);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = lbl.active ? "#ffffff" : "#0f172a";
        ctx.textBaseline = "middle";
        ctx.fillText(text, placed.x + 6, placed.y + ph / 2);
      }
      ctx.restore();
    }

    // Draw draft polygon / line in progress
    if (draftPoints.length > 0) {
      ctx.save();
      ctx.strokeStyle = props.mode === "question-det" ? "#2563eb" : "#0f766e";
      ctx.fillStyle = props.mode === "question-det" ? "rgba(37,99,235,0.14)" : "rgba(15,118,110,0.14)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      draftPoints.forEach((pt, idx) => {
        const sp = toScreen(pt);
        if (idx === 0) ctx.moveTo(sp.x, sp.y);
        else ctx.lineTo(sp.x, sp.y);
      });
      if (cursorImg) {
        const cp = toScreen(cursorImg);
        ctx.lineTo(cp.x, cp.y);
      }
      if (props.tool === "polygon" && draftPoints.length >= 2) {
        ctx.fill();
      }
      ctx.stroke();
      for (let i = 0; i < draftPoints.length; i++) {
        const sp = toScreen(draftPoints[i]);
        ctx.fillStyle = i === 0 ? "#f59e0b" : "#ffffff";
        ctx.strokeStyle = props.mode === "question-det" ? "#2563eb" : "#0f766e";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, i === 0 ? 5.5 : 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();
    }

    // Draw live brush/eraser stroke & cursor ring
    if (props.mode === "grounding" && (props.tool === "brush" || props.tool === "erase")) {
      if (strokeDraft && strokeDraft.length > 0) {
        ctx.save();
        ctx.strokeStyle = props.tool === "erase" ? "rgba(220,38,38,0.6)" : "rgba(15,118,110,0.55)";
        ctx.lineWidth = brushRadius * 2 * scale;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.beginPath();
        strokeDraft.forEach((pt, i) => {
          const sp = toScreen(pt);
          if (i === 0) ctx.moveTo(sp.x, sp.y);
          else ctx.lineTo(sp.x, sp.y);
        });
        ctx.stroke();
        ctx.restore();
      }
      if (cursorImg) {
        const sp = toScreen(cursorImg);
        ctx.save();
        ctx.strokeStyle = props.tool === "erase" ? "#dc2626" : "#0f766e";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, brushRadius * scale, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
    }
  }, [
    viewport,
    image,
    imgLoaded,
    scale,
    offset,
    showOverlay,
    showLabels,
    showGuides,
    props,
    hoveredId,
    draftPoints,
    strokeDraft,
    cursorImg,
    brushRadius,
    samBox,
    samPoints,
    macroBoxes,
    toScreen,
  ]);

  // Pointer handlers
  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    const nextScale = Math.max(0.15, Math.min(8, scale * factor));
    const ratio = nextScale / scale;
    setScale(nextScale);
    setOffset({
      x: sx - (sx - offset.x) * ratio,
      y: sy - (sy - offset.y) * ratio,
    });
  };

  const clampImgPoint = (pt: Point): Point =>
    image
      ? { x: Math.max(0, Math.min(image.width, pt.x)), y: Math.max(0, Math.min(image.height, pt.y)) }
      : pt;

  const findHitVertex = (imgPt: Point): { targetId: string; shapeIndex: number; vertexIndex: number } | null => {
    const tol = 10 / scale;
    if (props.mode === "grounding" && props.selectedId && image) {
      const el = image.elements.find((e) => e.id === props.selectedId);
      if (!el) return null;
      for (let si = 0; si < el.shapes.length; si++) {
        const s = el.shapes[si];
        if (s.kind === "stroke") continue;
        for (let vi = 0; vi < s.points.length; vi++) {
          if (Math.hypot(s.points[vi].x - imgPt.x, s.points[vi].y - imgPt.y) <= tol) {
            return { targetId: el.id, shapeIndex: si, vertexIndex: vi };
          }
        }
      }
    } else if (props.mode === "question-det" && props.selectedRegionId && props.page && image) {
      const reg = props.page.regions.find((r) => r.region_id === props.selectedRegionId);
      if (!reg) return null;
      for (let vi = 0; vi < reg.polygon_norm.length; vi++) {
        const vx = (reg.polygon_norm[vi][0] * image.width) / 1000;
        const vy = (reg.polygon_norm[vi][1] * image.height) / 1000;
        if (Math.hypot(vx - imgPt.x, vy - imgPt.y) <= tol) {
          return { targetId: reg.region_id, shapeIndex: 0, vertexIndex: vi };
        }
      }
    }
    return null;
  };

  const handlePointerDown = (e: React.PointerEvent) => {
    if (!image) return;
    if (e.button === 1 || spaceDown || props.tool === "pan") {
      dragRef.current = {
        kind: "pan",
        startClientX: e.clientX,
        startClientY: e.clientY,
        startOffX: offset.x,
        startOffY: offset.y,
      };
      (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
      return;
    }

    const pt = clampImgPoint(toImage(e.clientX, e.clientY));

    if (props.mode === "grounding") {
      if (props.tool === "select") {
        const hitV = findHitVertex(pt);
        if (hitV) {
          dragRef.current = { kind: "vertex", ...hitV };
          (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
          return;
        }
        const hitId = hitGroundingElement(image, pt, 14 / scale);
        props.onSelectId(hitId);
        return;
      }
      if (props.tool === "point") {
        props.onAddPoint(pt);
        return;
      }
      if (props.tool === "polygon" || props.tool === "line") {
        if (props.tool === "polygon" && draftPoints.length >= 3) {
          const first = toScreen(draftPoints[0]);
          const cur = toScreen(pt);
          if (Math.hypot(first.x - cur.x, first.y - cur.y) <= 12) {
            props.onAddPolygon(draftPoints);
            setDraftPoints([]);
            return;
          }
        }
        setDraftPoints((prev) => [...prev, pt]);
        return;
      }
      if (props.tool === "brush" || props.tool === "erase") {
        setStrokeDraft([pt]);
        (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
        return;
      }
      if (props.tool === "sam") {
        if (e.shiftKey) {
          setSamPoints((prev) => [...prev, { x: pt.x, y: pt.y, label: e.button === 2 ? 0 : 1 }]);
        } else {
          setSamDraggingStart(pt);
          setSamBox([pt.x, pt.y, pt.x + 1, pt.y + 1]);
          (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
        }
        return;
      }
    } else {
      if (props.tool === "select") {
        const hitV = findHitVertex(pt);
        if (hitV) {
          dragRef.current = { kind: "vertex", ...hitV };
          (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
          return;
        }
        if (props.page) {
          const hitId = hitQuestionRegion(props.page.regions, pt, image.width, image.height);
          props.onSelectRegionId(hitId);
        }
        return;
      }
      if (props.tool === "polygon") {
        if (draftPoints.length >= 3) {
          const first = toScreen(draftPoints[0]);
          const cur = toScreen(pt);
          if (Math.hypot(first.x - cur.x, first.y - cur.y) <= 12) {
            props.onAddRegionPolygon(draftPoints);
            setDraftPoints([]);
            return;
          }
        }
        setDraftPoints((prev) => [...prev, pt]);
      }
    }
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!image) return;
    const rawPt = toImage(e.clientX, e.clientY);
    const pt = clampImgPoint(rawPt);
    setCursorImg(pt);

    if (dragRef.current?.kind === "pan") {
      setOffset({
        x: dragRef.current.startOffX + (e.clientX - dragRef.current.startClientX),
        y: dragRef.current.startOffY + (e.clientY - dragRef.current.startClientY),
      });
      return;
    }

    if (dragRef.current?.kind === "vertex") {
      const { targetId, shapeIndex, vertexIndex } = dragRef.current;
      if (props.mode === "grounding") {
        const el = image.elements.find((x) => x.id === targetId);
        const shape = el?.shapes[shapeIndex];
        if (shape) {
          const nextPts = shape.points.map((p, idx) => (idx === vertexIndex ? pt : p));
          props.onUpdateElementPoints(targetId, shapeIndex, nextPts);
        }
      } else if (props.page) {
        const reg = props.page.regions.find((r) => r.region_id === targetId);
        if (reg) {
          const nextPts = reg.polygon_norm.map(([nx, ny], idx) =>
            idx === vertexIndex ? pt : { x: (nx * image.width) / 1000, y: (ny * image.height) / 1000 },
          );
          props.onUpdateRegionPoints(targetId, nextPts);
        }
      }
      return;
    }

    if (strokeDraft) {
      setStrokeDraft((prev) => (prev ? [...prev, pt] : [pt]));
      return;
    }

    if (samDraggingStart) {
      setSamBox([
        Math.min(samDraggingStart.x, pt.x),
        Math.min(samDraggingStart.y, pt.y),
        Math.max(samDraggingStart.x, pt.x),
        Math.max(samDraggingStart.y, pt.y),
      ]);
      return;
    }

    // Hover focus hit-test
    if (props.tool === "select") {
      if (props.mode === "grounding") {
        setHoveredId(hitGroundingElement(image, pt, 14 / scale));
      } else if (props.page && props.viewMode === "fine") {
        setHoveredId(hitQuestionRegion(props.page.regions, pt, image.width, image.height));
      } else {
        setHoveredId(null);
      }
    }
  };

  const handlePointerUp = () => {
    if (dragRef.current) {
      dragRef.current = null;
      return;
    }
    if (strokeDraft && props.mode === "grounding") {
      const op = props.tool === "erase" ? "subtract" : "add";
      props.onAddStroke(strokeDraft, brushRadius, op);
      setStrokeDraft(null);
      return;
    }
    if (samDraggingStart) {
      setSamDraggingStart(null);
    }
  };

  const handleDoubleClick = () => {
    if (draftPoints.length >= 2) commitDraft();
  };

  const runSamNow = async () => {
    if (props.mode !== "grounding" || !props.onRunSam) return;
    if (!samBox && samPoints.length === 0) return;
    setSamBusy(true);
    try {
      await props.onRunSam(samPoints, samBox);
      setSamPoints([]);
      setSamBox(null);
    } finally {
      setSamBusy(false);
    }
  };

  const cursorStyle =
    spaceDown || props.tool === "pan"
      ? "grab"
      : props.tool === "select"
        ? "default"
        : "crosshair";

  return (
    <div ref={containerRef} className="stage-container">
      {/* Single Clean Floating Toolbar (Layer 2) */}
      <div className="floating-toolbar" role="toolbar" aria-label="画布工具栏">
        {props.mode === "grounding" ? (
          <>
            {(
              [
                ["select", "选择", MousePointer2],
                ["polygon", "多边形", Hexagon],
                ["point", "点", Crosshair],
                ["line", "线", Spline],
                ["brush", "画笔", Paintbrush],
                ["erase", "擦除", Eraser],
                ...(props.samAvailable ? ([["sam", "SAM2", Wand2]] as const) : []),
                ["pan", "平移", Hand],
              ] as const
            ).map(([key, label, Icon]) => (
              <button
                key={key}
                title={label}
                aria-label={label}
                type="button"
                className={`tool-btn ${props.tool === key ? "active" : ""}`}
                onClick={() => {
                  setDraftPoints([]);
                  props.onToolChange(key as GroundingTool);
                }}
              >
                <Icon size={14} />
                <span>{label}</span>
              </button>
            ))}
            {(props.tool === "brush" || props.tool === "erase") && (
              <>
                <div className="tool-sep" />
                <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 11.5, padding: "0 6px" }}>
                  <span>半径</span>
                  <input
                    type="range"
                    min={6}
                    max={64}
                    value={brushRadius}
                    onChange={(e) => setBrushRadius(Number(e.target.value))}
                    style={{ width: 64 }}
                  />
                  <span className="mono">{brushRadius}</span>
                </label>
              </>
            )}
          </>
        ) : (
          <>
            {(
              [
                ["select", "选择 / 调点", MousePointer2],
                ["polygon", "框题多边形", Hexagon],
                ["pan", "平移", Hand],
              ] as const
            ).map(([key, label, Icon]) => (
              <button
                key={key}
                title={label}
                aria-label={label}
                type="button"
                className={`tool-btn ${props.tool === key ? "active" : ""}`}
                onClick={() => {
                  setDraftPoints([]);
                  props.onToolChange(key as QuestionDetTool);
                }}
              >
                <Icon size={14} />
                <span>{label}</span>
              </button>
            ))}

            <div className="tool-sep" />

            <div className="mode-pill-group" title="切换细粒度多边形与大题宏框视图">
              <button
                type="button"
                className={`mode-pill-btn ${props.viewMode === "fine" ? "active" : ""}`}
                onClick={() => props.onViewModeChange("fine")}
              >
                细粒度
              </button>
              <button
                type="button"
                className={`mode-pill-btn ${props.viewMode === "macro" ? "active" : ""}`}
                onClick={() => props.onViewModeChange("macro")}
              >
                宏框
              </button>
            </div>
          </>
        )}

        <div className="tool-sep" />

        <button
          type="button"
          className="tool-btn"
          onClick={props.onUndo}
          disabled={!props.canUndo}
          title="撤销 (⌘Z)"
        >
          <Undo2 size={14} />
        </button>
        <button
          type="button"
          className="tool-btn"
          onClick={props.onRedo}
          disabled={!props.canRedo}
          title="重做 (⌘⇧Z)"
        >
          <Redo2 size={14} />
        </button>

        <div className="tool-sep" />

        <button
          type="button"
          className={`tool-btn ${showOverlay ? "" : "active"}`}
          onClick={() => setShowOverlay((v) => !v)}
          title={showOverlay ? "隐藏标注叠加层" : "显示标注叠加层"}
        >
          {showOverlay ? <Eye size={14} /> : <EyeOff size={14} />}
        </button>
        <button
          type="button"
          className={`tool-btn ${showLabels ? "" : "active"}`}
          onClick={() => setShowLabels((v) => !v)}
          title={showLabels ? "隐藏标签" : "显示标签"}
        >
          <Tag size={14} />
        </button>
        {props.mode === "question-det" && (
          <button
            type="button"
            className={`tool-btn ${showGuides ? "" : "active"}`}
            onClick={() => setShowGuides((v) => !v)}
            title="显示/隐藏分栏辅助线"
          >
            <Layers size={14} />
          </button>
        )}
      </div>

      {/* Main Canvas */}
      <canvas
        ref={canvasRef}
        className="stage-canvas"
        style={{ cursor: cursorStyle }}
        onWheel={handleWheel}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerLeave={() => setHoveredId(null)}
        onPointerUp={handlePointerUp}
        onDoubleClick={handleDoubleClick}
      />

      {!image && (
        <div className="stage-empty-overlay">
          <div style={{ fontSize: 15, fontWeight: 600, color: "var(--text-secondary)" }}>
            {props.mode === "question-det" ? "当前套卷暂无页面" : "当前项目暂无图像"}
          </div>
          <div style={{ fontSize: 12.5 }}>
            {props.mode === "question-det"
              ? "请在左侧上传试卷多页图片、导入 PDF，或加载内置 25 场景模拟套卷"
              : "请在左侧上传单张、多张或整目录图片开始标注"}
          </div>
        </div>
      )}

      {/* SAM interactive prompt action bar */}
      {props.mode === "grounding" && props.tool === "sam" && (
        <div className="sam-prompt-bar">
          <span>框选目标区域（或 Shift+点击添加提示点）</span>
          <button
            type="button"
            className="btn btn-sm btn-primary"
            disabled={samBusy || (!samBox && samPoints.length === 0)}
            onClick={runSamNow}
          >
            {samBusy ? "分割中…" : "执行 SAM2 分割"}
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              setSamPoints([]);
              setSamBox(null);
            }}
          >
            清除
          </button>
        </div>
      )}

      {/* Subtle Bottom-Left Status Chip */}
      {image && (
        <div className="canvas-status-chip mono">
          <span>
            {image.width} × {image.height}
          </span>
          {cursorImg && (
            <span>
              ({Math.round(cursorImg.x)}, {Math.round(cursorImg.y)})
            </span>
          )}
          {draftPoints.length > 0 && (
            <span style={{ color: "var(--accent)", fontFamily: "var(--font-sans)", fontWeight: 600 }}>
              已点 {draftPoints.length} 个顶点 · 双击或回车闭合 · Esc 取消
            </span>
          )}
        </div>
      )}

      {/* Bottom-Right Zoom Controls */}
      {image && (
        <div className="canvas-zoom-chip">
          <button
            type="button"
            className="btn btn-icon-sm btn-ghost"
            onClick={() => setScale((s) => Math.max(0.15, s * 0.85))}
            title="缩小"
          >
            <ZoomOut size={13} />
          </button>
          <span className="mono" style={{ padding: "0 6px", fontSize: 11.5 }}>
            {Math.round(scale * 100)}%
          </span>
          <button
            type="button"
            className="btn btn-icon-sm btn-ghost"
            onClick={() => setScale((s) => Math.min(8, s * 1.18))}
            title="放大"
          >
            <ZoomIn size={13} />
          </button>
          <button
            type="button"
            className="btn btn-icon-sm btn-ghost"
            onClick={() => fitImage(image.width, image.height)}
            title="适配画布 (0)"
          >
            <Maximize2 size={13} />
          </button>
        </div>
      )}
    </div>
  );
}
