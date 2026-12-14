import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import {
  Crosshair,
  Hand,
  MousePointer2,
  Scan,
  Sparkles,
  Spline,
} from "lucide-react";
import { drawShape, hitElement, makeMask } from "./model";
import type {
  Element,
  ImageRecord,
  LineKind,
  Point,
  Shape,
  Tool,
} from "./model";

export type CanvasHandle = {
  finish: () => void;
  cancel: () => void;
  removeLast: () => boolean;
  resetPan: () => void;
};
export type SamPoint = Point & { label: 0 | 1 };
type Props = {
  image: ImageRecord;
  questionMode?: boolean;
  selectedId: string | null;
  tool: Tool;
  lineKind: LineKind;
  zoom: number;
  opacity: number;
  showMasks: boolean;
  brushSize: number;
  onSelect: (id: string | null) => void;
  onShape: (shape: Shape) => void;
  onEdit: (id: string, shapes: Shape[]) => void;
  onZoom: (value: number) => void;
  onCursor: (point: Point | null) => void;
  samMode: "point" | "box" | null;
  samPoints: SamPoint[];
  onSamPoints: (points: SamPoint[]) => void;
  samBox: [number, number, number, number] | null;
  onSamBox: (box: [number, number, number, number]) => void;
};

export const AnnotationCanvas = forwardRef<CanvasHandle, Props>(
  function AnnotationCanvas(props, ref) {
    const {
      image,
      questionMode,
      selectedId,
      tool,
      lineKind,
      zoom,
      opacity,
      showMasks,
      brushSize,
      onSelect,
      onShape,
      onEdit,
      onZoom,
      onCursor,
      samMode,
      samPoints,
      onSamPoints,
      samBox,
      onSamBox,
    } = props;
    const viewport = useRef<HTMLDivElement>(null);
    const stage = useRef<HTMLDivElement>(null);
    const overlay = useRef<HTMLCanvasElement>(null);
    const [size, setSize] = useState({ width: 800, height: 650 });
    const [draft, setDraft] = useState<Point[]>([]);
    const [hover, setHover] = useState<Point | null>(null);
    const [stroke, setStroke] = useState<Shape | null>(null);
    const [editPreview, setEditPreview] = useState<{
      id: string;
      shapes: Shape[];
    } | null>(null);
    const [pan, setPan] = useState({ x: 0, y: 0 });
    const [spaceDown, setSpaceDown] = useState(false);
    const spaceHeld = useRef(false);
    const [isDragging, setIsDragging] = useState(false);
    const [boxPreview, setBoxPreview] = useState<
      [number, number, number, number] | null
    >(null);
    const drag = useRef<
      | {
          type: "pan";
          start: Point;
          origin: Point;
          moved: boolean;
          clickSelection?: { id: string | null };
        }
      | { type: "stroke"; shape: Shape }
      | {
          type: "vertex";
          shapeIndex: number;
          pointIndex: number;
          element: Element;
          shapes: Shape[];
        }
      | { type: "box"; start: Point }
      | null
    >(null);
    const fit = Math.min(
      (size.width - 72) / image.width,
      (size.height - 96) / image.height,
    );
    const scale = Math.max(0.02, fit) * zoom;
    const selected = image.elements.find((e) => e.id === selectedId);

    useEffect(() => {
      const el = viewport.current;
      if (!el) return;
      const observer = new ResizeObserver((entries) => {
        const { width, height } = entries[0].contentRect;
        setSize({ width, height });
      });
      observer.observe(el);
      return () => observer.disconnect();
    }, []);

    useEffect(() => {
      setDraft([]);
      setPan({ x: 0, y: 0 });
      setHover(null);
      setStroke(null);
      setEditPreview(null);
      setIsDragging(false);
      drag.current = null;
    }, [image.id]);

    useEffect(() => {
      if (tool !== "polygon" && tool !== "line") setDraft([]);
    }, [tool, lineKind]);

    useEffect(() => {
      const down = (e: KeyboardEvent) => {
        if (
          (e.target as HTMLElement).closest(
            "input,textarea,select,[contenteditable],[role=dialog]",
          )
        )
          return;
        if (e.code === "Space") {
          e.preventDefault();
          spaceHeld.current = true;
          setSpaceDown(true);
        }
      };
      const up = (e: KeyboardEvent) => {
        if (e.code === "Space") {
          spaceHeld.current = false;
          setSpaceDown(false);
        }
      };
      const blur = () => {
        spaceHeld.current = false;
        setSpaceDown(false);
        setIsDragging(false);
        drag.current = null;
        setStroke(null);
        setEditPreview(null);
        setBoxPreview(null);
      };
      window.addEventListener("keydown", down);
      window.addEventListener("keyup", up);
      window.addEventListener("blur", blur);
      return () => {
        window.removeEventListener("keydown", down);
        window.removeEventListener("keyup", up);
        window.removeEventListener("blur", blur);
      };
    }, []);

    const finish = () => {
      if (tool === "polygon" && draft.length >= 3) {
        onShape({ kind: "polygon", operation: "add", points: draft });
        setDraft([]);
      } else if (tool === "line" && draft.length >= 2) {
        onShape({
          kind: "line",
          operation: "add",
          lineKind,
          points: draft,
        });
        setDraft([]);
      }
    };

    useImperativeHandle(ref, () => ({
      finish,
      cancel: () => {
        setDraft([]);
        setStroke(null);
        setEditPreview(null);
        setIsDragging(false);
        drag.current = null;
      },
      removeLast: () => {
        if (!draft.length) return false;
        setDraft((d) => d.slice(0, -1));
        return true;
      },
      resetPan: () => setPan({ x: 0, y: 0 }),
    }));

    useEffect(() => {
      const canvas = overlay.current;
      if (!canvas) return;
      canvas.width = image.width;
      canvas.height = image.height;
      const ctx = canvas.getContext("2d")!;
      ctx.clearRect(0, 0, image.width, image.height);
      if (!showMasks) return;
      image.elements.forEach((element) => {
        if (!element.visible) return;
        const shapes =
          editPreview?.id === element.id ? editPreview.shapes : element.shapes;
        if (!shapes.some((s) => s.kind === "polygon" || s.kind === "stroke")) {
          return;
        }
        const temp = makeMask(
          { ...element, shapes },
          image.width,
          image.height,
        );
        const tc = temp.getContext("2d")!;
        if (stroke && selectedId === element.id) drawShape(tc, stroke);
        tc.globalCompositeOperation = "source-in";
        tc.fillStyle = element.color;
        tc.fillRect(0, 0, image.width, image.height);
        ctx.globalAlpha = element.id === selectedId ? opacity : opacity * 0.7;
        ctx.drawImage(temp, 0, 0);
      });
    }, [image, opacity, showMasks, selectedId, stroke, editPreview]);

    function getPoint(e: { clientX: number; clientY: number }): Point {
      const rect = stage.current!.getBoundingClientRect();
      return {
        x: Math.max(0, Math.min(image.width, (e.clientX - rect.left) / scale)),
        y: Math.max(0, Math.min(image.height, (e.clientY - rect.top) / scale)),
      };
    }

    function beginPan(e: ReactPointerEvent<HTMLDivElement>) {
      drag.current = {
        type: "pan",
        start: { x: e.clientX, y: e.clientY },
        origin: pan,
        moved: false,
      };
      setIsDragging(true);
      e.currentTarget.setPointerCapture(e.pointerId);
      e.preventDefault();
    }

    function pointerDownCapture(e: ReactPointerEvent<HTMLDivElement>) {
      if (
        e.button === 1 ||
        (e.button === 0 && (spaceHeld.current || (!samMode && tool === "pan")))
      ) {
        beginPan(e);
        e.stopPropagation();
      }
    }

    function pointerDown(e: ReactPointerEvent<HTMLDivElement>) {
      if (e.button !== 0 && e.button !== 2 && e.button !== 1) return;
      const point = getPoint(e);
      const insideImage = !!(e.target as HTMLElement).closest(".image-stage");
      if (
        tool === "select" &&
        !samMode &&
        e.button === 0 &&
        !e.shiftKey &&
        !e.altKey
      ) {
        const labelId = (e.target as HTMLElement)
          .closest(".mask-label")
          ?.getAttribute("data-element-id");
        drag.current = {
          type: "pan",
          start: { x: e.clientX, y: e.clientY },
          origin: pan,
          moved: false,
          clickSelection: {
            id:
              labelId ??
              (insideImage ? hitElement(image, point, 14 / scale) : null),
          },
        };
        e.currentTarget.setPointerCapture(e.pointerId);
        e.preventDefault();
        return;
      }
      if (!insideImage) return;
      if (samMode === "point") {
        onSamPoints([
          ...samPoints,
          { ...point, label: e.button === 2 || e.altKey ? 0 : 1 },
        ]);
        return;
      }
      if (samMode === "box") {
        drag.current = { type: "box", start: point };
        setBoxPreview([point.x, point.y, point.x, point.y]);
        e.currentTarget.setPointerCapture(e.pointerId);
        return;
      }
      if (e.button !== 0) return;

      if (tool === "point") {
        onShape({ kind: "point", operation: "add", points: [point] });
        return;
      }

      if (tool === "line") {
        if (lineKind === "segment" || lineKind === "line") {
          if (draft.length === 1) {
            onShape({
              kind: "line",
              operation: "add",
              lineKind,
              points: [draft[0], point],
            });
            setDraft([]);
          } else {
            setDraft([point]);
          }
        } else {
          setDraft((d) => [...d, point]);
        }
        return;
      }

      if (tool === "polygon") {
        if (
          draft.length >= 3 &&
          Math.hypot(point.x - draft[0].x, point.y - draft[0].y) < 12 / scale
        )
          finish();
        else setDraft((d) => [...d, point]);
        return;
      }

      if ((tool === "brush" || tool === "erase") && selected) {
        const next: Shape = {
          kind: "stroke",
          points: [point],
          operation: tool === "erase" ? "subtract" : "add",
          radius: brushSize / 2,
        };
        drag.current = { type: "stroke", shape: next };
        setStroke(next);
        e.currentTarget.setPointerCapture(e.pointerId);
        return;
      }

      if (tool === "select") {
        if (e.shiftKey && selected) {
          const shapes = structuredClone(selected.shapes);
          let nearest: {
            shape: number;
            edge: number;
            point: Point;
            distance: number;
          } | null = null;
          shapes.forEach((shape, shapeIndex) => {
            if (shape.kind !== "polygon" && shape.kind !== "line") return;
            const limit =
              shape.kind === "polygon"
                ? shape.points.length
                : shape.points.length - 1;
            for (let edge = 0; edge < limit; edge++) {
              const a = shape.points[edge];
              const b = shape.points[(edge + 1) % shape.points.length];
              const dx = b.x - a.x,
                dy = b.y - a.y;
              const t = Math.max(
                0,
                Math.min(
                  1,
                  ((point.x - a.x) * dx + (point.y - a.y) * dy) /
                    (dx * dx + dy * dy || 1),
                ),
              );
              const projected = { x: a.x + t * dx, y: a.y + t * dy };
              const distance = Math.hypot(
                projected.x - point.x,
                projected.y - point.y,
              );
              if (!nearest || distance < nearest.distance)
                nearest = {
                  shape: shapeIndex,
                  edge,
                  point: projected,
                  distance,
                };
            }
          });
          const target = nearest as {
            shape: number;
            edge: number;
            point: Point;
            distance: number;
          } | null;
          if (target) {
            shapes[target.shape].points.splice(
              target.edge + 1,
              0,
              target.point,
            );
            onEdit(selected.id, shapes);
          }
        } else onSelect(hitElement(image, point, 14 / scale));
      }
    }

    function pointerMove(e: ReactPointerEvent<HTMLDivElement>) {
      const point = getPoint(e);
      setHover(point);
      onCursor(point);
      const action = drag.current;
      if (!action) return;
      if (action.type === "pan") {
        const dx = e.clientX - action.start.x;
        const dy = e.clientY - action.start.y;
        if (!action.moved && Math.hypot(dx, dy) < 3) return;
        action.moved = true;
        setIsDragging(true);
        setPan({
          x: action.origin.x + dx,
          y: action.origin.y + dy,
        });
      }
      if (action.type === "stroke") {
        action.shape = {
          ...action.shape,
          points: [...action.shape.points, point],
        };
        setStroke(action.shape);
      }
      if (action.type === "box")
        setBoxPreview([
          Math.min(point.x, action.start.x),
          Math.min(point.y, action.start.y),
          Math.max(point.x, action.start.x),
          Math.max(point.y, action.start.y),
        ]);
      if (action.type === "vertex") {
        const shapes = structuredClone(action.shapes);
        shapes[action.shapeIndex].points[action.pointIndex] = point;
        setEditPreview({ id: action.element.id, shapes });
      }
    }

    function pointerUp(e: ReactPointerEvent<HTMLDivElement>) {
      const action = drag.current;
      if (action?.type === "pan" && !action.moved && action.clickSelection) {
        onSelect(action.clickSelection.id);
      }
      if (action?.type === "stroke") {
        onShape(action.shape);
        setStroke(null);
      }
      if (action?.type === "vertex" && editPreview) {
        onEdit(action.element.id, editPreview.shapes);
        setEditPreview(null);
      }
      if (
        action?.type === "box" &&
        boxPreview &&
        boxPreview[2] - boxPreview[0] > 3 &&
        boxPreview[3] - boxPreview[1] > 3
      )
        onSamBox(boxPreview);
      setBoxPreview(null);
      setIsDragging(false);
      drag.current = null;
      if (e.currentTarget.hasPointerCapture(e.pointerId))
        e.currentTarget.releasePointerCapture(e.pointerId);
    }

    function vertexDown(
      e: ReactPointerEvent<SVGCircleElement>,
      shapeIndex: number,
      pointIndex: number,
      element: Element,
    ) {
      if (tool !== "select" || samMode || e.button !== 0) return;
      e.stopPropagation();
      if (e.altKey) {
        const shapes = structuredClone(element.shapes);
        const s = shapes[shapeIndex];
        const minPts = s.kind === "polygon" ? 3 : s.kind === "line" ? 2 : 1;
        if (s.points.length > minPts) {
          s.points.splice(pointIndex, 1);
          onEdit(element.id, shapes);
        }
        return;
      }
      drag.current = {
        type: "vertex",
        shapeIndex,
        pointIndex,
        element,
        shapes: structuredClone(element.shapes),
      };
      viewport.current!.setPointerCapture(e.pointerId);
    }

    const currentBox = boxPreview ?? samBox;
    const activeColor = selected?.color ?? COLORS_FALLBACK;

    return (
      <div
        ref={viewport}
        className={`canvas-viewport tool-${tool} ${spaceDown ? "is-panning" : ""} ${isDragging ? "is-dragging" : ""} ${samMode ? "sam-active" : ""}`}
        onPointerDownCapture={pointerDownCapture}
        onPointerDown={pointerDown}
        onPointerMove={pointerMove}
        onPointerUp={pointerUp}
        onPointerCancel={() => {
          drag.current = null;
          setStroke(null);
          setEditPreview(null);
          setIsDragging(false);
          setBoxPreview(null);
        }}
        onPointerLeave={() => {
          if (!drag.current) {
            setHover(null);
            onCursor(null);
          }
        }}
        onContextMenu={(e) => e.preventDefault()}
        onWheel={(e) => {
          onZoom(
            Math.max(0.25, Math.min(4, zoom * (e.deltaY > 0 ? 0.9 : 1.1))),
          );
        }}
      >
        <div className="canvas-corner">
          <span className={`live-dot ${samMode ? "is-sam" : ""}`} />
          <span>
            {samMode
              ? "SAM 提示模式"
              : tool === "point"
                ? "点标注模式"
                : tool === "line"
                  ? lineKind === "line"
                    ? "直线标注"
                    : lineKind === "path"
                      ? "曲线路径标注"
                      : "线段标注"
                  : questionMode ? "题框标注" : "像素标注"}
          </span>
        </div>
        <div
          ref={stage}
          className="image-stage"
          style={{
            width: image.width * scale,
            height: image.height * scale,
            transform: `translate(-50%, -50%) translate(${pan.x}px, ${pan.y}px)`,
          }}
        >
          <img src={image.src} alt={image.name} draggable={false} />
          <canvas ref={overlay} className="mask-overlay" />
          <svg
            className="vector-overlay"
            viewBox={`0 0 ${image.width} ${image.height}`}
            onDoubleClick={() =>
              (tool === "polygon" || (tool === "line" && lineKind === "path")) &&
              finish()
            }
          >
            {showMasks &&
              image.elements
                .filter((e) => e.visible)
                .map((element, index) => {
                  const shapes =
                    editPreview?.id === element.id
                      ? editPreview.shapes
                      : element.shapes;
                  const anchor = getAnchorPoint(shapes);
                  const labelWidth = measureLabelWidth(element.name) - (questionMode ? 28 : 0);
                  const labelHeight = questionMode ? 17 : 24;
                  const isSelected = element.id === selectedId;
                  const selectedTextColor = isLightColor(element.color)
                    ? "#14191f"
                    : "#ffffff";
                  return (
                    <g key={element.id}>
                      {shapes
                        .filter((s) => s.kind === "polygon")
                        .map((shape, i) => (
                          <polygon
                            key={`poly-${i}`}
                            points={shape.points
                              .map((p) => `${p.x},${p.y}`)
                              .join(" ")}
                            fill="none"
                            stroke={element.color}
                            strokeWidth={(isSelected ? 2.2 : 1.25) / scale}
                            strokeDasharray={
                              shape.operation === "subtract"
                                ? `${4 / scale} ${3 / scale}`
                                : undefined
                            }
                            opacity={isSelected ? 1 : 0.88}
                            pointerEvents="none"
                          />
                        ))}
                      {shapes
                        .filter((s) => s.kind === "line")
                        .map((shape, i) => {
                          const pts = shape.points
                            .map((p) => `${p.x},${p.y}`)
                            .join(" ");
                          const isLine = shape.lineKind === "line";
                          const isPath = shape.lineKind === "path";
                          return (
                            <g key={`line-${i}`} pointerEvents="none">
                              <polyline
                                points={pts}
                                fill="none"
                                stroke="#0f1419"
                                strokeOpacity={0.5}
                                strokeWidth={(isSelected ? 5.2 : 4) / scale}
                                strokeLinecap="round"
                                strokeLinejoin="round"
                              />
                              <polyline
                                points={pts}
                                fill="none"
                                stroke={element.color}
                                strokeWidth={(isSelected ? 2.8 : 2.1) / scale}
                                strokeDasharray={
                                  isLine
                                    ? `${8 / scale} ${4 / scale}`
                                    : isPath
                                      ? undefined
                                      : undefined
                                }
                                strokeLinecap="round"
                                strokeLinejoin="round"
                              />
                              {shape.points.length >= 2 && (
                                <>
                                  <circle
                                    cx={shape.points[0].x}
                                    cy={shape.points[0].y}
                                    r={(isLine ? 4.5 : 3.5) / scale}
                                    fill={isLine ? "#ffffff" : element.color}
                                    stroke={isLine ? element.color : "#ffffff"}
                                    strokeWidth={1.6 / scale}
                                  />
                                  <circle
                                    cx={shape.points[shape.points.length - 1].x}
                                    cy={shape.points[shape.points.length - 1].y}
                                    r={(isLine ? 4.5 : 3.5) / scale}
                                    fill={isLine ? "#ffffff" : element.color}
                                    stroke={isLine ? element.color : "#ffffff"}
                                    strokeWidth={1.6 / scale}
                                  />
                                </>
                              )}
                            </g>
                          );
                        })}
                      {shapes
                        .filter((s) => s.kind === "point")
                        .map((shape, si) =>
                          shape.points.map((p, pi) => (
                            <g key={`pt-${si}-${pi}`} pointerEvents="none">
                              <circle
                                cx={p.x}
                                cy={p.y}
                                r={(isSelected ? 12 : 9.5) / scale}
                                fill={element.color}
                                fillOpacity={isSelected ? 0.24 : 0.14}
                                stroke={element.color}
                                strokeWidth={(isSelected ? 2 : 1.4) / scale}
                              />
                              <line
                                x1={p.x - 14 / scale}
                                y1={p.y}
                                x2={p.x + 14 / scale}
                                y2={p.y}
                                stroke="#ffffff"
                                strokeOpacity={0.75}
                                strokeWidth={1.1 / scale}
                              />
                              <line
                                x1={p.x}
                                y1={p.y - 14 / scale}
                                x2={p.x}
                                y2={p.y + 14 / scale}
                                stroke="#ffffff"
                                strokeOpacity={0.75}
                                strokeWidth={1.1 / scale}
                              />
                              <circle
                                cx={p.x}
                                cy={p.y}
                                r={(isSelected ? 4.5 : 3.8) / scale}
                                fill={element.color}
                                stroke="#ffffff"
                                strokeWidth={1.8 / scale}
                              />
                            </g>
                          )),
                        )}
                      <g
                        className={`mask-label ${isSelected ? "is-selected" : ""}`}
                        data-element-id={element.id}
                        transform={`translate(${Math.max(4, Math.min(anchor.x, image.width - (labelWidth + 6) / scale))},${Math.max(4, anchor.y - (labelHeight + 5) / scale)}) scale(${1 / scale})`}
                      >
                        <rect
                          width={labelWidth}
                          height={labelHeight}
                          rx="5"
                          fill={isSelected ? element.color : "#14191f"}
                          fillOpacity={isSelected ? 0.96 : 0.86}
                          stroke={isSelected ? "#ffffff" : element.color}
                          strokeOpacity={isSelected ? 0.5 : 0.7}
                          strokeWidth="1"
                        />
                        {!questionMode && !isSelected && (
                          <rect
                            x="4"
                            y="4"
                            width="20"
                            height="16"
                            rx="3"
                            fill={element.color}
                            fillOpacity="0.22"
                          />
                        )}
                        {!questionMode && <text
                          x={isSelected ? "9" : "14"}
                          y="15.5"
                          textAnchor={isSelected ? "start" : "middle"}
                          fontSize="10"
                          fontWeight="700"
                          fontFamily="'JetBrains Mono', ui-monospace, monospace"
                          fill={isSelected ? selectedTextColor : element.color}
                        >
                          {String(index + 1).padStart(2, "0")}
                        </text>}
                        <text
                          x={questionMode ? 6 : 30}
                          y={questionMode ? 12 : 15.5}
                          fontSize="11"
                          fontWeight="500"
                          fill={isSelected ? selectedTextColor : "#f2f5f7"}
                        >
                          {element.name}
                        </text>
                      </g>
                      {isSelected &&
                        tool === "select" &&
                        !samMode &&
                        shapes.map(
                          (shape, si) =>
                            (shape.kind === "polygon" ||
                              shape.kind === "line" ||
                              shape.kind === "point") &&
                            shape.points.map((p, pi) => (
                              <circle
                                key={`${si}-${pi}`}
                                cx={p.x}
                                cy={p.y}
                                r={(shape.kind === "point" ? 6.5 : 4.2) / scale}
                                stroke={element.color}
                                strokeWidth={1.8 / scale}
                                fill={
                                  shape.kind === "point"
                                    ? "transparent"
                                    : "#ffffff"
                                }
                                className="vertex"
                                onPointerDown={(e) =>
                                  vertexDown(e, si, pi, element)
                                }
                              />
                            )),
                        )}
                    </g>
                  );
                })}
            {draft.length > 0 && (
              <g pointerEvents="none">
                <polyline
                  points={[...draft, ...(hover ? [hover] : [])]
                    .map((p) => `${p.x},${p.y}`)
                    .join(" ")}
                  fill={tool === "polygon" ? `${activeColor}28` : "none"}
                  stroke={activeColor}
                  strokeWidth={2.2 / scale}
                  strokeDasharray={`${5 / scale} ${4 / scale}`}
                />
                {draft.map((p, i) => (
                  <circle
                    key={i}
                    cx={p.x}
                    cy={p.y}
                    r={(i === 0 ? 5 : 3.5) / scale}
                    fill="white"
                    stroke={activeColor}
                    strokeWidth={2 / scale}
                  />
                ))}
              </g>
            )}
            {hover &&
              (tool === "brush" || tool === "erase") &&
              !samMode &&
              !spaceDown &&
              !isDragging && (
                <circle
                  cx={hover.x}
                  cy={hover.y}
                  r={brushSize / 2}
                  fill={tool === "erase" ? "#fff2" : `${activeColor}30`}
                  stroke="white"
                  strokeWidth={1.5 / scale}
                  style={{ filter: "drop-shadow(0 0 1px #000)" }}
                  pointerEvents="none"
                />
              )}
            {samMode &&
              samPoints.map((p, i) => (
                <g key={i} pointerEvents="none">
                  <circle
                    cx={p.x}
                    cy={p.y}
                    r={7.5 / scale}
                    fill={p.label === 1 ? "#10b981" : "#ef4444"}
                    stroke="white"
                    strokeWidth={2 / scale}
                  />
                  <text
                    x={p.x}
                    y={p.y + 4 / scale}
                    textAnchor="middle"
                    fontSize={13 / scale}
                    fontWeight="700"
                    fill="white"
                  >
                    {p.label === 1 ? "+" : "−"}
                  </text>
                </g>
              ))}
            {samMode && currentBox && (
              <rect
                x={currentBox[0]}
                y={currentBox[1]}
                width={currentBox[2] - currentBox[0]}
                height={currentBox[3] - currentBox[1]}
                fill="#7c6cf026"
                stroke="#8b7cf6"
                strokeWidth={2 / scale}
                strokeDasharray={`${5 / scale} ${4 / scale}`}
              />
            )}
          </svg>
        </div>
        <div className="canvas-hint">
          {spaceDown || isDragging || (tool === "pan" && !samMode) ? (
            <>
              <Hand size={14} />
              拖动图片调整位置<span>松开空格继续标注 · 0 复位</span>
            </>
          ) : samMode ? (
            <>
              <Sparkles size={14} />
              {samMode === "point"
                ? "左键添加正点，Alt + 点击添加负点"
                : "拖动框选需要分割的目标"}
            </>
          ) : tool === "point" ? (
            <>
              <Crosshair size={14} />
              点击画布精确定位点坐标<span>可切换到选择工具拖动微调</span>
            </>
          ) : tool === "line" ? (
            <>
              <Spline size={14} />
              {lineKind === "path"
                ? draft.length
                  ? `已描 ${draft.length} 个路径点`
                  : "依次点击绘制曲线路径"
                : draft.length
                  ? "点击确定终点"
                  : lineKind === "line"
                    ? "点击两点确定直线"
                    : "点击两点确定线段"}
              <span>
                {lineKind === "path" ? "Enter / 双击完成 · " : ""}空格拖动
              </span>
            </>
          ) : tool === "polygon" ? (
            <>
              <Scan size={14} />
              {draft.length
                ? `已添加 ${draft.length} 个节点`
                : "点击画布添加节点"}
              <span>Enter 完成 · 空格拖动</span>
            </>
          ) : tool === "brush" || tool === "erase" ? (
            <>
              <Crosshair size={14} />
              {tool === "brush" ? "涂抹以补充当前 mask" : "涂抹以擦除当前 mask"}
              <span>[ / ] 调大小 · 空格拖动</span>
            </>
          ) : (
            <>
              <MousePointer2 size={14} />
              点击选择 · 拖动图片<span>空格 / 中键随时移动</span>
            </>
          )}
        </div>
      </div>
    );
  },
);

const COLORS_FALLBACK = "#10b981";

function getAnchorPoint(shapes: Shape[]): Point {
  const firstPoly = shapes.find(
    (s) => s.kind === "polygon" && s.operation === "add",
  );
  if (firstPoly && firstPoly.points.length) {
    return {
      x: Math.min(...firstPoly.points.map((p) => p.x)),
      y: Math.min(...firstPoly.points.map((p) => p.y)),
    };
  }
  const firstPt = shapes.find((s) => s.kind === "point");
  if (firstPt && firstPt.points[0]) {
    return { x: firstPt.points[0].x + 10, y: firstPt.points[0].y };
  }
  const firstLine = shapes.find((s) => s.kind === "line");
  if (firstLine && firstLine.points.length) {
    return {
      x: Math.min(...firstLine.points.map((p) => p.x)),
      y: Math.min(...firstLine.points.map((p) => p.y)),
    };
  }
  return shapes[0]?.points[0] ?? { x: 0, y: 0 };
}

function measureLabelWidth(text: string): number {
  let width = 0;
  for (const ch of text) {
    width += ch.charCodeAt(0) > 255 ? 11.5 : 6.8;
  }
  return Math.max(60, Math.ceil(width) + 40);
}

function isLightColor(hex: string): boolean {
  const clean = hex.replace("#", "");
  if (clean.length !== 6) return false;
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return (0.299 * r + 0.587 * g + 0.114 * b) / 255 > 0.64;
}
