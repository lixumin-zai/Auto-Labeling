import { useId } from "react";
import type { ImageRecord, Shape } from "../../types/grounding";
import { hitGroundingElement } from "../../utils/geometry";

function Geometry({ shape, color, outline = false }: { shape: Shape; color: string; outline?: boolean }) {
  if (!shape.points.length) return null;
  const points = shape.points.map(p => `${p.x},${p.y}`).join(" ");
  if (shape.kind === "point") return <circle cx={shape.points[0].x} cy={shape.points[0].y} r={shape.radius ?? 2} fill={color} />;
  if (shape.kind === "polygon") return <polygon points={points} fill={outline ? "none" : color} stroke={outline ? color : "none"} strokeWidth={1} vectorEffect="non-scaling-stroke" />;
  return <polyline points={points} fill="none" stroke={color} strokeWidth={(shape.radius ?? (shape.kind === "line" ? 1 : 20)) * 2} strokeLinecap="round" strokeLinejoin="round" />;
}

export function AnnotationPreview({ image, selectedIds, opacity, original, onSelect }: {
  image: ImageRecord;
  selectedIds: string[] | null;
  opacity: number;
  original: boolean;
  onSelect: (id: string) => void;
}) {
  const prefix = useId().replace(/:/g, "");
  const elements = image.elements.filter(e => e.visible && (selectedIds === null || selectedIds.includes(e.id)));
  return <svg className="benchmark-annotation" viewBox={`0 0 ${image.width} ${image.height}`} role="img" aria-label={`${image.name}标注预览`} onClick={event => {
    const matrix = event.currentTarget.getScreenCTM();
    if (original || !matrix) return;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    const id = hitGroundingElement({ ...image, elements }, point, 5 / Math.hypot(matrix.a, matrix.b));
    if (id) onSelect(id);
  }}>
    <image href={image.src} width={image.width} height={image.height} />
    {!original && elements.map(element => <g key={element.id} className="benchmark-shape">
      <title>{element.name}</title>
      <defs><mask id={`${prefix}-${element.id}`} maskUnits="userSpaceOnUse" x={0} y={0} width={image.width} height={image.height}>
        {element.shapes.map((shape, i) => <Geometry key={i} shape={shape} color={shape.operation === "subtract" ? "black" : "white"} />)}
      </mask></defs>
      <rect width={image.width} height={image.height} fill={element.color} opacity={opacity} mask={`url(#${prefix}-${element.id})`} />
      {element.shapes.filter(shape => shape.operation !== "subtract").map((shape, i) => <Geometry key={i} shape={shape} color={element.color} outline />)}
    </g>)}
  </svg>;
}
