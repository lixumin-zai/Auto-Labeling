import type { Point } from "../types/common";
import type { Element, ImageRecord, Shape } from "../types/grounding";
import type { QuestionDetRegion } from "../types/questionDet";

export function pointInPolygon(point: Point, polygon: Point[]): boolean {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x;
    const yi = polygon[i].y;
    const xj = polygon[j].x;
    const yj = polygon[j].y;
    const intersect =
      yi > point.y !== yj > point.y &&
      point.x < ((xj - xi) * (point.y - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export function distToSegment(p: Point, a: Point, b: Point): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq === 0) return Math.hypot(p.x - a.x, p.y - a.y);
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / lenSq));
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

export function polygonArea(points: Point[]): number {
  if (points.length < 3) return 0;
  let area = 0;
  for (let i = 0; i < points.length; i++) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    area += a.x * b.y - b.x * a.y;
  }
  return Math.abs(area) * 0.5;
}

export function pointsBounds(points: Point[]): [number, number, number, number] {
  let x1 = Infinity;
  let y1 = Infinity;
  let x2 = -Infinity;
  let y2 = -Infinity;
  for (const p of points) {
    if (p.x < x1) x1 = p.x;
    if (p.y < y1) y1 = p.y;
    if (p.x > x2) x2 = p.x;
    if (p.y > y2) y2 = p.y;
  }
  return [x1, y1, x2, y2];
}

export function shapeContainsPoint(shape: Shape, point: Point, hitRadius: number): boolean {
  if (shape.kind === "point" && shape.points[0]) {
    return Math.hypot(point.x - shape.points[0].x, point.y - shape.points[0].y) <= hitRadius;
  }
  if (shape.kind === "line" && shape.points.length >= 2) {
    for (let i = 0; i < shape.points.length - 1; i++) {
      if (distToSegment(point, shape.points[i], shape.points[i + 1]) <= hitRadius * 0.85) {
        return true;
      }
    }
    return false;
  }
  if (shape.kind === "polygon" && shape.points.length >= 3) {
    const [x1, y1, x2, y2] = pointsBounds(shape.points);
    if (point.x < x1 - 1 || point.x > x2 + 1 || point.y < y1 - 1 || point.y > y2 + 1) {
      return false;
    }
    return pointInPolygon(point, shape.points);
  }
  if (shape.kind === "stroke" && shape.points.length) {
    const radius = shape.radius ?? 20;
    if (shape.points.length === 1) {
      return Math.hypot(point.x - shape.points[0].x, point.y - shape.points[0].y) <= radius;
    }
    for (let i = 0; i < shape.points.length - 1; i++) {
      if (distToSegment(point, shape.points[i], shape.points[i + 1]) <= radius) {
        return true;
      }
    }
  }
  return false;
}

/** Fast O(N) analytic hit-testing for Grounding elements (prefers points/lines & smaller nested parts). */
export function hitGroundingElement(
  image: ImageRecord,
  point: Point,
  hitRadius = 16,
): string | null {
  // 1. Points and lines first (small footprints)
  for (const element of [...image.elements].reverse()) {
    if (!element.visible) continue;
    for (const shape of element.shapes) {
      if ((shape.kind === "point" || shape.kind === "line") && shapeContainsPoint(shape, point, hitRadius)) {
        return element.id;
      }
    }
  }
  // 2. Regions: prefer smallest containing area so nested fine-grained parts are clickable above host!
  let bestId: string | null = null;
  let bestArea = Infinity;
  for (const element of image.elements) {
    if (!element.visible) continue;
    let inside = false;
    let area = 0;
    for (const shape of element.shapes) {
      if (shape.kind !== "polygon" && shape.kind !== "stroke") continue;
      if (shapeContainsPoint(shape, point, hitRadius)) {
        if (shape.operation === "subtract") {
          inside = false;
        } else {
          inside = true;
          area += shape.kind === "polygon" ? polygonArea(shape.points) : 5000;
        }
      }
    }
    if (inside && area <= bestArea) {
      bestArea = area;
      bestId = element.id;
    }
  }
  return bestId;
}

/** Fast O(N) analytic hit-testing for QuestionDet regions (prefers smallest enclosing polygon). */
export function hitQuestionRegion(
  regions: QuestionDetRegion[],
  point: Point,
  imageWidth: number,
  imageHeight: number,
): string | null {
  let bestId: string | null = null;
  let bestArea = Infinity;
  for (const region of regions) {
    const pts = region.polygon_norm.map(([nx, ny]) => ({
      x: (nx * imageWidth) / 1000,
      y: (ny * imageHeight) / 1000,
    }));
    if (pts.length < 3) continue;
    const [x1, y1, x2, y2] = pointsBounds(pts);
    if (point.x < x1 - 2 || point.x > x2 + 2 || point.y < y1 - 2 || point.y > y2 + 2) continue;
    if (pointInPolygon(point, pts)) {
      const area = polygonArea(pts);
      if (area <= bestArea) {
        bestArea = area;
        bestId = region.region_id;
      }
    }
  }
  return bestId;
}

export function drawShape(
  ctx: CanvasRenderingContext2D,
  shape: Shape,
  color = "#fff",
) {
  if (!shape.points.length) return;
  ctx.globalCompositeOperation =
    shape.operation === "subtract" ? "destination-out" : "source-over";
  ctx.fillStyle = color;
  ctx.strokeStyle = color;
  ctx.beginPath();
  if (shape.kind === "point") {
    const p = shape.points[0];
    ctx.arc(p.x, p.y, shape.radius ?? 8, 0, Math.PI * 2);
    ctx.fill();
  } else if (shape.kind === "line") {
    ctx.moveTo(shape.points[0].x, shape.points[0].y);
    shape.points.slice(1).forEach((p) => ctx.lineTo(p.x, p.y));
    ctx.lineWidth = shape.radius ? shape.radius * 2 : 6;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.stroke();
  } else if (shape.kind === "polygon") {
    ctx.moveTo(shape.points[0].x, shape.points[0].y);
    shape.points.slice(1).forEach((p) => ctx.lineTo(p.x, p.y));
    ctx.closePath();
    ctx.fill();
  } else {
    ctx.moveTo(shape.points[0].x, shape.points[0].y);
    shape.points.slice(1).forEach((p) => ctx.lineTo(p.x, p.y));
    ctx.lineWidth = (shape.radius ?? 20) * 2;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (shape.points.length === 1) {
      ctx.arc(shape.points[0].x, shape.points[0].y, shape.radius ?? 20, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.stroke();
    }
  }
  ctx.globalCompositeOperation = "source-over";
}

export function makeExportMask(element: Element, width: number, height: number) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  element.shapes.forEach((shape) => drawShape(ctx, shape));
  return canvas;
}

export type PlacedLabel = {
  x: number;
  y: number;
  w: number;
  h: number;
  anchorX: number;
  anchorY: number;
  moved: boolean;
};

/** Greedy 2D collision-avoiding screen-space label placer for crisp, readable canvas overlays. */
export class CanvasLabelPlacer {
  private occupied: [number, number, number, number][] = [];
  private maxW: number;
  private maxH: number;
  private pad: number;

  constructor(maxW: number, maxH: number, pad = 4) {
    this.maxW = maxW;
    this.maxH = maxH;
    this.pad = pad;
  }

  private collides(x: number, y: number, w: number, h: number): boolean {
    const x2 = x + w;
    const y2 = y + h;
    for (const [ox1, oy1, ox2, oy2] of this.occupied) {
      if (x < ox2 + this.pad && x2 + this.pad > ox1 && y < oy2 + this.pad && y2 + this.pad > oy1) {
        return true;
      }
    }
    return false;
  }

  place(anchorX: number, anchorY: number, w: number, h: number): PlacedLabel {
    const clampX = (v: number) => Math.max(4, Math.min(Math.max(4, this.maxW - w - 4), v));
    const clampY = (v: number) => Math.max(4, Math.min(Math.max(4, this.maxH - h - 4), v));
    const candidates: [number, number][] = [
      [anchorX, anchorY - h - 4],
      [anchorX, anchorY + 4],
      [anchorX - w - 6, anchorY - h - 4],
      [anchorX + 8, anchorY - h - 4],
      [anchorX, anchorY - (h + 6) * 2],
      [anchorX, anchorY + h + 10],
      [anchorX - w - 6, anchorY + 4],
      [anchorX + w + 8, anchorY - h - 4],
    ];
    for (let i = 0; i < candidates.length; i++) {
      const cx = clampX(candidates[i][0]);
      const cy = clampY(candidates[i][1]);
      if (!this.collides(cx, cy, w, h)) {
        this.occupied.push([cx, cy, cx + w, cy + h]);
        const moved = Math.hypot(cx + w * 0.5 - anchorX, cy + h * 0.5 - anchorY) > Math.max(w, h) * 0.9;
        return { x: cx, y: cy, w, h, anchorX, anchorY, moved };
      }
    }
    const fx = clampX(anchorX);
    const fy = clampY(anchorY - h - 4);
    this.occupied.push([fx, fy, fx + w, fy + h]);
    return { x: fx, y: fy, w, h, anchorX, anchorY, moved: false };
  }
}
