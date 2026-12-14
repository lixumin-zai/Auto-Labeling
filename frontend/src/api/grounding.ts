import type { Settings } from "../types/common";
import type { ImageRecord, SamPoint, Shape } from "../types/grounding";
import { requestAPI } from "./client";

export async function predictSamMask(
  settings: Settings,
  image: ImageRecord,
  points: SamPoint[],
  box: [number, number, number, number] | null,
): Promise<Shape[]> {
  const body = await requestAPI<{
    polygons: number[][][];
    polygon_holes?: number[][][][];
    score?: number;
  }>(
    settings,
    "/inference/sam",
    {
      method: "POST",
      body: JSON.stringify({
        image: image.src,
        image_width: image.width,
        image_height: image.height,
        points: points.map((p) => ({ x: p.x, y: p.y, label: p.label })),
        box,
        service_url: settings.samUrl || undefined,
      }),
    },
    330000,
  );
  if (!Array.isArray(body.polygons) || !body.polygons.length) {
    throw new Error("SAM 未返回有效多边形，请调整提示框或检查服务配置。");
  }
  const toShape = (polygon: number[][], operation: "add" | "subtract"): Shape => ({
    kind: "polygon",
    operation,
    points: polygon.map(([x, y]) => ({
      x: Math.max(0, Math.min(image.width, x)),
      y: Math.max(0, Math.min(image.height, y)),
    })),
  });
  const area = (p: number[][]) =>
    Math.abs(
      p.reduce((sum, [x, y], i) => {
        const [nx, ny] = p[(i + 1) % p.length];
        return sum + x * ny - nx * y;
      }, 0),
    );
  return body.polygons
    .map((polygon, i) => ({
      polygon,
      holes: (body.polygon_holes?.[i] ?? []) as number[][][],
    }))
    .sort((a, b) => area(b.polygon) - area(a.polygon))
    .flatMap(({ polygon, holes }) => [
      toShape(polygon, "add"),
      ...holes.map((h) => toShape(h, "subtract")),
    ]);
}
