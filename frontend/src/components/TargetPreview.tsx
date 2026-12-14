import { ImageOff } from "lucide-react";
import type { ImageRecord } from "../types/grounding";

type Props = {
  image: ImageRecord | null;
  bounds?: [number, number, number, number];
  marker?: string;
};

export function TargetPreview({ image, bounds, marker }: Props) {
  if (!image || !bounds || !bounds.every(Number.isFinite)) {
    return <span aria-hidden className="target-preview"><ImageOff size={19} /></span>;
  }

  const [left, top, right, bottom] = bounds;
  const limit = Math.min(image.width, image.height);
  const size = Math.min(limit, Math.max(limit * 0.16, (right - left) * 1.18, (bottom - top) * 1.18));
  const originX = Math.max(0, Math.min(image.width - size, (left + right - size) / 2));
  const originY = Math.max(0, Math.min(image.height - size, (top + bottom - size) / 2));

  return (
    <svg className="target-preview" aria-hidden viewBox={`${originX} ${originY} ${size} ${size}`}>
      <image href={image.src} width={image.width} height={image.height} />
      {marker && <circle cx={left} cy={top} r={size / 15} fill={marker} stroke="white" strokeWidth={size / 30} />}
    </svg>
  );
}
