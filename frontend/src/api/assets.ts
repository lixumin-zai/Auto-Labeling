import type { AssetRecord, Settings } from "../types/common";
import { uid } from "../types/common";
import type { ImageRecord } from "../types/grounding";
import { apiBase, checkResponse } from "./client";

export function blobAsDataURL(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(new Error("读取文件失败"));
    reader.readAsDataURL(blob);
  });
}

export async function imageAsDataURL(src: string): Promise<string> {
  if (src.startsWith("data:")) return src;
  const response = await fetch(src);
  if (!response.ok) throw new Error(`无法读取图像文件：${src}`);
  return blobAsDataURL(await response.blob());
}

export async function readLocalImageRecord(file: File): Promise<ImageRecord> {
  const src = await blobAsDataURL(file);
  const dimensions = await new Promise<{ width: number; height: number }>((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve({ width: img.naturalWidth, height: img.naturalHeight });
    img.onerror = () => reject(new Error(`无法解析图片：${file.name}`));
    img.src = src;
  });
  if (dimensions.width * dimensions.height > 48_000_000) {
    throw new Error(`${file.name} 超过 4800 万像素上限`);
  }
  return {
    id: uid(),
    name: file.name,
    src,
    width: dimensions.width,
    height: dimensions.height,
    status: "pending",
    elements: [],
    expressions: [],
  };
}

export async function uploadImageAsAsset(
  settings: Settings,
  file: File,
): Promise<ImageRecord> {
  const mime = file.type && file.type.startsWith("image/") ? file.type : "image/jpeg";
  try {
    const response = await fetch(`${apiBase(settings)}/assets`, {
      method: "POST",
      headers: {
        "Content-Type": mime,
        "X-File-Name": encodeURIComponent(file.name),
      },
      body: file,
      signal: AbortSignal.timeout(60000),
    });
    await checkResponse(response);
    const body = (await response.json()) as { asset: AssetRecord };
    return {
      id: uid(),
      name: file.name,
      src: body.asset.url,
      width: body.asset.width,
      height: body.asset.height,
      status: "pending",
      elements: [],
      expressions: [],
    };
  } catch {
    // Graceful offline fallback when backend is unreachable
    return readLocalImageRecord(file);
  }
}

export async function uploadImageFiles(
  settings: Settings,
  files: File[],
): Promise<ImageRecord[]> {
  const sorted = [...files]
    .filter((f) => f.type.startsWith("image/") || /\.(png|jpe?g|webp|gif)$/i.test(f.name))
    .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" }));
  const records: ImageRecord[] = [];
  for (const file of sorted) {
    records.push(await uploadImageAsAsset(settings, file));
  }
  return records;
}

export async function importPdfToImageRecords(
  settings: Settings,
  file: File,
): Promise<ImageRecord[]> {
  const response = await fetch(`${apiBase(settings)}/assets/import-pdf`, {
    method: "POST",
    headers: {
      "Content-Type": "application/pdf",
      "X-File-Name": encodeURIComponent(file.name),
    },
    body: file,
    signal: AbortSignal.timeout(120000),
  });
  await checkResponse(response);
  const body = (await response.json()) as { assets: AssetRecord[] };
  return (body.assets ?? []).map((asset) => ({
    id: uid(),
    name: asset.name,
    src: asset.url,
    width: asset.width,
    height: asset.height,
    status: "pending",
    elements: [],
    expressions: [],
  }));
}

export function thumbUrlForSrc(src: string): string {
  if (src.startsWith("/api/assets/") && !src.endsWith("/thumb")) {
    return `${src}/thumb`;
  }
  return src;
}
