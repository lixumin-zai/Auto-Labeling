import { imageAsDataURL } from "../api/assets";
import type { Project } from "../types/grounding";
import { makeExportMask } from "./geometry";

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

export function downloadJsonFile(data: unknown, filename: string) {
  downloadBlob(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json;charset=utf-8" }),
    filename,
  );
}

export function downloadDataUrl(dataUrl: string, filename: string) {
  const a = document.createElement("a");
  a.href = dataUrl;
  a.download = filename;
  a.click();
}

export async function exportProject(
  project: Project,
  format: "zip" | "json" | "questions-json",
  includeMasks: boolean,
  onProgress: (n: number) => void,
) {
  if (format === "questions-json") {
    if (!project.questionDocument) {
      throw new Error("当前套卷还没有题框数据，请先标注或运行自动框题。");
    }
    onProgress(100);
    downloadJsonFile(project.questionDocument, `${project.name}-questions.json`);
    return;
  }

  const portable: Project = structuredClone(project);
  const total = Math.max(1, portable.images.length);
  for (let i = 0; i < portable.images.length; i++) {
    portable.images[i].src = await imageAsDataURL(portable.images[i].src);
    onProgress(Math.round(((i + 1) / total) * 40));
  }

  if (format === "json") {
    onProgress(100);
    downloadJsonFile(portable, `${project.name}-project.json`);
    return;
  }

  const { default: JSZip } = await import("jszip");
  const zip = new JSZip();
  zip.file("project.json", JSON.stringify(portable, null, 2));

  if (portable.task === "question-det") {
    if (!portable.questionDocument) {
      throw new Error("当前套卷暂无题框数据，请先标注或选择导出项目 JSON。");
    }
    zip.file("questions.json", JSON.stringify(portable.questionDocument, null, 2));
    zip.file(
      "README.txt",
      "Grounding Studio · 试卷套卷导出包\n\n- project.json: 完整套卷项目（含嵌入多页原图与题框文档，可直接导回平台）\n- questions.json: 13 类细粒度多边形、8 类结构关系与实体树\n",
    );
    const result = await zip.generateAsync({ type: "blob" }, (meta) =>
      onProgress(40 + Math.round(meta.percent * 0.6)),
    );
    downloadBlob(result, `${project.name}-questions.zip`);
    return;
  }

  const images = project.images.map((image) => ({
    id: image.id,
    file_name: image.name,
    width: image.width,
    height: image.height,
    status: image.status,
    description: image.description ?? "",
    cost: image.cost ?? undefined,
    elements: image.elements.map((e) => ({
      id: e.id,
      name: e.name,
      color: e.color,
      shapes: e.shapes,
      mask: includeMasks ? `masks/${image.id}/${e.id}.png` : undefined,
    })),
    expressions: image.expressions,
  }));

  const descEntries: string[] = [];
  for (const im of project.images) {
    if (im.description?.trim()) {
      zip.file(`descriptions/${im.id}.txt`, im.description.trim() + "\n");
      descEntries.push(`# ${im.name}\n${im.description.trim()}`);
    }
  }
  if (descEntries.length) {
    zip.file("descriptions.txt", descEntries.join("\n\n---\n\n") + "\n");
  }

  zip.file(
    "annotations.json",
    JSON.stringify(
      {
        version: 1,
        coordinate_system: "image_pixels",
        task: "referring_segmentation",
        images,
      },
      null,
      2,
    ),
  );

  if (includeMasks) {
    for (const image of project.images) {
      for (const element of image.elements) {
        const mask = makeExportMask(element, image.width, image.height);
        const ctx = mask.getContext("2d")!;
        const pixels = ctx.getImageData(0, 0, image.width, image.height);
        for (let j = 0; j < pixels.data.length; j += 4) {
          const v = pixels.data[j + 3] >= 128 ? 255 : 0;
          pixels.data[j] = v;
          pixels.data[j + 1] = v;
          pixels.data[j + 2] = v;
          pixels.data[j + 3] = 255;
        }
        ctx.putImageData(pixels, 0, 0);
        const blob = await new Promise<Blob>((resolve, reject) =>
          mask.toBlob((b) => (b ? resolve(b) : reject(new Error("Mask 导出失败"))), "image/png"),
        );
        zip.file(`masks/${image.id}/${element.id}.png`, blob);
      }
    }
  }

  zip.file(
    "README.txt",
    "Grounding Studio · 指代分割导出包\n\n- project.json: 完整项目（含嵌入图像）\n- annotations.json: 10 类指代 Query 与图元关联\n" +
      (includeMasks ? "- masks/: 单元素二值 PNG（原分辨率，白色为前景）\n" : ""),
  );

  const result = await zip.generateAsync({ type: "blob" }, (meta) =>
    onProgress(40 + Math.round(meta.percent * 0.6)),
  );
  downloadBlob(result, `${project.name}-refseg.zip`);
}
