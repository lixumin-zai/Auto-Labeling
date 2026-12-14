import { COLORS, mergeCostSummaries, uid } from "../types/common";
import type { Point, ProjectTask } from "../types/common";
import type { ImageRecord, Project } from "../types/grounding";
import type {
  QuestionDetDocument,
  QuestionDetPageAnnotation,
  QuestionDetRegion,
  QuestionDetRelation,
} from "../types/questionDet";
import { DEFAULT_QUESTION_DET_POLICY } from "../types/questionDet";

const VALID_IMAGE_SRC_RE = /^(data:image\/(png|jpeg|jpg|webp|gif);base64,|\/images\/|\/api\/assets\/[a-zA-Z0-9_-]+)/;

export function validateProject(value: unknown, allowEmptyImages = false): value is Project {
  if (!value || typeof value !== "object") return false;
  const p = value as Project;
  if (
    p.version !== 1 ||
    (p.task != null && p.task !== "grounding" && p.task !== "question-det") ||
    typeof p.name !== "string" ||
    !Array.isArray(p.images) ||
    (!allowEmptyImages && !p.images.length)
  ) {
    return false;
  }
  const ids = new Set<string>();
  if (p.questionProjection && !p.questionDocument) return false;
  if (p.questionDocument) {
    const { pages, relations } = p.questionDocument;
    const regionIds = new Set<string>();
    if (
      !Array.isArray(pages) ||
      !Array.isArray(relations) ||
      !relations.every((edge) => edge && typeof edge.type === "string") ||
      !pages.every((page, index) => {
        const image = p.images.find((item) => item?.id === page?.image_id);
        if (
          !image ||
          ids.has(image.id) ||
          page.page_index !== index ||
          image.width !== page.width ||
          image.height !== page.height ||
          !Array.isArray(page.regions)
        ) {
          return false;
        }
        ids.add(image.id);
        return page.regions.every((region) => {
          if (!region?.region_id || regionIds.has(region.region_id)) return false;
          regionIds.add(region.region_id);
          return (
            typeof region.q_label === "string" &&
            typeof region.bind_id === "string" &&
            typeof region.category === "string" &&
            /^#[\da-fA-F]{6}$/.test(region.color) &&
            Array.isArray(region.polygon_norm) &&
            region.polygon_norm.length >= 3
          );
        });
      })
    ) {
      return false;
    }
    ids.clear();
  }
  return p.images.every((im) => {
    if (
      !im ||
      typeof im.id !== "string" ||
      ids.has(im.id) ||
      typeof im.name !== "string" ||
      typeof im.src !== "string" ||
      !VALID_IMAGE_SRC_RE.test(im.src) ||
      !Number.isInteger(im.width) ||
      !Number.isInteger(im.height) ||
      im.width < 1 ||
      im.height < 1 ||
      im.width * im.height > 48_000_000 ||
      !["pending", "annotating", "done"].includes(im.status) ||
      !Array.isArray(im.elements) ||
      !Array.isArray(im.expressions)
    ) {
      return false;
    }
    ids.add(im.id);
    const elementIds = new Set(im.elements.map((e) => e.id));
    if (elementIds.size !== im.elements.length) return false;
    return im.expressions.every(
      (e) =>
        e &&
        typeof e.id === "string" &&
        typeof e.text === "string" &&
        Array.isArray(e.elementIds) &&
        e.elementIds.every((id) => elementIds.has(id)),
    );
  });
}

export function unpackProject(project: Project): Project {
  if (!project.questionProjection) return project;
  return {
    ...project,
    questionProjection: false,
    images: project.images.map((image) => ({
      ...image,
      status: "pending",
      description: "",
      elements: image.elements.filter((item) => !item.id.startsWith("qdet-")),
      expressions: image.expressions.filter((item) => !item.id.startsWith("qexp-")),
    })),
  };
}

export function projectForTask(value: unknown, task: ProjectTask, allowEmpty = false): Project {
  if (!validateProject(value, allowEmpty)) {
    throw new Error("项目格式无效，请导入完整的 project.json。");
  }
  if (value.task && value.task !== task) {
    throw new Error(
      task === "grounding"
        ? "该文件属于「试卷框题」任务，请切换到试卷框题工作台导入。"
        : "该文件属于「指代标注」任务，请切换到指代标注工作台导入。",
    );
  }
  const project = unpackProject(value);
  if (task === "question-det") {
    if (!project.questionDocument && !value.task) {
      throw new Error("此文件不含题框文档，请在「指代标注」工作台中导入。");
    }
    if (value.task && project.images.some((image) => image.elements.length || image.expressions.length)) {
      throw new Error("试卷套卷文件不能包含指代标注图元。");
    }
    const cleaned: Project = {
      ...project,
      task,
      images: project.images.map((image) => ({
        ...image,
        status: image.status || "pending",
        description: "",
        elements: [],
        expressions: [],
        cost: value.task || value.questionProjection ? image.cost : undefined,
      })),
    };
    return ensureQuestionDocument(cleaned);
  }
  if (value.questionProjection || (value.task && project.questionDocument)) {
    throw new Error("此文件包含题框文档，请在「试卷框题」工作台中导入。");
  }
  return { version: 1, task, name: project.name, images: project.images };
}

export function ensureQuestionDocument(project: Project): Project {
  const existingDoc = project.questionDocument;
  const pageById = new Map<string, QuestionDetPageAnnotation>(
    (existingDoc?.pages ?? []).map((p) => [p.image_id, p]),
  );
  const pages: QuestionDetPageAnnotation[] = project.images.map((im, idx) => {
    const prev = pageById.get(im.id);
    if (prev) {
      return {
        ...prev,
        page_index: idx,
        image_name: im.name,
        width: im.width,
        height: im.height,
        regions: prev.regions.map((r) => ({ ...r, page_index: idx })),
      };
    }
    return {
      page_index: idx,
      image_id: im.id,
      image_name: im.name,
      width: im.width,
      height: im.height,
      layout_type: "single_column",
      column_splits_norm: [],
      section_titles: [],
      review_status: "pending",
      regions: [],
    };
  });
  const doc: QuestionDetDocument = {
    schema_version: existingDoc?.schema_version ?? "1.0",
    document_id: existingDoc?.document_id ?? uid(),
    document_name: project.name,
    policy: existingDoc?.policy ?? DEFAULT_QUESTION_DET_POLICY,
    pages,
    relations: existingDoc?.relations ?? [],
    entities: existingDoc?.entities ?? [],
    macro_boxes: existingDoc?.macro_boxes ?? [],
  };
  return { ...project, task: "question-det", questionDocument: doc, questionProjection: false };
}

export function computeRegionGeometry(points: Point[], width: number, height: number) {
  const polygon_px: [number, number][] = points.map(({ x, y }) => [
    Math.round(Math.max(0, Math.min(width, x)) * 10) / 10,
    Math.round(Math.max(0, Math.min(height, y)) * 10) / 10,
  ]);
  const polygon_norm: [number, number][] = polygon_px.map(([px, py]) => [
    Math.round((px / width) * 10000) / 10,
    Math.round((py / height) * 10000) / 10,
  ]);
  const xs = polygon_px.map(([x]) => x);
  const ys = polygon_px.map(([, y]) => y);
  const nxs = polygon_norm.map(([x]) => x);
  const nys = polygon_norm.map(([, y]) => y);
  const xmin = Math.min(999, Math.floor(Math.min(...nxs)));
  const ymin = Math.min(999, Math.floor(Math.min(...nys)));
  return {
    polygon_px,
    polygon_norm,
    bbox_px: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] as [number, number, number, number],
    bbox_norm: [
      xmin,
      ymin,
      Math.max(xmin + 1, Math.min(1000, Math.ceil(Math.max(...nxs)))),
      Math.max(ymin + 1, Math.min(1000, Math.ceil(Math.max(...nys)))),
    ] as [number, number, number, number],
  };
}

function syncCrossPageFlags(doc: QuestionDetDocument) {
  const bindPages = new Map<string, Set<number>>();
  for (const page of doc.pages) {
    for (const r of page.regions) {
      if (!bindPages.has(r.bind_id)) bindPages.set(r.bind_id, new Set());
      bindPages.get(r.bind_id)!.add(page.page_index);
    }
  }
  for (const rel of doc.relations) {
    const sp = bindPages.get(rel.source_bind_id);
    const tp = bindPages.get(rel.target_bind_id);
    if (sp && tp) {
      const all = new Set([...sp, ...tp]);
      rel.cross_page = all.size > 1;
    }
  }
}

export function reorderExamPages(project: Project, fromIndex: number, toIndex: number): Project {
  if (fromIndex === toIndex || fromIndex < 0 || toIndex < 0 || fromIndex >= project.images.length || toIndex >= project.images.length) {
    return project;
  }
  const next = ensureQuestionDocument(structuredClone(project));
  const [movedImg] = next.images.splice(fromIndex, 1);
  next.images.splice(toIndex, 0, movedImg);
  const doc = next.questionDocument!;
  const [movedPage] = doc.pages.splice(fromIndex, 1);
  doc.pages.splice(toIndex, 0, movedPage);
  doc.pages.forEach((p, idx) => {
    p.page_index = idx;
    p.regions.forEach((r) => {
      r.page_index = idx;
    });
  });
  syncCrossPageFlags(doc);
  doc.entities = [];
  doc.macro_boxes = [];
  return next;
}

export function addExamPages(project: Project, newPages: ImageRecord[]): Project {
  if (!newPages.length) return project;
  const next = ensureQuestionDocument(structuredClone(project));
  const cleanPages = newPages.map((im) => ({ ...im, elements: [], expressions: [] }));
  next.images.push(...cleanPages);
  return ensureQuestionDocument(next);
}

export function removeExamPage(project: Project, imageId: string): Project {
  const next = ensureQuestionDocument(structuredClone(project));
  next.images = next.images.filter((im) => im.id !== imageId);
  const doc = next.questionDocument!;
  doc.pages = doc.pages.filter((p) => p.image_id !== imageId);
  const remainingRegions = doc.pages.flatMap((p) => p.regions);
  const keptRegionIds = new Set(remainingRegions.map((r) => r.region_id));
  const keptBindIds = new Set(remainingRegions.map((r) => r.bind_id));
  doc.relations = doc.relations.filter(
    (rel) =>
      keptBindIds.has(rel.source_bind_id) &&
      keptBindIds.has(rel.target_bind_id) &&
      (!rel.source_region_id || keptRegionIds.has(rel.source_region_id)) &&
      (!rel.target_region_id || keptRegionIds.has(rel.target_region_id)),
  );
  doc.pages.forEach((p, idx) => {
    p.page_index = idx;
    for (const r of p.regions) {
      r.page_index = idx;
      if (r.parent_bind_id && !keptBindIds.has(r.parent_bind_id)) r.parent_bind_id = null;
      if (!keptBindIds.has(r.root_bind_id)) r.root_bind_id = r.bind_id;
    }
  });
  syncCrossPageFlags(doc);
  doc.entities = [];
  doc.macro_boxes = [];
  return next;
}

export function editExamRegion(
  project: Project,
  imageId: string,
  regionId: string,
  patch: Partial<QuestionDetRegion> | null,
  points?: Point[],
): Project {
  const next = ensureQuestionDocument(structuredClone(project));
  const doc = next.questionDocument!;
  const image = next.images.find((im) => im.id === imageId);
  const page = doc.pages.find((p) => p.image_id === imageId);
  if (!image || !page) return project;

  const existing = page.regions.find((r) => r.region_id === regionId);
  page.review_status = "annotating";

  if (existing && patch === null) {
    page.regions = page.regions.filter((r) => r.region_id !== regionId);
    const remaining = doc.pages.flatMap((p) => p.regions);
    const isLastOfBind = !remaining.some((r) => r.bind_id === existing.bind_id);
    doc.relations = doc.relations.filter(
      (edge) =>
        edge.source_region_id !== regionId &&
        edge.target_region_id !== regionId &&
        !(isLastOfBind && (edge.source_bind_id === existing.bind_id || edge.target_bind_id === existing.bind_id)),
    );
    if (isLastOfBind) {
      for (const r of remaining) {
        if (r.parent_bind_id === existing.bind_id) r.parent_bind_id = null;
      }
    }
  } else if (existing && patch) {
    const oldBindId = existing.bind_id;
    const newBindId = patch.bind_id && patch.bind_id.trim() ? patch.bind_id.trim() : oldBindId;
    if (patch.q_label) {
      for (const r of doc.pages.flatMap((p) => p.regions)) {
        if (r.bind_id === oldBindId) r.q_label = patch.q_label;
      }
    }
    Object.assign(
      existing,
      patch,
      points ? computeRegionGeometry(points, image.width, image.height) : {},
    );
    if (newBindId !== oldBindId) {
      for (const rel of doc.relations) {
        if (rel.source_bind_id === oldBindId) rel.source_bind_id = newBindId;
        if (rel.target_bind_id === oldBindId) rel.target_bind_id = newBindId;
      }
      for (const r of doc.pages.flatMap((p) => p.regions)) {
        if (r.parent_bind_id === oldBindId) r.parent_bind_id = newBindId;
      }
    }
  } else if (!existing && points && points.length >= 3) {
    const bindId = `bind_p${page.page_index}_r${page.regions.length + 1}_${uid().slice(0, 4)}`;
    if (page.layout_type === "non_question") page.layout_type = "single_column";
    page.regions.push({
      region_id: regionId,
      page_index: page.page_index,
      q_label: `Q${page.regions.length + 1}`,
      bind_id: bindId,
      root_bind_id: bindId,
      parent_bind_id: null,
      category: patch?.category ?? "question",
      completeness: "complete",
      part_index: 1,
      part_total: 1,
      column_index: 0,
      color: COLORS[page.regions.length % COLORS.length],
      ...computeRegionGeometry(points, image.width, image.height),
      ...(patch ?? {}),
    });
  }
  syncCrossPageFlags(doc);
  doc.entities = [];
  doc.macro_boxes = [];
  return next;
}

export function updateExamPageMeta(
  project: Project,
  imageId: string,
  patch: Partial<Pick<QuestionDetPageAnnotation, "printed_page_no" | "layout_type" | "review_status" | "section_titles">>,
): Project {
  const next = ensureQuestionDocument(structuredClone(project));
  const page = next.questionDocument!.pages.find((p) => p.image_id === imageId);
  if (!page) return project;
  Object.assign(page, patch);
  return next;
}

export function addExamRelation(project: Project, rel: Omit<QuestionDetRelation, "relation_id" | "cross_page">): Project {
  const next = ensureQuestionDocument(structuredClone(project));
  const doc = next.questionDocument!;
  const dup = doc.relations.some(
    (r) =>
      r.type === rel.type &&
      r.source_bind_id === rel.source_bind_id &&
      r.target_bind_id === rel.target_bind_id,
  );
  if (dup) return project;
  doc.relations.push({
    ...rel,
    relation_id: `rel_${uid().slice(0, 8)}`,
    cross_page: false,
  });
  syncCrossPageFlags(doc);
  doc.entities = [];
  doc.macro_boxes = [];
  return next;
}

export function deleteExamRelation(project: Project, relationId: string): Project {
  const next = ensureQuestionDocument(structuredClone(project));
  const doc = next.questionDocument!;
  doc.relations = doc.relations.filter((r) => r.relation_id !== relationId);
  doc.entities = [];
  doc.macro_boxes = [];
  return next;
}

export function applyQuestionDocumentResult(
  project: Project,
  incomingDoc: QuestionDetDocument,
  costSummary?: ImageRecord["cost"],
): Project {
  const next = ensureQuestionDocument(structuredClone(project));
  next.questionDocument = structuredClone(incomingDoc);
  next.questionDocument.document_name = next.name;
  if (costSummary && next.images.length > 0) {
    next.images[0] = {
      ...next.images[0],
      cost: mergeCostSummaries(next.images[0].cost, costSummary),
    };
  }
  return next;
}
