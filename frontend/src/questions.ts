import { COLORS, mergeCostSummaries, uid } from "./model";
import type { Element, ImageRecord, Point, Project } from "./model";
import { DEFAULT_QUESTION_DET_POLICY } from "./services";
import type { QuestionDetDocument, QuestionDetRegion, QuestionSchema } from "./services";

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

export function subsetProject(project: Project, images: ImageRecord[]): Project {
  if (!project.questionDocument) return { ...project, images };
  const document = structuredClone(project.questionDocument);
  const ids = new Set(images.map((image) => image.id));
  document.pages = document.pages.filter((page) => ids.has(page.image_id));
  if (!document.pages.length) return { ...project, images, questionDocument: null };
  const regions = document.pages.flatMap((page) => page.regions);
  const bindings = new Set(regions.map((region) => region.bind_id));
  const kept = new Set(regions.map((region) => region.region_id));
  document.relations = document.relations.filter((edge) =>
    bindings.has(edge.source_bind_id) && bindings.has(edge.target_bind_id) &&
    (!edge.source_region_id || kept.has(edge.source_region_id)) &&
    (!edge.target_region_id || kept.has(edge.target_region_id)),
  );
  document.pages.forEach((page, index) => {
    page.page_index = index;
    for (const region of page.regions) {
      region.page_index = index;
      if (region.parent_bind_id && !bindings.has(region.parent_bind_id)) region.parent_bind_id = null;
      if (!bindings.has(region.root_bind_id)) region.root_bind_id = region.bind_id;
    }
  });
  document.entities = [];
  document.macro_boxes = [];
  return { ...project, images, questionDocument: document };
}

export function applyQuestions(project: Project, incoming: Project): Project {
  const { images, questionDocument } = incoming;
  const existing = new Map(project.images.map((image) => [image.id, image]));
  if (!project.questionDocument) existing.delete("question-example");
  const ordered = images.map((image) => {
    const original = existing.get(image.id);
    if (!original) return image;
    if (original.width !== image.width || original.height !== image.height) {
      throw new Error(`图像 ${image.name} 的尺寸与原项目不符`);
    }
    existing.delete(image.id);
    return {
      ...original,
      cost: image.cost ? mergeCostSummaries(original.cost, image.cost) : original.cost,
    };
  });
  return { ...project, questionDocument, images: [...ordered, ...existing.values()] };
}

export function questionElements(document: Project["questionDocument"], image: ImageRecord): Element[] {
  const page = document?.pages.find((item) => item.image_id === image.id);
  return (page?.regions ?? []).map((region) => ({
    id: region.region_id,
    name: region.q_label,
    color: region.color,
    visible: true,
    shapes: [{
      kind: "polygon", operation: "add",
      points: region.polygon_norm.map(([left, top]) => ({
        x: left * image.width / 1000, y: top * image.height / 1000,
      })),
    }],
  }));
}

function geometry(points: Point[], image: ImageRecord) {
  const polygon_px = points.map(({ x, y }): [number, number] => [
    Math.max(0, Math.min(image.width, x)), Math.max(0, Math.min(image.height, y)),
  ]);
  const polygon_norm = polygon_px.map(([left, top]): [number, number] => [
    left * 1000 / image.width, top * 1000 / image.height,
  ]);
  function bounds(vertices: [number, number][]): QuestionDetRegion["bbox_px"] {
    const horizontal = vertices.map(([left]) => left);
    const vertical = vertices.map(([, top]) => top);
    return [Math.min(...horizontal), Math.min(...vertical), Math.max(...horizontal), Math.max(...vertical)];
  }
  const [left, top, right, bottom] = bounds(polygon_norm);
  const xmin = Math.min(999, Math.floor(left));
  const ymin = Math.min(999, Math.floor(top));
  const bbox_norm: QuestionDetRegion["bbox_norm"] = [
    xmin, ymin, Math.max(xmin + 1, Math.ceil(right)), Math.max(ymin + 1, Math.ceil(bottom)),
  ];
  return { polygon_px, polygon_norm, bbox_px: bounds(polygon_px), bbox_norm };
}

export function editQuestions(
  project: Project, image: ImageRecord, regionId: string,
  change: Partial<QuestionDetRegion> | null, points?: Point[], schema?: QuestionSchema,
): Project {
  const document: QuestionDetDocument = project.questionDocument ?? {
    document_id: uid(), document_name: project.name,
    schema_version: schema?.schema_version ?? "1.0",
    policy: schema?.policy_defaults ?? DEFAULT_QUESTION_DET_POLICY,
    pages: [], relations: [], entities: [], macro_boxes: [],
  };
  let page = document.pages.find((item) => item.image_id === image.id);
  if (!page) {
    page = {
      image_id: image.id, image_name: image.name, width: image.width, height: image.height,
      page_index: document.pages.length, layout_type: "single_column",
      column_splits_norm: [], section_titles: [], regions: [],
    };
    document.pages.push(page);
  }
  const region = page.regions.find((item) => item.region_id === regionId);
  page.review_status = "annotating";
  if (region && !change) {
    page.regions = page.regions.filter((item) => item !== region);
    const remaining = document.pages.flatMap((item) => item.regions);
    const last = !remaining.some((item) => item.bind_id === region.bind_id);
    document.relations = document.relations.filter((edge) =>
      edge.source_region_id !== regionId && edge.target_region_id !== regionId &&
      !(last && [edge.source_bind_id, edge.target_bind_id].includes(region.bind_id)),
    );
    if (last) {
      for (const item of remaining) {
        if (item.parent_bind_id === region.bind_id) item.parent_bind_id = null;
      }
    }
  } else if (region) {
    if (change?.q_label) {
      for (const item of document.pages.flatMap((part) => part.regions)) {
        if (item.bind_id === region.bind_id) item.q_label = change.q_label;
      }
    }
    Object.assign(region, change, points && geometry(points, image));
  } else if (points) {
    const bind = `bind_${regionId}`;
    if (page.layout_type === "non_question") page.layout_type = "single_column";
    page.regions.push({
      region_id: regionId, page_index: page.page_index, q_label: `Q${page.regions.length + 1}`,
      bind_id: bind, root_bind_id: bind, category: "question", completeness: "complete",
      part_index: 1, part_total: 1, column_index: 0, color: COLORS[page.regions.length % COLORS.length],
      ...geometry(points, image),
    });
  }
  document.entities = [];
  document.macro_boxes = [];
  return { ...project, questionDocument: document };
}
