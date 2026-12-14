import type { Settings } from "../types/common";
import type { ImageRecord } from "../types/grounding";
import type {
  QuestionDetDocument,
  QuestionDetRunResult,
  QuestionDetValidationReport,
  QuestionSchema,
} from "../types/questionDet";
import { FALLBACK_QUESTION_SCHEMA } from "../types/questionDet";
import { requestAPI } from "./client";

export async function fetchQuestionSchema(settings: Settings): Promise<QuestionSchema> {
  try {
    return await requestAPI<QuestionSchema>(settings, "/question-det/schema", { method: "GET" }, 10000);
  } catch {
    return FALLBACK_QUESTION_SCHEMA;
  }
}

export async function fetchQuestionSimulation(settings: Settings): Promise<QuestionDetRunResult> {
  return requestAPI<QuestionDetRunResult>(settings, "/question-det/simulation", { method: "GET" }, 60000);
}

export async function validateQuestionDocument(
  settings: Settings,
  document: QuestionDetDocument,
  pages?: ImageRecord[],
  options?: { enablePixelAudit?: boolean; renderPreviews?: boolean },
): Promise<{
  document: QuestionDetDocument;
  validation: QuestionDetValidationReport;
  overview_macro_image?: string | null;
  overview_fine_image?: string | null;
}> {
  const payload: Record<string, unknown> = {
    document,
    enable_pixel_audit: options?.enablePixelAudit ?? true,
    render_previews: options?.renderPreviews ?? false,
  };
  if (pages && pages.length === document.pages.length) {
    payload.pages = pages.map((im) => ({
      id: im.id,
      name: im.name,
      image: im.src,
      image_width: im.width,
      image_height: im.height,
    }));
  }
  return requestAPI(
    settings,
    "/question-det/validate",
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
    60000,
  );
}
