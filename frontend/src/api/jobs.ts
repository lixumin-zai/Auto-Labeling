import type { ProjectTask, Settings } from "../types/common";
import type { GroundingRunConfig, ImageRecord } from "../types/grounding";
import type { JobDetail, JobSummary } from "../types/jobs";
import type { QuestionDetPolicy } from "../types/questionDet";
import { apiBase, readNdjsonStream, requestAPI } from "./client";

export async function listJobs(
  settings: Settings,
  task?: ProjectTask,
): Promise<JobSummary[]> {
  const query = task ? `?task=${encodeURIComponent(task)}` : "";
  const body = await requestAPI<{ jobs: JobSummary[] }>(
    settings,
    `/jobs${query}`,
    { method: "GET" },
    15000,
  );
  return body.jobs ?? [];
}

export async function getJob(settings: Settings, jobId: string): Promise<JobDetail> {
  return requestAPI<JobDetail>(settings, `/jobs/${encodeURIComponent(jobId)}`, { method: "GET" }, 30000);
}

export async function cancelJob(settings: Settings, jobId: string): Promise<void> {
  await requestAPI(settings, `/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }, 15000);
}

export async function deleteJob(settings: Settings, jobId: string): Promise<void> {
  await requestAPI(settings, `/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" }, 15000);
}

export async function streamJobEvents(
  settings: Settings,
  jobId: string,
  onEvent: (event: Record<string, unknown>) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${apiBase(settings)}/jobs/${encodeURIComponent(jobId)}/stream`, {
    method: "GET",
    signal,
  });
  await readNdjsonStream(response, onEvent);
}

export async function startGroundingJob(
  settings: Settings,
  payload: {
    workspaceId?: string | null;
    title?: string;
    images: ImageRecord[];
    config: GroundingRunConfig;
  },
): Promise<JobSummary> {
  return requestAPI<JobSummary>(
    settings,
    "/jobs/grounding",
    {
      method: "POST",
      body: JSON.stringify({
        workspace_id: payload.workspaceId || undefined,
        title: payload.title || undefined,
        items: payload.images.map((im) => ({
          image_id: im.id,
          image_name: im.name,
          image: im.src,
          image_width: im.width,
          image_height: im.height,
          color_offset: im.elements.length,
        })),
        query_types: payload.config.queryTypes?.length ? payload.config.queryTypes : undefined,
        extra_instruction: payload.config.extraInstruction ?? "",
        max_queries: payload.config.maxQueries ?? 24,
        max_turns: payload.config.maxTurns ?? 12,
        max_cost_cny: payload.config.maxCostCny ?? 1.0,
        enable_sam2: payload.config.enableSam2 ?? true,
        enable_segment_image: payload.config.enableSegmentImage ?? true,
        enable_code_exec: payload.config.enableCodeExec ?? true,
        enable_vlm_polygon: payload.config.enableVlmPolygon ?? true,
        enable_crop_zoom: payload.config.enableCropZoom ?? true,
        enable_image_tools: payload.config.enableImageTools ?? true,
        enable_visual_inspect: payload.config.enableVisualInspect ?? true,
        enable_independent_verify: payload.config.enableIndependentVerify ?? false,
        verifier_model: payload.config.verifierModel || settings.verifierModel || undefined,
        base_url: settings.refdetUrl || undefined,
        api_key: settings.refdetApiKey || undefined,
        model: payload.config.model || settings.refdetModel || undefined,
        sam2_url: settings.samUrl || undefined,
        segment_image_url: settings.segmentImageUrl || undefined,
      }),
    },
    30000,
  );
}

export async function startQuestionDetJob(
  settings: Settings,
  payload: {
    workspaceId?: string | null;
    documentName: string;
    pages: ImageRecord[];
    policy: QuestionDetPolicy;
    extraInstruction?: string;
    maxRepairTurns?: number;
    concurrency?: number;
    maxCostCny?: number;
    alwaysVerifyPageBoundaries?: boolean;
    enablePixelAudit?: boolean;
    model?: string;
    verifierModel?: string;
  },
): Promise<JobSummary> {
  return requestAPI<JobSummary>(
    settings,
    "/jobs/question-det",
    {
      method: "POST",
      body: JSON.stringify({
        workspace_id: payload.workspaceId || undefined,
        document_name: payload.documentName || "多页试卷框题",
        pages: payload.pages.map((im) => ({
          id: im.id,
          name: im.name,
          image: im.src,
          image_width: im.width,
          image_height: im.height,
        })),
        policy: payload.policy,
        extra_instruction: payload.extraInstruction ?? "",
        max_repair_turns: payload.maxRepairTurns ?? 1,
        concurrency: payload.concurrency ?? 2,
        max_cost_cny: payload.maxCostCny ?? 3.0,
        always_verify_page_boundaries: payload.alwaysVerifyPageBoundaries ?? false,
        enable_pixel_audit: payload.enablePixelAudit ?? true,
        verifier_model: payload.verifierModel || settings.verifierModel || undefined,
        base_url: settings.refdetUrl || undefined,
        api_key: settings.refdetApiKey || undefined,
        model: payload.model || settings.refdetModel || undefined,
      }),
    },
    30000,
  );
}
