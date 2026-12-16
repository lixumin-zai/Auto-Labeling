import type { ProjectTask, Settings } from "../types/common";
import type {
  ABDiffReport,
  BatchEvalSummary,
  EvalProfile,
  EvalReport,
  EvalReportSummary,
} from "../types/eval";
import type { JobSummary } from "../types/jobs";
import { apiBase, requestAPI } from "./client";

export type RunAutoEvalParams = {
  workspace_id?: string | null;
  target_path?: string | null;
  gt_path?: string | null;
  task?: "auto" | ProjectTask;
  profile?: EvalProfile;
  enable_vlm?: boolean;
  base_url?: string | null;
  api_key?: string | null;
  judge_model?: string | null;
  max_cost_cny?: number;
  generate_evidence?: boolean;
};

export async function listEvalReports(
  settings: Settings,
  task?: ProjectTask,
): Promise<EvalReportSummary[]> {
  const qs = task ? `?task=${encodeURIComponent(task)}` : "";
  const data = await requestAPI<{ reports: EvalReportSummary[] }>(
    settings,
    `/eval/reports${qs}`,
    { method: "GET" },
    15000,
  );
  return data.reports ?? [];
}

export async function getEvalReportDetail(
  settings: Settings,
  evalId: string,
): Promise<{ summary: EvalReportSummary; report: EvalReport }> {
  return requestAPI<{ summary: EvalReportSummary; report: EvalReport }>(
    settings,
    `/eval/reports/${encodeURIComponent(evalId)}`,
    { method: "GET" },
    30000,
  );
}

export async function deleteEvalReport(settings: Settings, evalId: string): Promise<void> {
  await requestAPI(
    settings,
    `/eval/reports/${encodeURIComponent(evalId)}`,
    { method: "DELETE" },
    15000,
  );
}

export async function runAutoEvalSync(
  settings: Settings,
  params: RunAutoEvalParams,
): Promise<{ summary: EvalReportSummary; report: EvalReport; eval_cost_cny: number }> {
  return requestAPI(
    settings,
    "/eval/run",
    {
      method: "POST",
      body: JSON.stringify(params),
    },
    180000,
  );
}

export async function createAutoEvalJob(
  settings: Settings,
  params: RunAutoEvalParams,
): Promise<JobSummary> {
  return requestAPI<JobSummary>(
    settings,
    "/jobs/auto-eval",
    {
      method: "POST",
      body: JSON.stringify(params),
    },
    30000,
  );
}

export async function compareEvalReports(
  settings: Settings,
  evalIdA: string,
  evalIdB: string,
  labelA = "Baseline (A)",
  labelB = "Candidate (B)",
): Promise<ABDiffReport> {
  return requestAPI<ABDiffReport>(
    settings,
    "/eval/compare",
    {
      method: "POST",
      body: JSON.stringify({
        eval_id_a: evalIdA,
        eval_id_b: evalIdB,
        label_a: labelA,
        label_b: labelB,
      }),
    },
    30000,
  );
}

export async function summarizeBatchEvals(
  settings: Settings,
  evalIds: string[],
): Promise<BatchEvalSummary> {
  return requestAPI<BatchEvalSummary>(
    settings,
    "/eval/batch-summary",
    {
      method: "POST",
      body: JSON.stringify({ eval_ids: evalIds }),
    },
    30000,
  );
}

export function evalHtmlUrl(settings: Settings, evalId: string): string {
  return `${apiBase(settings)}/eval/reports/${encodeURIComponent(evalId)}/html`;
}

export function evalEvidenceUrl(settings: Settings, urlOrPath: string): string {
  if (urlOrPath.startsWith("http://") || urlOrPath.startsWith("https://")) return urlOrPath;
  const trimmed = urlOrPath.startsWith("/api/") ? urlOrPath.slice(4) : urlOrPath;
  return `${apiBase(settings)}${trimmed.startsWith("/") ? trimmed : `/${trimmed}`}`;
}
