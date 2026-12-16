import type { AppView } from "./common";

export type JobTask = AppView;
export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export type JobSummary = {
  id: string;
  task: JobTask;
  workspace_id?: string | null;
  title: string;
  status: JobStatus;
  progress: number;
  stage: string;
  cost_cny: number;
  error?: string | null;
  created_at: string;
  updated_at: string;
  finished_at?: string | null;
};

export type JobDetail = JobSummary & {
  config: Record<string, unknown>;
  events: Record<string, unknown>[];
  result?: Record<string, unknown> | null;
};
