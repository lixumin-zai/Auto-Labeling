import type { CostSummary } from "./common";
import type { EvalReport } from "./eval";
import type { Project } from "./grounding";

export type BenchmarkModel = "codex" | "doubao" | "gemini";
export type BenchmarkResult = {
  model: BenchmarkModel;
  model_label: string;
  index: number;
  subject: string;
  score: number;
  grade: string;
  gate_decision: string;
  stop_reason: string;
  duration_sec: number;
  cost_cny: number | null;
  query_count: number;
  element_count: number;
  agent_turns: number | null;
  repair_count: number;
  render_and_verify_count: number;
  successful_render_and_verify_count: number;
  visual_inspected: boolean;
  severity_counts: Record<string, number>;
  observation: string;
  preview: string;
  evidence: string;
  trace: string;
  project: string;
  annotations: string;
  workspace_id?: string;
  image_id?: string;
  eval_id?: string;
};
export type BenchmarkSummary = {
  model: BenchmarkModel;
  label: string;
  count: number;
  mean_score: number;
  pass_count: number;
  cost_cny: number | null;
  final_visual_inspected: number;
};
export type BenchmarkCatalog = {
  source_url: string;
  image_count: number;
  result_count: number;
  methodology: string[];
  summary: BenchmarkSummary[];
  results: BenchmarkResult[];
};
export type BenchmarkExecution = {
  turn: number;
  note: string;
  duration_ms?: number;
  cost?: number;
  tools: Array<{ name: string; [key: string]: unknown }>;
};
export type BenchmarkDetail = {
  project: Project;
  execution: BenchmarkExecution[];
  usage: CostSummary | null;
  report: EvalReport;
};
