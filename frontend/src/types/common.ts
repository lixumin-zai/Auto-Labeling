export type Point = { x: number; y: number };

export type ProjectTask = "grounding" | "question-det";
export type AppView = ProjectTask | "auto-eval" | "batch-results";

export type PricingConfig = {
  input_per_m: number;
  output_per_m: number;
  cache_hit_per_m: number;
  currency: string;
};

export type TokenUsage = {
  stage: string;
  model: string;
  prompt_tokens: number;
  uncached_input_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  input_cost: number;
  cache_hit_cost: number;
  output_cost: number;
  total_cost: number;
};

export type CostSummary = {
  currency: string;
  pricing: PricingConfig;
  total_calls: number;
  prompt_tokens: number;
  uncached_input_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  input_cost: number;
  cache_hit_cost: number;
  output_cost: number;
  total_cost: number;
  calls: TokenUsage[];
};

export type AssetRecord = {
  id: string;
  sha256: string;
  name: string;
  mime: string;
  width: number;
  height: number;
  size_bytes: number;
  url: string;
  thumb_url: string;
  created_at: string;
};

export type WorkspaceSummary = {
  id: string;
  task: ProjectTask;
  name: string;
  item_count: number;
  done_count: number;
  annotation_count: number;
  relation_count: number;
  cover_url?: string | null;
  version: number;
  meta: Record<string, unknown>;
  created_at: string;
  updated_at: string;
};

export type Settings = {
  apiUrl: string;
  samUrl: string;
  segmentImageUrl: string;
  refdetUrl: string;
  refdetApiKey: string;
  refdetModel: string;
  verifierModel: string;
  syncEnabled: boolean;
};

export type HealthInfo = {
  status: string;
  version: string;
  sam_configured: boolean;
  segment_image_configured: boolean;
  doubao_grounding_configured: boolean;
  refdet_configured: boolean;
  question_det_configured: boolean;
  default_model: string;
  qdet_default_model: string;
  usd_to_cny_rate: number;
  pricing: PricingConfig;
  storage: string;
  asset_storage: string;
  pdf_import_available: boolean;
};

export type ModelPreset = {
  id: string;
  label: string;
  provider: string;
  capabilities: string;
  context_window: string;
  max_output: string;
  native_currency: "CNY" | "USD";
  native_input_per_m: number;
  native_output_per_m: number;
  native_cache_hit_per_m: number;
  usd_to_cny_rate: number;
  pricing: PricingConfig;
  is_default: boolean;
};

export type ModelCatalog = {
  default_model: string;
  usd_to_cny_rate: number;
  currency: string;
  models: ModelPreset[];
};

export type SaveStatus = "saved" | "saving" | "local" | "error" | "sync-error";

export type ToastMessage = {
  id: string;
  tone: "info" | "success" | "warning" | "error";
  text: string;
};

export const COLORS = [
  "#0f766e",
  "#d97706",
  "#4f46e5",
  "#0284c7",
  "#db2777",
  "#ea580c",
  "#65a30d",
  "#7c3aed",
];

export function uid(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c) => {
    const r = (Math.random() * 16) | 0;
    return (c === "x" ? r : (r & 0x3) | 0x8).toString(16);
  });
}

export function mergeCostSummaries(
  prev: CostSummary | null | undefined,
  next: CostSummary,
): CostSummary {
  if (!prev) return next;
  const round6 = (n: number) => Math.round(n * 1e6) / 1e6;
  return {
    currency: next.currency || prev.currency,
    pricing: next.pricing || prev.pricing,
    total_calls: prev.total_calls + next.total_calls,
    prompt_tokens: prev.prompt_tokens + next.prompt_tokens,
    uncached_input_tokens: prev.uncached_input_tokens + next.uncached_input_tokens,
    cached_tokens: prev.cached_tokens + next.cached_tokens,
    completion_tokens: prev.completion_tokens + next.completion_tokens,
    total_tokens: prev.total_tokens + next.total_tokens,
    input_cost: round6(prev.input_cost + next.input_cost),
    cache_hit_cost: round6(prev.cache_hit_cost + next.cache_hit_cost),
    output_cost: round6(prev.output_cost + next.output_cost),
    total_cost: round6(prev.total_cost + next.total_cost),
    calls: [...(prev.calls ?? []), ...(next.calls ?? [])],
  };
}
