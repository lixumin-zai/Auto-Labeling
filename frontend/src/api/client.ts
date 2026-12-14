import type { HealthInfo, ModelCatalog, ProjectTask, Settings } from "../types/common";

export const defaultSettings: Settings = {
  apiUrl: "/api",
  samUrl: "",
  segmentImageUrl: "",
  refdetUrl: "",
  refdetApiKey: "",
  refdetModel: "",
  verifierModel: "",
  syncEnabled: true,
};

export const DEFAULT_MODEL_CATALOG: ModelCatalog = {
  default_model: "doubao-seed-2-1-pro-260915",
  usd_to_cny_rate: 6.7,
  currency: "CNY",
  models: [
    {
      id: "doubao-seed-2-1-pro-260915",
      label: "豆包 Seed 2.1 Pro",
      provider: "火山引擎 / Doubao",
      capabilities: "全模态 · 视觉工具调用",
      context_window: "256K",
      max_output: "32K",
      native_currency: "CNY",
      native_input_per_m: 4.8,
      native_output_per_m: 24.0,
      native_cache_hit_per_m: 1.2,
      usd_to_cny_rate: 6.7,
      pricing: { input_per_m: 4.8, output_per_m: 24.0, cache_hit_per_m: 1.2, currency: "CNY" },
      is_default: true,
    },
    {
      id: "gemini-4-hydrogen",
      label: "Gemini 4 Hydrogen",
      provider: "Google / Gemini",
      capabilities: "全模态",
      context_window: "1M",
      max_output: "64K",
      native_currency: "USD",
      native_input_per_m: 1.05,
      native_output_per_m: 5.25,
      native_cache_hit_per_m: 0.053,
      usd_to_cny_rate: 6.7,
      pricing: { input_per_m: 7.035, output_per_m: 35.175, cache_hit_per_m: 0.3551, currency: "CNY" },
      is_default: false,
    },
  ],
};

export function getSettings(task: ProjectTask): Settings {
  try {
    const raw =
      localStorage.getItem(`grounding-settings:${task}`) ??
      localStorage.getItem("grounding-settings") ??
      "{}";
    const merged: Settings = { ...defaultSettings, ...JSON.parse(raw) };
    if (!merged.refdetUrl && merged.refdetModel === "gpt-4o") {
      merged.refdetModel = "";
    }
    return merged;
  } catch {
    return defaultSettings;
  }
}

export function saveSettings(task: ProjectTask, settings: Settings): void {
  localStorage.setItem(`grounding-settings:${task}`, JSON.stringify(settings));
}

export function apiBase(settings: Settings): string {
  return (settings.apiUrl || "/api").replace(/\/$/, "");
}

export async function checkResponse(response: Response): Promise<void> {
  if (response.ok) return;
  const body = await response.json().catch(() => null);
  const detail = body?.detail;
  if (Array.isArray(detail)) {
    throw new Error(
      detail
        .map((issue: { loc?: string[]; msg?: string }) => `${issue.loc?.slice(1).join(".") ?? ""} ${issue.msg ?? ""}`)
        .join(" · "),
    );
  }
  throw new Error(typeof detail === "string" ? detail : `服务请求失败 (${response.status})`);
}

export async function requestAPI<T = any>(
  settings: Settings,
  path: string,
  init?: RequestInit,
  timeoutMs = 90000,
): Promise<T> {
  const response = await fetch(`${apiBase(settings)}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof Blob || init?.body instanceof ArrayBuffer || init?.body instanceof File
        ? {}
        : { "Content-Type": "application/json" }),
      ...init?.headers,
    },
    signal: init?.signal ?? AbortSignal.timeout(timeoutMs),
  });
  await checkResponse(response);
  return response.json() as Promise<T>;
}

export async function fetchHealth(settings: Settings): Promise<HealthInfo> {
  return requestAPI<HealthInfo>(settings, "/health", { method: "GET" }, 8000);
}

export async function fetchModelCatalog(settings: Settings): Promise<ModelCatalog> {
  try {
    const body = await requestAPI<ModelCatalog>(settings, "/models", { method: "GET" }, 10000);
    return Array.isArray(body.models) && body.models.length ? body : DEFAULT_MODEL_CATALOG;
  } catch {
    return DEFAULT_MODEL_CATALOG;
  }
}

export async function readNdjsonStream<T extends Record<string, unknown>>(
  response: Response,
  onEvent: (event: T) => void,
): Promise<void> {
  await checkResponse(response);
  if (!response.body) {
    throw new Error("当前浏览器不支持流式响应");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  const parseLine = (line: string) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    onEvent(JSON.parse(trimmed) as T);
  };
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl = buffer.indexOf("\n");
      while (nl !== -1) {
        parseLine(buffer.slice(0, nl));
        buffer = buffer.slice(nl + 1);
        nl = buffer.indexOf("\n");
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) parseLine(buffer);
  } catch (err) {
    await reader.cancel().catch(() => undefined);
    throw err;
  } finally {
    reader.releaseLock();
  }
}
