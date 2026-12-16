import type { Settings } from "../types/common";
import type { BenchmarkCatalog, BenchmarkDetail, BenchmarkModel } from "../types/benchmark";
import { apiBase, requestAPI } from "./client";

export function getBenchmark(settings: Settings, signal?: AbortSignal) {
  return requestAPI<BenchmarkCatalog>(settings, "/benchmarks/feishu", { signal });
}

export function getBenchmarkResult(settings: Settings, model: BenchmarkModel, index: number, signal?: AbortSignal) {
  return requestAPI<BenchmarkDetail>(settings, `/benchmarks/feishu/results/${model}/${index}`, { signal });
}

export function benchmarkFile(settings: Settings, path: string) {
  return `${apiBase(settings)}/benchmarks/feishu/files/${path.split("/").map(encodeURIComponent).join("/")}`;
}
