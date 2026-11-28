import type { Comparison, Curves, DatasetInfo, Explanation, Features, GlobalExplanation, HistoryItem, MetricReport, ModelList, OverviewData, PredictAll, Prediction } from "../types/api";

const BASE: string = import.meta.env.VITE_API_URL ?? "";

export class ApiError extends Error {
  constructor(public code: string, message: string, public status: number) { super(message); }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(BASE + path, init);
  } catch {
    throw new ApiError("network_error", "Cannot reach the SafeURL-AI backend. Is it running on port 8000?", 0);
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    throw new ApiError(body?.error?.code ?? "http_error",
      body?.error?.message ?? `The backend returned status ${response.status}. Is it running?`, response.status);
  }
  return body as T;
}

const post = <T,>(path: string, data: unknown) =>
  request<T>(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

const query = (params: Record<string, string>) => {
  const search = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== ""));
  return search.size ? `?${search}` : "";
};

export const api = {
  overview: () => request<OverviewData>("/api/overview"),
  models: () => request<ModelList>("/api/models"),
  metrics: () => request<{ profile: string; models: MetricReport[] }>("/api/metrics"),
  modelMetrics: (id: string) => request<MetricReport>(`/api/metrics/${id}`),
  curves: () => request<Curves>("/api/curves"),
  comparison: () => request<Comparison>("/api/comparison"),
  dataset: () => request<DatasetInfo>("/api/dataset"),
  predict: (url: string, model_id: string, save_history: boolean) =>
    post<Prediction>("/api/predict", { url, model_id: model_id || null, save_history }),
  predictAll: (url: string, save_history: boolean) => post<PredictAll>("/api/predict/all", { url, save_history }),
  explain: (url: string, model_id: string) => post<Explanation>("/api/explain", { url, model_id: model_id || null }),
  features: (url: string) => post<Features>("/api/features", { url }),
  globalExplanation: (id: string) => request<GlobalExplanation>(`/api/explain/global/${id}`),
  history: (filters: Record<string, string>) => request<{ total: number; items: HistoryItem[] }>(`/api/history${query(filters)}`),
  clearHistory: () => request<{ deleted: number }>("/api/history", { method: "DELETE" }),
  deleteRecord: (id: number) => request<{ deleted: number }>(`/api/history/${id}`, { method: "DELETE" }),
  exportUrl: (filters: Record<string, string>) => `${BASE}/api/history/export${query(filters)}`,
};
