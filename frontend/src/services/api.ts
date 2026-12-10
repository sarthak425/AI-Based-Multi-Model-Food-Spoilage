import type {
  BatchPredictionResponse,
  DatasetStatsResponse,
  EvaluationResponse,
  HealthResponse,
  PredictionResponse,
  ReviewQueueItem,
  ReviewQueueResponse,
  RSLSimulateResponse,
} from "../types/api";

export const API_BASE = (import.meta.env.VITE_API_URL as string | undefined) ?? "";

async function parseError(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string; message?: string };
    return data.detail ?? data.message ?? `HTTP ${res.status}`;
  } catch {
    return `HTTP ${res.status} ${res.statusText}`;
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as HealthResponse;
}

export async function predictSpoilage(
  file: File,
  tAmbCelsius: number | null,
  explain: boolean,
  faithfulness = false,
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("file", file);
  if (tAmbCelsius !== null) {
    form.append("t_amb", String(tAmbCelsius));
  }
  form.append("explain", String(explain));
  form.append("faithfulness", String(faithfulness));

  const res = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as PredictionResponse;
}

export async function predictBatchSpoilage(
  files: File[],
  tAmbCelsius: number | null,
): Promise<BatchPredictionResponse> {
  const form = new FormData();
  for (const file of files) {
    form.append("files", file);
  }
  if (tAmbCelsius !== null) {
    form.append("t_amb", String(tAmbCelsius));
  }
  form.append("explain", "false");

  const res = await fetch(`${API_BASE}/api/predict/batch`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as BatchPredictionResponse;
}

export async function simulateRsl(
  fusedProbs: number[],
  tAmbCelsius: number,
): Promise<RSLSimulateResponse> {
  const res = await fetch(`${API_BASE}/api/rsl/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      fused_probs: fusedProbs,
      t_amb_celsius: tAmbCelsius,
    }),
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as RSLSimulateResponse;
}

export async function fetchEvaluation(): Promise<EvaluationResponse> {
  const res = await fetch(`${API_BASE}/api/evaluation`);
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as EvaluationResponse;
}

export async function fetchDatasetStats(): Promise<DatasetStatsResponse> {
  const res = await fetch(`${API_BASE}/api/dataset-stats`);
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as DatasetStatsResponse;
}

export async function fetchReviewQueue(
  status = "all",
  reason = "all",
  limit = 40,
  offset = 0,
): Promise<ReviewQueueResponse> {
  const params = new URLSearchParams({
    status,
    reason,
    limit: String(limit),
    offset: String(offset),
  });
  const res = await fetch(`${API_BASE}/api/review-queue?${params.toString()}`);
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as ReviewQueueResponse;
}

export async function submitManualReview(payload: {
  image_id: string;
  reviewed_stage_label: number;
  reviewer_id: string;
  review_notes: string;
}): Promise<{ status: string; record: Partial<ReviewQueueItem> }> {
  const res = await fetch(`${API_BASE}/api/review-queue/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as { status: string; record: Partial<ReviewQueueItem> };
}
