import type {
  BatchPredictionResponse,
  ChatAssistantResponse,
  ChatStatusResponse,
  DatasetStatsResponse,
  EvaluationResponse,
  FoodRSLProfile,
  FoodValidatorEvalResponse,
  HealthResponse,
  LocalizationEvalResponse,
  PredictionResponse,
  ReviewQueueItem,
  ReviewQueueResponse,
  RSLSimulateResponse,
  StorageObservationsResponse,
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
  mcSamples = 0,
  foodCategory = "generic",
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("file", file);
  if (tAmbCelsius !== null) {
    form.append("t_amb", String(tAmbCelsius));
  }
  form.append("explain", String(explain));
  form.append("faithfulness", String(faithfulness));
  if (mcSamples >= 2) {
    form.append("mc_samples", String(mcSamples));
  }
  if (foodCategory && foodCategory !== "generic") {
    form.append("food_category", foodCategory);
  }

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
  foodCategory = "generic",
): Promise<BatchPredictionResponse> {
  const form = new FormData();
  for (const file of files) {
    form.append("files", file);
  }
  if (tAmbCelsius !== null) {
    form.append("t_amb", String(tAmbCelsius));
  }
  form.append("explain", "false");
  if (foodCategory && foodCategory !== "generic") {
    form.append("food_category", foodCategory);
  }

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
  foodCategory = "generic",
): Promise<RSLSimulateResponse> {
  const res = await fetch(`${API_BASE}/api/rsl/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      fused_probs: fusedProbs,
      t_amb_celsius: tAmbCelsius,
      food_category: foodCategory,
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

export async function fetchExternalEvaluation(): Promise<EvaluationResponse> {
  const res = await fetch(`${API_BASE}/api/evaluation/external`);
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as EvaluationResponse;
}

export async function fetchFoodValidatorEvaluation(): Promise<FoodValidatorEvalResponse> {
  const res = await fetch(`${API_BASE}/api/evaluation/food-validator`);
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as FoodValidatorEvalResponse;
}

export async function evaluateLocalizationBoxes(
  file: File,
  boxes: number[][],
  threshold = 0.5,
  foodCategory = "generic",
  saveAnnotation = false,
): Promise<LocalizationEvalResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("boxes_json", JSON.stringify(boxes));
  form.append("normalized", "true");
  form.append("threshold", String(threshold));
  form.append("food_category", foodCategory);
  form.append("save_annotation", String(saveAnnotation));
  const res = await fetch(`${API_BASE}/api/localization/evaluate`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as LocalizationEvalResponse;
}

export async function fetchRslProfiles(): Promise<{ profiles: Record<string, FoodRSLProfile>; validation_notice: string }> {
  const res = await fetch(`${API_BASE}/api/rsl/profiles`);
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as { profiles: Record<string, FoodRSLProfile>; validation_notice: string };
}

export async function fetchRslObservations(): Promise<StorageObservationsResponse> {
  const res = await fetch(`${API_BASE}/api/rsl/observations`);
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as StorageObservationsResponse;
}

export async function submitRslObservation(payload: {
  specimen_id: string;
  food_category: string;
  predicted_stage: number;
  p_spoil: number;
  storage_temp_celsius: number;
  observed_remaining_hours: number;
  endpoint_definition: string;
  observer_id: string;
  notes: string;
}): Promise<{ status: string }> {
  const res = await fetch(`${API_BASE}/api/rsl/observations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as { status: string };
}

export async function trainRslRegressor(): Promise<Record<string, unknown>> {
  const res = await fetch(`${API_BASE}/api/rsl/train-regressor`, { method: "POST" });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as Record<string, unknown>;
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

export async function fetchChatStatus(): Promise<ChatStatusResponse> {
  const res = await fetch(`${API_BASE}/api/chat/status`);
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as ChatStatusResponse;
}

export async function sendChatQuestion(payload: {
  question: string;
  prediction_payload?: Record<string, unknown> | null;
  history?: Array<{ role: string; content: string }>;
  model_name?: string | null;
  use_ollama?: boolean;
}): Promise<ChatAssistantResponse> {
  const res = await fetch(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as ChatAssistantResponse;
}
