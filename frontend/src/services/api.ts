import type {
  EvaluationResponse,
  HealthResponse,
  PredictionResponse,
  RSLSimulateResponse,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined) ?? "";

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
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("file", file);
  if (tAmbCelsius !== null) {
    form.append("t_amb", String(tAmbCelsius));
  }
  form.append("explain", String(explain));

  const res = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as PredictionResponse;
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
