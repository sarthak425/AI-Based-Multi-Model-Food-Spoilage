/**
 * LocalStorage persistence for Prediction History (no database required by architecture).
 */

import type { PredictionResponse } from "../types/api";

export interface PredictionHistoryEntry {
  id: string;
  createdAtIso: string;
  thumbnailDataUrl: string;
  prediction: PredictionResponse;
}

const STORAGE_KEY = "spoilsense_prediction_history_v020";
const MAX_ENTRIES = 50;

export function loadPredictionHistory(): PredictionHistoryEntry[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    return Array.isArray(parsed) ? (parsed as PredictionHistoryEntry[]) : [];
  } catch {
    return [];
  }
}

export function savePredictionHistory(entries: PredictionHistoryEntry[]): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(entries.slice(0, MAX_ENTRIES)));
  } catch {
    // Drop oldest entries cleanly if browser storage quota is tight
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(entries.slice(0, 12)));
    } catch {
      // Ignore unrecoverable storage quota limits
    }
  }
}

export function appendHistoryEntry(prediction: PredictionResponse): PredictionHistoryEntry[] {
  // Never store non-food rejected or uncertain gate outcomes in freshness prediction history
  if (prediction.food_accepted === false || prediction.predicted_stage === null) {
    return loadPredictionHistory();
  }
  const entry: PredictionHistoryEntry = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    createdAtIso: new Date().toISOString(),
    thumbnailDataUrl: prediction.visualizations?.input_rgb || "",
    prediction,
  };
  const next = [entry, ...loadPredictionHistory()].slice(0, MAX_ENTRIES);
  savePredictionHistory(next);
  return next;
}

export function deleteHistoryEntry(id: string): PredictionHistoryEntry[] {
  const next = loadPredictionHistory().filter((item) => item.id !== id);
  savePredictionHistory(next);
  return next;
}

export function clearAllHistory(): PredictionHistoryEntry[] {
  try {
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Ignore storage removal errors
  }
  return [];
}
