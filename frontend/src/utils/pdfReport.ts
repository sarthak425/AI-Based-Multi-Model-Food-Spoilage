/**
 * Client-side PDF Prediction Report generator (Section 7.2).
 * Renders an academic report containing images, per-model predictions,
 * ensemble comparison, Grad-CAM++, RSL assumptions, and safety disclaimers.
 */

import { jsPDF } from "jspdf";
import type { PredictionResponse } from "../types/api";

function safeImageAdd(doc: jsPDF, dataUrl: string | null | undefined, x: number, y: number, w: number, h: number): void {
  if (!dataUrl || !dataUrl.startsWith("data:image/")) return;
  try {
    doc.addImage(dataUrl, "PNG", x, y, w, h);
  } catch {
    // Graceful skip in headless test/jsdom environments or invalid blobs
  }
}

export function buildPredictionPdfDocument(
  prediction: PredictionResponse,
  timestampIso = new Date().toISOString(),
): jsPDF {
  if (prediction.food_accepted === false || prediction.predicted_stage === null) {
    throw new Error("Rejected or uncertain images cannot be exported as freshness reports.");
  }
  const doc = new jsPDF({ unit: "mm", format: "a4" });
  const pageW = doc.internal.pageSize.getWidth();
  let y = 14;

  // Header
  doc.setFillColor(15, 107, 71);
  doc.rect(0, 0, pageW, 24, "F");
  doc.setTextColor(255, 255, 255);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(13);
  doc.text("AI-Based Multi-Model Food Spoilage Detection (v0.2.0)", 14, 11);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  doc.text("Software-Only RGB Visual Spoilage, Uncertainty & Explainability Report", 14, 18);

  doc.setTextColor(18, 28, 23);
  y = 32;
  doc.setFontSize(9);
  doc.text(`Sample File: ${prediction.filename}   |   Report Generated: ${timestampIso}`, 14, y);
  y += 5;
  doc.text(
    `Mode: ${prediction.models_trained ? "Trained Checkpoints" : "Untrained Demo"}   |   Calibrated: ${prediction.calibrated ? "Yes" : "No"}`,
    14,
    y,
  );
  y += 7;

  // Main Ensemble Verdict & Confidence vs Uncertainty
  doc.setDrawColor(210, 220, 214);
  doc.setFillColor(244, 248, 245);
  doc.roundedRect(14, y, pageW - 28, 26, 2, 2, "FD");
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.text(`Dynamic Ensemble Prediction: Stage ${prediction.predicted_stage} — ${prediction.predicted_label ?? ""}`, 18, y + 7);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  const topConf = prediction.top_confidence ?? 0;
  const fusedEnt = prediction.fused_entropy_bits ?? 0;
  const normUnc =
    prediction.normalized_uncertainty !== undefined && prediction.normalized_uncertainty !== null
      ? `${(prediction.normalized_uncertainty * 100).toFixed(1)}%`
      : `${((fusedEnt / 2.0) * 100).toFixed(1)}%`;
  doc.text(
    `Top-Class Confidence: ${(topConf * 100).toFixed(2)}%   |   Shannon Entropy: ${fusedEnt.toFixed(4)} bits (${normUnc} normalized)`,
    18,
    y + 13.5,
  );
  doc.text(
    `Manual Review Flag: ${prediction.review_required ? "YES — REVIEW RECOMMENDED" : "No"} (${prediction.review_reason})`,
    18,
    y + 19.5,
  );
  y += 32;

  // Visuals: Original + Ensemble Grad-CAM++ + 3 Backbones
  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  doc.text("RGB Input & Grad-CAM++ Attribution Maps (Explanatory Aid Only)", 14, y);
  y += 4;

  const imgBoxW = 34;
  const imgBoxH = 34;
  const gap = 3.5;
  const entries: Array<{ label: string; url: string | null | undefined }> = [
    { label: "Uploaded Input", url: prediction.visualizations.input_rgb },
    ...Object.entries(prediction.visualizations.overlays_by_model || {}).map(([name, url]) => ({
      label: name,
      url,
    })),
    { label: "Ensemble Cam++", url: prediction.visualizations.ensemble_overlay },
  ];
  entries.slice(0, 5).forEach((item, idx) => {
    const x = 14 + idx * (imgBoxW + gap);
    safeImageAdd(doc, item.url, x, y, imgBoxW, imgBoxH);
    doc.setFontSize(7.5);
    doc.setFont("helvetica", "normal");
    doc.text(item.label, x, y + imgBoxH + 4);
  });
  y += imgBoxH + 10;

  // Individual Model Results vs Equal-Weight & Dynamic Fusion Comparison
  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  doc.text("Individual Model Outputs & Fusion Comparison", 14, y);
  y += 5;
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);

  for (const name of Object.keys(prediction.dynamic_weights)) {
    const st = prediction.individual_predicted_stages[name];
    const probs = Object.values(prediction.individual_probabilities[name] || {});
    const conf = probs.length > 0 ? Math.max(...probs) : 0;
    const ent = prediction.entropies_bits[name] ?? 0;
    const wt = prediction.dynamic_weights[name] ?? 0;
    doc.text(
      `• ${name}: Stage ${st} | Confidence ${(conf * 100).toFixed(1)}% | Entropy ${ent.toFixed(3)} bits | Dynamic Weight ${(wt * 100).toFixed(2)}%`,
      16,
      y,
    );
    y += 4.8;
  }

  if (prediction.equal_weight_prediction) {
    const eq = prediction.equal_weight_prediction;
    doc.text(
      `• Equal-Weight Baseline: Stage ${eq.predicted_stage} (${eq.predicted_label}) | Confidence ${(eq.top_confidence * 100).toFixed(2)}% | Agree with Dynamic: ${prediction.ensemble_comparison?.methods_agree ? "Yes" : "No"}`,
      16,
      y,
    );
    y += 6;
  } else {
    y += 2;
  }

  // Class Probability Breakdown
  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  doc.text("Fused Four-Stage Probabilities & Remaining Shelf-Life (RSL)", 14, y);
  y += 5;
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  const probLine = Object.entries(prediction.fused_probabilities)
    .map(([lbl, p]) => `${lbl}: ${(p * 100).toFixed(1)}%`)
    .join("   |   ");
  const probWrapped = doc.splitTextToSize(probLine, pageW - 28);
  doc.text(probWrapped, 14, y);
  y += probWrapped.length * 4.5 + 3;

  if (prediction.mc_dropout) {
    const mc = prediction.mc_dropout;
    doc.text(
      `MC Dropout Uncertainty (T=${mc.mc_samples}): Predictive Entropy ${mc.predictive_entropy_bits.toFixed(4)}b | Aleatoric ${mc.aleatoric_expected_entropy_bits.toFixed(4)}b | Epistemic MI ${mc.epistemic_mutual_information_bits.toFixed(4)}b`,
      14,
      y,
    );
    y += 5;
  }

  if (prediction.rsl_hours !== null && prediction.t_amb_celsius !== null) {
    const days = prediction.rsl_days ?? prediction.rsl_hours / 24.0;
    doc.setFont("helvetica", "bold");
    doc.text(
      `RSL Estimate: ${prediction.rsl_hours.toFixed(1)} hours (${days.toFixed(2)} days) @ Manual T_amb = ${prediction.t_amb_celsius.toFixed(1)} C — HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED`,
      14,
      y,
    );
    y += 5;
    doc.setFont("helvetica", "normal");
    if (prediction.rsl_assumptions) {
      const a = prediction.rsl_assumptions;
      doc.text(
        `Formula: ${a.formula}  |  Stage Base=${a.rsl_base_stage_hours}h, p_spoil=${a.p_spoil.toFixed(3)}, Q10=${a.q10}, T_ref=${a.t_ref_celsius} C, Factor=${a.temperature_factor.toFixed(3)}x`,
        14,
        y,
      );
      y += 5;
    }
  } else {
    doc.text("RSL Estimate: Skipped (no manual ambient temperature entered — visual-only classification).", 14, y);
    y += 5;
  }

  // Disclaimers footer box
  y = Math.max(y + 4, 240);
  if (y > 268) {
    doc.addPage();
    y = 20;
  }
  doc.setDrawColor(239, 68, 68);
  doc.setFillColor(254, 242, 242);
  doc.roundedRect(14, y, pageW - 28, 30, 2, 2, "FD");
  doc.setFont("helvetica", "bold");
  doc.setFontSize(8.5);
  doc.setTextColor(153, 27, 27);
  doc.text("Scientific, Grad-CAM++ & Food-Safety Disclaimers", 17, y + 6);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(7.5);
  const discLines = doc.splitTextToSize(
    `${prediction.safety_disclaimer} ${prediction.heatmap_legend?.explanation_disclaimer ?? "Grad-CAM++ maps are explanatory aids, not confirmed biological spoilage boundaries."}`,
    pageW - 34,
  );
  doc.text(discLines, 17, y + 11);

  return doc;
}

export function downloadPredictionPdf(prediction: PredictionResponse, timestampIso?: string): void {
  const doc = buildPredictionPdfDocument(prediction, timestampIso);
  const cleanName = (prediction.filename || "sample").replace(/[^a-zA-Z0-9._-]/g, "_");
  doc.save(`SpoilSense_v0.2.0_${cleanName}.pdf`);
}
