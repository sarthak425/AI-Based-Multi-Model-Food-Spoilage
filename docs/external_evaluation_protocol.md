# External Dataset Evaluation Protocol (Section 3.7 Safeguards)

> **Purpose:** Prepare clean, uncontaminated validation when independent external food datasets or user-collected smartphone photos are added in future work, **without** mixing external images into `FruQ-DB` training partitions.

## Mandatory Acceptance Checklist
1. **Verified Provenance:** Record dataset name, direct source URL / DOI, author citation, download date, and explicit open license (`CC BY 4.0`, `CC0`, `MIT`, etc.).
2. **Written Rubric Alignment:** Reconcile native external categories strictly against [docs/annotation_protocol.md](annotation_protocol.md) Stages 0–3, preserving original `raw_label` in an isolated manifest (e.g., `data/manifests/external_eval_manifest.csv`).
3. **Cross-Dataset Leakage Screening:** Before running evaluation, verify zero exact `sha256` matches and check near-duplicate `dHash` distances against `data/manifests/splits.csv` `train` partition.
4. **Separate Held-Out Reporting:** Never merge external test data into `FruQ-DB` training weights when reporting zero-shot domain generalization metrics. Report per-food-category Accuracy, Macro-F1, ECE, and Manual-Review abstention rate side-by-side with internal `FruQ-DB` test results.
