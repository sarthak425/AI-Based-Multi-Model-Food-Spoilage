# Four-Class Freshness Annotation & Mapping Protocol

> **Software-Only Scope:** All labels in this project describe **visible RGB surface appearance and relative freshness/ripening stage only**. This rubric **never** labels food as microbiologically *"safe"* or *"unsafe"* to eat.

---

## 1. Canonical Four-Stage Freshness Definitions

Every module (`datasets/labeling.py`, `config.py`, `training/trainer.py`, `api/server.py`, and `frontend/`) uses this exact class order:

| Stage Index | Class Name | Freshness Band | Visible RGB Surface Rubric |
|---|---|---|---|
| `0` | `Fresh (80-100%)` | `80–100%` | Uniform natural peel/skin color characteristic of fresh produce; firm surface contour without shriveling; intact sheen/turgor; zero visible mold, ooze, soft rot, or dark necrotic lesions (minor natural stem/calyx marks permitted). |
| `1` | `Consume Soon (50-79%)` | `50–79%` | Early post-harvest maturation or mild surface aging: slight dulling of skin sheen, minor superficial scuffing or early sugar spotting/freckling covering `< 15%` of visible surface, slight edge softening without watery collapse or fungal mycelium. |
| `2` | `Early Spoilage (20-49%)` | `20–49%` | Clear progressive deterioration: localized dark bruising, sunken lesions, skin wrinkling/dehydration, or discoloration spanning `~15–45%` of visible surface; incipient surface breakdown near stem/bruise points without widespread liquefaction or heavy sporulating mold. |
| `3` | `Spoiled (<20%)` | `< 20%` | Advanced spoilage: widespread dark/black rot (`> 45%` visible area), visible white/green/black fungal mold colonies, tissue collapse, exudate/wet rot, or severe shriveling/decay. |

---

## 2. Source Dataset & 3-to-4 Stage Reconciliation (`FruQ-DB`)

- **Primary Dataset:** *Fruit Quality Datasets (`FruQ-DB`)*
- **Source & DOI:** Zenodo (`https://zenodo.org/records/7224690`, `DOI: 10.5281/zenodo.7224690`)
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
- **Native Structure:** `5,647` preprocessed `224 × 224` PNG frames extracted from time-lapse videos across 11 produce varieties (`avocado/kaki`, `banana`, `cucumber`, `grape`, `papaya`, `peach`, `pear`, `pepper`, `strawberry`, `tomato`, `watermelon`), originally grouped into **3 native classes**: `Fresh`, `Mild`, and `Rotten`.

### How Freshness Percentage & Stage 1 vs. Stage 2 Are Assigned

1. **Why Native 3-Class Labels Cannot Be Directly Used as 4 Classes:** `FruQ-DB` collapses `Consume Soon (50–79%)` and `Early Spoilage (20–49%)` into a single `Mild` folder and does not provide continuous percentage measurements or post-harvest storage timestamps in hours.
2. **Reconciliation Protocol (Transparent, Reproducible, Non-Fabricated):**
   - `FruQ-DB/Fresh` → mapped to **Stage 0 (`Fresh (80-100%)`)**, nominal rubric band midpoint `90%`.
   - `FruQ-DB/Rotten` → mapped to **Stage 3 (`Spoiled (<20%)`)**, nominal rubric band midpoint `10%`.
   - `FruQ-DB/Mild` → partitioned into **Stage 1 (`Consume Soon (50-79%)`)** vs. **Stage 2 (`Early Spoilage (20-49%)`)** using a **documented, deterministic sequence/visual progression rule** verified directly on the extracted `FruQ-DB` filenames and visual surface degradation metrics (recorded in `data/manifests/annotation_audit.json` and `master_manifest.csv` with `annotation_source` and `raw_label = "Mild"` preserved).
3. **Human Disagreement & Review Guidelines:**
   - When images are manually audited or collected in future extensions, two annotators score independently against the Stage 0–3 rubric above; ties default to the more conservative (higher spoilage index) stage or are flagged for third-reviewer adjudication.
   - Any borderline `Mild` frame near the 50% boundary must explicitly retain `raw_label` in the manifest so ablation comparisons against native 3-class merging (`Stage 1 + Stage 2`) remain straightforward.

---

## 3. Strict Prohibitions

- **No Safety Labels:** Never rename stages to *"Safe to Eat"* or *"Unsafe / Toxic"*. RGB surface appearance cannot detect microscopic bacteria (*Salmonella*, *E. coli*, *Listeria*) or internal mycotoxins.
- **No Unlogged Overrides:** Every label transformation must write `raw_label`, `stage_label`, `annotation_source`, and `specimen_group_id` into `data/manifests/master_manifest.csv`.
