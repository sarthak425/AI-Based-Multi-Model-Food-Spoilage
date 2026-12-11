"""Local Ollama chat service with strict backend-payload grounding and offline fallback.

Implements Phase 8 (Ollama Food Spoilage AI Assistant):
- Sends low-temperature grounded prompts (`http://127.0.0.1:11434/api/chat`) using
  ONLY Python's standard library `urllib` (zero extra dependencies).
- When Ollama is unavailable on the host, falls back cleanly to a deterministic
  grounded explainer computed directly from `extract_grounded_facts(...)` so the
  chatbot stays functional and strictly non-hallucinating in every environment.
- Never invents predictions, probabilities, entropies, sensor values, or food-safety claims.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

from food_spoilage.assistant.contract import (
    SYSTEM_GUARDRAIL_PROMPT,
    GroundedAssistantConfig,
    build_grounded_assistant_prompt,
    extract_grounded_facts,
)
from food_spoilage.exceptions import InvalidInputError

PROJECT_QA_SYSTEM_PROMPT = (
    SYSTEM_GUARDRAIL_PROMPT
    + "\nNo image prediction payload was attached yet; answer ONLY verified methodology facts "
    "(software-only RGB EfficientNetB0 + MobileNetV2 + DenseNet121, Shannon entropy dynamic fusion, "
    "Grad-CAM++ coarse visualization, optional manual T_amb Q10 heuristic RSL, and FruQ-DB 4-stage scope)."
)


def check_ollama_health(
    base_url: str = "http://127.0.0.1:11434",
    timeout: float = 1.5,
) -> dict[str, Any]:
    """Check whether a local Ollama server is reachable and list pulled models."""
    endpoint = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(endpoint, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        models = [
            str(item.get("name"))
            for item in data.get("models", [])
            if isinstance(item, Mapping) and item.get("name")
        ]
        return {
            "reachable": True,
            "base_url": base_url.rstrip("/"),
            "models": models,
            "error": None,
        }
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {
            "reachable": False,
            "base_url": base_url.rstrip("/"),
            "models": [],
            "error": str(exc),
        }


def build_deterministic_grounded_reply(
    prediction_payload: Mapping[str, Any] | None,
    user_question: str,
) -> str:
    """Answer user questions strictly from verified backend prediction JSON and project facts."""
    q = user_question.strip().lower()
    if not q:
        raise InvalidInputError("Assistant question cannot be empty.")

    if prediction_payload is None:
        return (
            "No image analysis result is currently selected. Upload an image or capture a webcam "
            "frame in the Analyzer tab to inspect real outputs from the software-only 3-CNN ensemble "
            "(EfficientNetB0 + MobileNetV2 + DenseNet121, inverse-entropy weighting, Grad-CAM++, and "
            "optional manual-temperature Q10 heuristic RSL). Note: RGB visual inspection cannot detect "
            "invisible bacteria, toxins, or internal spoilage."
        )

    facts = extract_grounded_facts(prediction_payload)
    sections: list[str] = []

    stage = facts["predicted_stage"]
    label = facts["predicted_label"]
    conf_pct = float(facts["top_confidence"]) * 100.0
    ent = float(facts["fused_entropy_bits"])
    norm_u = facts.get("normalized_uncertainty")
    norm_str = f"{float(norm_u) * 100.0:.1f}%" if norm_u is not None else f"{(ent / 2.0) * 100.0:.1f}%"

    sections.append(
        f"**Ensemble Verdict ({facts.get('filename') or 'uploaded image'}):** Stage {stage} — `{label}` "
        f"| Top-class softmax confidence: **{conf_pct:.2f}%** (not food-safety probability) "
        f"| Shannon entropy: **{ent:.4f} bits** (normalized uncertainty: **{norm_str}**)."
    )

    if facts.get("review_required"):
        sections.append(
            f"**Manual Review Recommended:** Yes ({facts.get('review_reason')}). Do not treat this "
            "prediction as conclusive without human visual inspection."
        )

    want_models = any(k in q for k in ("model", "backbone", "efficient", "mobile", "dense", "weight", "equal", "disagree", "why", "fusion"))
    want_uncert = any(k in q for k in ("uncertain", "entropy", "confiden", "review", "mc", "dropout", "epistemic", "safe"))
    want_cam = any(k in q for k in ("grad", "cam", "heatmap", "visual", "region", "box", "local"))
    want_rsl = any(k in q for k in ("shelf", "rsl", "hour", "day", "temp", "q10", "expir", "store", "storage"))

    # Default comprehensive answer if question is broad
    if not any((want_models, want_uncert, want_cam, want_rsl)):
        want_models = want_uncert = want_cam = want_rsl = True

    if want_models and facts.get("dynamic_weights") and facts.get("individual_predicted_stages"):
        parts = []
        w_map = facts["dynamic_weights"]
        s_map = facts["individual_predicted_stages"]
        e_map = facts.get("entropies_bits") or {}
        for name, wt in w_map.items():
            st = s_map.get(name, "?")
            h_i = e_map.get(name)
            h_txt = f", H={float(h_i):.3f}b" if h_i is not None else ""
            parts.append(f"`{name}` -> Stage {st} (W={float(wt) * 100.0:.1f}%{h_txt})")
        eq_pred = facts.get("equal_weight_prediction") or {}
        eq_txt = (
            f" Equal-weight baseline predicted Stage {eq_pred.get('predicted_stage')} "
            f"({float(eq_pred.get('top_confidence', 0.0)) * 100.0:.2f}%)."
            if eq_pred
            else ""
        )
        sections.append("**Backbone Contributions & Weights:** " + "; ".join(parts) + "." + eq_txt)

    if want_uncert:
        mc = prediction_payload.get("mc_dropout")
        mc_txt = (
            f" Monte Carlo Dropout (T={mc.get('mc_samples')}): epistemic MI = "
            f"{float(mc.get('epistemic_mutual_information_bits', 0.0)):.4f} bits, "
            f"aleatoric entropy = {float(mc.get('aleatoric_expected_entropy_bits', 0.0)):.4f} bits."
            if isinstance(mc, Mapping)
            else ""
        )
        sections.append(
            f"**Confidence vs. Uncertainty:** Confidence reflects softmax affinity ({conf_pct:.2f}%), "
            f"while predictive entropy ({ent:.4f} / 2.000 bits) captures ambiguity across the 4 stages.{mc_txt}"
        )

    if want_cam:
        cam_status = facts.get("gradcam_status", "skipped")
        faith = facts.get("faithfulness_metrics")
        faith_txt = (
            f" On-image Deletion AUC = {float(faith.get('deletion_auc', 0.0)):.4f}, "
            f"Insertion AUC = {float(faith.get('insertion_auc', 0.0)):.4f}."
            if isinstance(faith, Mapping)
            else ""
        )
        sections.append(
            f"**Grad-CAM++ Status (`{cam_status}`):** Visualizes coarse 7x7 gradient regions influencing CNN logits — "
            f"explainability aid only, NOT pixel-accurate lesion segmentation or pathogen proof.{faith_txt}"
        )

    if want_rsl:
        rsl_h = facts.get("rsl_hours")
        rsl_d = facts.get("rsl_days")
        t_amb = facts.get("t_amb_celsius")
        assump = facts.get("rsl_assumptions") or {}
        if rsl_h is not None and t_amb is not None:
            cat = assump.get("food_category", "generic") if isinstance(assump, Mapping) else "generic"
            q10_val = assump.get("q10", 2.1) if isinstance(assump, Mapping) else 2.1
            t_ref = assump.get("t_ref_celsius", 4.0) if isinstance(assump, Mapping) else 4.0
            days_val = float(rsl_d) if rsl_d is not None else float(rsl_h) / 24.0
            sections.append(
                f"**Remaining Shelf-Life (HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED):** "
                f"**{float(rsl_h):.1f} hours ({days_val:.2f} days)** at manual T_amb={float(t_amb):.1f}°C "
                f"(profile=`{cat}`, Q10={q10_val}, T_ref={t_ref}°C). Actual storage life depends on "
                "humidity, cultivar, packaging, and unseen microbial load."
            )
        else:
            sections.append(
                "**Remaining Shelf-Life:** Not calculated because no manual ambient temperature was entered "
                "(pure visual classification mode)."
            )

    sections.append(
        "**Food-Safety Boundary:** RGB images cannot detect microscopic pathogens (*Salmonella*, *E. coli*, "
        "*Listeria*) or internal toxins. Use appearance predictions as decision support only."
    )
    return "\n\n".join(sections)


def query_ollama_chat(
    messages: Sequence[Mapping[str, str]],
    cfg: GroundedAssistantConfig,
) -> str:
    """Send grounded messages to local Ollama `/api/chat` and return the assistant reply text."""
    endpoint = f"{cfg.base_url.rstrip('/')}/api/chat"
    body = json.dumps(
        {
            "model": cfg.model_name,
            "messages": list(messages),
            "stream": False,
            "options": {"temperature": float(cfg.temperature)},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=float(cfg.timeout_seconds)) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data.get("message", {})
    content = str(msg.get("content", "")).strip()
    if not content:
        raise RuntimeError("Ollama returned an empty message payload.")
    return content


def answer_grounded_question(
    user_question: str,
    prediction_payload: Mapping[str, Any] | None = None,
    history: Sequence[Mapping[str, str]] | None = None,
    cfg: GroundedAssistantConfig | None = None,
    try_ollama: bool = True,
) -> dict[str, Any]:
    """Generate a strictly grounded explanation via local Ollama or deterministic offline fallback."""
    clean_q = str(user_question).strip()
    if not clean_q:
        raise InvalidInputError("Question cannot be empty.")

    eff_cfg = cfg or GroundedAssistantConfig()

    if prediction_payload is not None:
        grounded = build_grounded_assistant_prompt(prediction_payload, clean_q)
        system_msg = grounded["system"]
        user_msg = grounded["user"]
    else:
        system_msg = PROJECT_QA_SYSTEM_PROMPT
        user_msg = f"User Question: {clean_q}"

    sanitized_history: list[dict[str, str]] = []
    for turn in history or []:
        role = str(turn.get("role", "")).strip().lower()
        content = str(turn.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            sanitized_history.append({"role": role, "content": content[:2000]})

    messages = [
        {"role": "system", "content": system_msg},
        *sanitized_history[-6:],
        {"role": "user", "content": user_msg},
    ]

    if try_ollama:
        status = check_ollama_health(base_url=eff_cfg.base_url, timeout=1.2)
        if status["reachable"]:
            target_model = eff_cfg.model_name
            pulled = status.get("models", [])
            if pulled and target_model not in pulled:
                target_model = pulled[0]
            run_cfg = GroundedAssistantConfig(
                enabled=True,
                base_url=eff_cfg.base_url,
                model_name=target_model,
                temperature=eff_cfg.temperature,
                timeout_seconds=eff_cfg.timeout_seconds,
            )
            try:
                reply_text = query_ollama_chat(messages, run_cfg)
                return {
                    "source": "ollama_local",
                    "ollama_reachable": True,
                    "model": target_model,
                    "reply": reply_text,
                    "notice": "Generated by local Ollama strictly from verified backend prediction outputs.",
                }
            except Exception as exc:
                fallback = build_deterministic_grounded_reply(prediction_payload, clean_q)
                return {
                    "source": "deterministic_grounded_fallback",
                    "ollama_reachable": False,
                    "model": None,
                    "reply": fallback,
                    "notice": f"Ollama call failed ({exc}); returned verified deterministic backend explanation.",
                }

    fallback = build_deterministic_grounded_reply(prediction_payload, clean_q)
    return {
        "source": "deterministic_grounded_fallback",
        "ollama_reachable": False,
        "model": None,
        "reply": fallback,
        "notice": (
            "Local Ollama daemon not reachable at http://127.0.0.1:11434 — returned deterministic "
            "grounded explanation directly from verified backend outputs. Start `ollama serve` with a "
            "pulled model (e.g., `ollama pull llama3.1:8b`) to enable live LLM phrasing."
        ),
    }
