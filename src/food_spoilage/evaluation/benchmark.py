"""Latency, memory, and parameter benchmarking utilities."""

from __future__ import annotations

import statistics
import time
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn

from food_spoilage.ensemble.fusion import UncertaintyAwareEnsemble
from food_spoilage.explainability.gradcam_pp import generate_ensemble_gradcam_pp
from food_spoilage.models.backbones import count_parameters


def measure_latency(
    fn: Callable[[], Any],
    warmup_runs: int = 10,
    timed_runs: int = 50,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Measure synchronized wall-clock latency in milliseconds."""
    is_cuda = device is not None and device.type == "cuda"
    for _ in range(max(warmup_runs, 0)):
        fn()
        if is_cuda:
            torch.cuda.synchronize(device)

    timings_ms: list[float] = []
    for _ in range(max(timed_runs, 1)):
        if is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        fn()
        if is_cuda:
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0)

    sorted_t = sorted(timings_ms)
    p95_idx = min(len(sorted_t) - 1, int(round(0.95 * (len(sorted_t) - 1))))
    return {
        "mean_ms": float(statistics.mean(timings_ms)),
        "median_ms": float(statistics.median(timings_ms)),
        "p95_ms": float(sorted_t[p95_idx]),
        "min_ms": float(sorted_t[0]),
        "max_ms": float(sorted_t[-1]),
    }


def benchmark_inference_suite(
    models: Mapping[str, nn.Module],
    ensemble: UncertaintyAwareEnsemble,
    device: torch.device,
    batch_size: int = 1,
    warmup_runs: int = 5,
    timed_runs: int = 20,
    include_gradcam: bool = True,
) -> dict[str, Any]:
    """Profile parameter counts and latency for individual models, ensemble, and Grad-CAM++."""
    sample = torch.randn(batch_size, 3, 224, 224, device=device)

    param_summary: dict[str, dict[str, int]] = {}
    latency_summary: dict[str, dict[str, float]] = {}

    for name, model in models.items():
        model.eval()
        param_summary[name] = count_parameters(model)

        def _run_single(m: nn.Module = model) -> None:
            with torch.no_grad():
                m(sample)

        latency_summary[name] = measure_latency(
            _run_single, warmup_runs=warmup_runs, timed_runs=timed_runs, device=device
        )

    param_summary["ensemble_total"] = {
        "total": sum(v["total"] for v in param_summary.values()),
        "trainable": sum(v["trainable"] for v in param_summary.values()),
    }

    ensemble.eval()

    def _run_ensemble() -> None:
        with torch.no_grad():
            ensemble(sample)

    latency_summary["ensemble_no_gradcam"] = measure_latency(
        _run_ensemble, warmup_runs=warmup_runs, timed_runs=timed_runs, device=device
    )

    if include_gradcam:
        def _run_ensemble_with_gradcam() -> None:
            with torch.no_grad():
                pred = ensemble(sample)
            generate_ensemble_gradcam_pp(
                models=models,
                input_tensor=sample,
                ensemble_weights=pred.weights,
                ensemble_predicted_stages=pred.predicted_stages,
                rgb_images=None,
            )

        latency_summary["ensemble_with_gradcam_pp"] = measure_latency(
            _run_ensemble_with_gradcam,
            warmup_runs=max(1, warmup_runs // 2),
            timed_runs=max(3, timed_runs // 2),
            device=device,
        )

    return {
        "device": str(device),
        "batch_size": batch_size,
        "parameters": param_summary,
        "latency_ms": latency_summary,
    }

