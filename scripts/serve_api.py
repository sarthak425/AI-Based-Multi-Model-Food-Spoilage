"""CLI to start the FastAPI inference and evaluation server."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from food_spoilage.api.server import create_app
from food_spoilage.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Start the FastAPI backend for the Food Spoilage React Web UI."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--effnet-ckpt", type=Path, default=None)
    parser.add_argument("--mobilenet-ckpt", type=Path, default=None)
    parser.add_argument("--densenet-ckpt", type=Path, default=None)
    parser.add_argument("--eval-report", type=Path, default=None)
    parser.add_argument(
        "--allow-untrained-demo",
        action="store_true",
        help=(
            "Start with untrained random-head models if checkpoints are absent "
            "(strictly labeled as non-scientific demo mode in API/UI)."
        ),
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt_paths = None
    if args.effnet_ckpt or args.mobilenet_ckpt or args.densenet_ckpt:
        base = Path(cfg.project.output_dir)
        ckpt_paths = {
            "efficientnet_b0": args.effnet_ckpt
            or (base / "efficientnet_b0" / "checkpoints" / "best_efficientnet_b0.pt"),
            "mobilenet_v2": args.mobilenet_ckpt
            or (base / "mobilenet_v2" / "checkpoints" / "best_mobilenet_v2.pt"),
            "densenet121": args.densenet_ckpt
            or (base / "densenet121" / "checkpoints" / "best_densenet121.pt"),
        }

    app = create_app(
        cfg=cfg,
        checkpoint_paths=ckpt_paths,
        allow_untrained_demo=args.allow_untrained_demo,
        evaluation_report_path=args.eval_report,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
