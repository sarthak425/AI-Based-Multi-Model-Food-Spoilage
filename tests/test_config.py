"""Tests for YAML configuration loading and schema/scientific validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from food_spoilage.config import load_config
from food_spoilage.exceptions import ConfigurationError


def test_default_yaml_loads_and_validates() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.data.image_size == 224
    assert cfg.data.num_classes == 4
    assert cfg.models.backbones == ["efficientnet_b0", "mobilenet_v2", "densenet121"]
    assert cfg.models.dropout == 0.35
    assert cfg.training.lr == 1e-4
    assert cfg.training.weight_decay == 1e-2
    assert cfg.training.t_max == 50
    assert cfg.training.epochs == 50
    assert cfg.training.eta_min == 1e-6
    assert cfg.training.batch_size == 32
    assert cfg.training.micro_batch_size == 16
    assert cfg.training.class_weighting == "none"
    assert cfg.ensemble.eps == 1e-6
    assert cfg.shelf_life.rsl_base_hours == [168.0, 72.0, 24.0, 0.0]
    assert cfg.shelf_life.q10 == 2.1
    assert cfg.shelf_life.t_ref_celsius == 4.0
    assert cfg.shelf_life.default_t_amb_celsius is None
    assert cfg.shelf_life.validation_status == "heuristic_unvalidated"


def test_invalid_yaml_configs_raise(tmp_path: Path) -> None:
    bad_split = tmp_path / "bad_split.yaml"
    bad_split.write_text(
        "data:\n  split_ratios:\n    train: 0.8\n    val: 0.1\n    test: 0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        load_config(bad_split)

    bad_batch = tmp_path / "bad_batch.yaml"
    bad_batch.write_text(
        "training:\n  batch_size: 32\n  micro_batch_size: 12\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        load_config(bad_batch)

    bad_sched = tmp_path / "bad_sched.yaml"
    bad_sched.write_text(
        "training:\n  epochs: 60\n  t_max: 50\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        load_config(bad_sched)

    bad_backbone = tmp_path / "bad_backbone.yaml"
    bad_backbone.write_text(
        "models:\n  backbones: ['resnet50']\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        load_config(bad_backbone)

    bad_smooth = tmp_path / "bad_smooth.yaml"
    bad_smooth.write_text(
        "training:\n  class_weighting: sqrt_inverse\n  label_smoothing: 1.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        load_config(bad_smooth)

    good_sqrt = tmp_path / "good_sqrt.yaml"
    good_sqrt.write_text(
        "training:\n  class_weighting: sqrt_inverse\n  label_smoothing: 0.05\n  use_weighted_sampler: true\n",
        encoding="utf-8",
    )
    loaded_sqrt = load_config(good_sqrt)
    assert loaded_sqrt.training.class_weighting == "sqrt_inverse"
    assert loaded_sqrt.training.label_smoothing == pytest.approx(0.05)
    assert loaded_sqrt.training.use_weighted_sampler is True
