"""Typed YAML configuration loading and TRL config validation."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import yaml

MODEL_REQUIRED_KEYS = {
    "model_id",
    "revision",
    "dtype",
    "attn_implementation",
    "device",
    "trust_remote_code",
    "quantization",
    "lora",
    "prompt_cap_sft",
    "prompt_cap_rl",
    "completion_cap",
    "seed",
}

LORA_REQUIRED_KEYS = {
    "r",
    "lora_alpha",
    "lora_dropout",
    "bias",
    "target_modules",
    "task_type",
}

SFT_REQUIRED_KEYS = {
    "num_train_epochs",
    "max_length",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "learning_rate",
    "lr_scheduler_type",
    "warmup_ratio",
    "optim",
    "weight_decay",
    "max_grad_norm",
    "bf16",
    "fp16",
    "gradient_checkpointing",
    "gradient_checkpointing_kwargs",
    "completion_only_loss",
    "packing",
    "logging_steps",
    "save_steps",
    "save_total_limit",
    "report_to",
    "seed",
}

GRPO_REQUIRED_KEYS = {
    "max_steps",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "num_generations",
    "generation_batch_size",
    "max_completion_length",
    "temperature",
    "top_p",
    "top_k",
    "learning_rate",
    "lr_scheduler_type",
    "warmup_steps",
    "optim",
    "weight_decay",
    "max_grad_norm",
    "bf16",
    "fp16",
    "gradient_checkpointing",
    "gradient_checkpointing_kwargs",
    "disable_dropout",
    "use_vllm",
    "num_iterations",
    "epsilon",
    "beta",
    "loss_type",
    "scale_rewards",
    "mask_truncated_completions",
    "logging_steps",
    "save_steps",
    "save_total_limit",
    "report_to",
    "seed",
}

BIRD_DATA_REQUIRED_KEYS = {
    "train_dataset_id",
    "train_revision",
    "train_file",
    "minidev_dataset_id",
    "minidev_revision",
    "minidev_file",
    "train_db_zip_url",
    "minidev_db_zip_url",
    "prompt_cap_tokens",
    "completion_cap_tokens",
    "gold_exec_timeout_sec",
    "val_db_fraction",
    "train_sft_target",
    "minidev_subset_target",
    "seed",
}


def _load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {p}")
    return data


def _require_keys(cfg: dict[str, Any], required: set[str], label: str) -> None:
    missing = sorted(required - set(cfg.keys()))
    if missing:
        raise ValueError(f"Missing required keys in {label}: {missing}")


def load_model_config(path: str | Path = "configs/model_5070ti.yaml") -> dict[str, Any]:
    cfg = _load_yaml(path)
    _require_keys(cfg, MODEL_REQUIRED_KEYS, "model config")
    if not isinstance(cfg["lora"], dict):
        raise ValueError("model config 'lora' must be a mapping")
    _require_keys(cfg["lora"], LORA_REQUIRED_KEYS, "model config 'lora'")
    if cfg["revision"] == "PIN_ON_DAY_1" or not str(cfg["revision"]).strip():
        raise ValueError("model config 'revision' must be pinned to a commit SHA")
    if int(cfg["prompt_cap_sft"]) <= 0 or int(cfg["prompt_cap_rl"]) <= 0 or int(cfg["completion_cap"]) <= 0:
        raise ValueError("Token caps must be positive integers")
    return cfg


def load_sft_config(path: str | Path = "configs/sft_5070ti.yaml") -> dict[str, Any]:
    cfg = _load_yaml(path)
    _require_keys(cfg, SFT_REQUIRED_KEYS, "SFT config")
    if int(cfg["max_length"]) <= 0 or float(cfg["learning_rate"]) <= 0:
        raise ValueError("SFT max_length and learning_rate must be positive")
    return cfg


def load_grpo_config(path: str | Path = "configs/grpo_5070ti.yaml") -> dict[str, Any]:
    cfg = _load_yaml(path)
    _require_keys(cfg, GRPO_REQUIRED_KEYS, "GRPO config")
    if int(cfg["num_generations"]) < 2:
        raise ValueError("GRPO num_generations must be >= 2")
    if int(cfg["generation_batch_size"]) % int(cfg["num_generations"]) != 0:
        raise ValueError("GRPO generation_batch_size must be divisible by num_generations")
    if "steps_per_generation" in cfg and cfg["steps_per_generation"] is not None:
        raise ValueError("Do not set steps_per_generation alongside generation_batch_size")
    return cfg


def load_bird_data_config(path: str | Path = "configs/data_bird.yaml") -> dict[str, Any]:
    cfg = _load_yaml(path)
    _require_keys(cfg, BIRD_DATA_REQUIRED_KEYS, "BIRD data config")
    frac = float(cfg["val_db_fraction"])
    if not (0.0 < frac < 0.5):
        raise ValueError(f"val_db_fraction must be in (0, 0.5), got {frac}")
    if float(cfg["gold_exec_timeout_sec"]) <= 0:
        raise ValueError("gold_exec_timeout_sec must be positive")
    return cfg


def _validate_trl_keys(cfg: dict[str, Any], cls: type, label: str) -> None:
    allowed = set(inspect.signature(cls.__init__).parameters)
    unknown = sorted(set(cfg.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unsupported keys for {label}: {unknown}")


def build_trl_sft_config(cfg: dict[str, Any], output_dir: str | Path, **overrides: Any):
    from trl import SFTConfig

    params = dict(cfg)
    params.update(overrides)
    params["output_dir"] = str(output_dir)
    _validate_trl_keys(params, SFTConfig, "SFTConfig")
    return SFTConfig(**params)


def build_trl_grpo_config(cfg: dict[str, Any], output_dir: str | Path, **overrides: Any):
    from trl import GRPOConfig

    params = dict(cfg)
    params.update(overrides)
    params["output_dir"] = str(output_dir)
    _validate_trl_keys(params, GRPOConfig, "GRPOConfig")
    return GRPOConfig(**params)
