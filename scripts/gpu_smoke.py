"""GPU, dependency, and cache smoke test for the verified-sql container."""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import torch


def main() -> None:
    print("=== PyTorch & CUDA ===")
    print(f"torch: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    assert torch.version.cuda is not None, "CPU-only torch build detected"
    assert torch.cuda.is_available(), "CUDA is not available inside the container"

    props = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    archs = torch.cuda.get_arch_list()
    print(f"device: {props.name}")
    print(f"total_memory: {props.total_memory / (1024 ** 3):.2f} GiB")
    print(f"compute_capability: {cap}")
    print(f"arch_list: {archs}")
    print(f"bf16_supported: {torch.cuda.is_bf16_supported()}")

    assert cap == (12, 0), f"Expected compute capability (12, 0), got {cap}"
    assert "sm_120" in archs, f"sm_120 missing from arch list: {archs}"
    assert torch.cuda.is_bf16_supported(), "BF16 is not supported on this device"

    print("\n=== BF16 Forward/Backward ===")
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = (x @ x.T).mean()
    y.backward()
    torch.cuda.synchronize()
    assert torch.isfinite(y), f"Non-finite loss: {y}"
    assert x.grad is not None and torch.isfinite(x.grad).all(), "Non-finite or missing gradient"
    alloc_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    reserved_mib = torch.cuda.max_memory_reserved() / (1024 ** 2)
    print(f"loss: {y.item():.6f}")
    print(f"grad_norm: {x.grad.float().norm().item():.6f}")
    print(f"max_memory_allocated: {alloc_mib:.2f} MiB")
    print(f"max_memory_reserved: {reserved_mib:.2f} MiB")

    print("\n=== Python Packages ===")
    packages = [
        "transformers",
        "trl",
        "peft",
        "accelerate",
        "datasets",
        "sqlglot",
        "pytest",
        "yaml",
        "pandas",
        "matplotlib",
        "verified_sql",
    ]
    for name in packages:
        mod = importlib.import_module(name)
        print(f"{name}: {getattr(mod, '__version__', 'installed')}")

    from trl import GRPOConfig, SFTConfig

    print(f"trl configs loaded: {SFTConfig.__name__}, {GRPOConfig.__name__}")

    print("\n=== Cache Writability ===")
    hf_home = Path(os.environ.get("HF_HOME", "/cache/huggingface"))
    hf_home.mkdir(parents=True, exist_ok=True)
    probe = hf_home / ".write_probe"
    probe.write_text("ok\n", encoding="utf-8")
    assert probe.read_text(encoding="utf-8").strip() == "ok"
    probe.unlink()
    print(f"HF_HOME writable: {hf_home}")

    print("\nSMOKE_TEST_PASSED")


if __name__ == "__main__":
    main()
