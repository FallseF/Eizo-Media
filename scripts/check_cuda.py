#!/usr/bin/env python3
"""Check whether the Windows/NVIDIA environment is ready for the SAM benchmark."""

from __future__ import annotations

import platform

import torch


def main() -> None:
    print(f"python_platform: {platform.platform()}")
    print(f"torch_version: {torch.__version__}")
    print(f"cuda_available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda_version: {torch.version.cuda}")
        print(f"device_count: {torch.cuda.device_count()}")
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            total_gb = props.total_memory / (1024**3)
            print(f"device_{index}: {props.name} ({total_gb:.1f} GB)")
    else:
        raise SystemExit("CUDA is not available. Install a CUDA-enabled PyTorch build before running the benchmark.")


if __name__ == "__main__":
    main()
