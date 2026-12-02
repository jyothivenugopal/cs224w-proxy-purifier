"""Device setup for the alignment study and the teacher screen."""

import torch

from train_cora import setup as benchmark_setup


def setup(config, device="cpu"):
    if not str(device).startswith("mps"):
        return benchmark_setup(config, device)

    device = torch.device(device)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS requires an available Apple Metal device.")
    # Reuse the benchmark seeds and thread limit. torch.manual_seed seeds MPS too.
    benchmark_setup(config, "cpu")
    # PyG uses scatter reductions without deterministic kernels on Metal.
    torch.use_deterministic_algorithms(True, warn_only=True)
    return device
