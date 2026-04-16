import os
from typing import Dict

import torch


def get_torch_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_model_input_device(model) -> torch.device:
    hf_device_map = getattr(model, "hf_device_map", None)
    if hf_device_map:
        for device in hf_device_map.values():
            if isinstance(device, str) and device not in {"cpu", "disk"}:
                return torch.device(device)
            if isinstance(device, int):
                return torch.device(f"cuda:{device}")
    try:
        return next(model.parameters()).device
    except StopIteration:
        return get_torch_device()


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def get_model_dtype() -> torch.dtype:
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def empty_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def seed_cuda(seed: int) -> None:
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def log_cuda_status(prefix: str = "CUDA") -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    print(
        f"{prefix}: available={torch.cuda.is_available()} "
        f"visible_devices={visible if visible is not None else '<all>'} "
        f"device_count={torch.cuda.device_count()}"
    )
    if torch.cuda.is_available():
        current = torch.cuda.current_device()
        print(f"{prefix}: current_device={current} name={torch.cuda.get_device_name(current)}")
