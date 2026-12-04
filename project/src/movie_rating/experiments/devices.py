"""Execution device selection shared by API workers and portable experiments."""

from copy import deepcopy

DEVICE_CHOICES = ("auto", "cpu", "cuda")
ACCELERATED_ALGORITHMS = frozenset({"svd", "ncf", "xgboost"})


def validate_device(device):
    if not isinstance(device, str) or device not in DEVICE_CHOICES:
        raise ValueError("Thiết bị phải là auto, cpu hoặc cuda.")
    return device


def device_parameter_grids(grids, device="auto"):
    """Apply one fixed backend to all candidates, leaving CPU-only estimators alone."""
    validate_device(device)
    configured = deepcopy(grids)
    for algorithm, grid in configured.items():
        if algorithm in ACCELERATED_ALGORITHMS:
            grid["device"] = [device]
    return configured


def check_device_available(device, algorithms):
    """Fail a forced CUDA request before loading data rather than silently using CPU."""
    validate_device(device)
    if device != "cuda" or not set(algorithms).intersection(ACCELERATED_ALGORITHMS):
        return
    import torch

    if not torch.cuda.is_available():
        raise ValueError("Không có GPU CUDA khả dụng. Hãy chọn CPU hoặc Tự động.")
    if "xgboost" in algorithms:
        import xgboost

        if not xgboost.build_info().get("USE_CUDA", False):
            raise ValueError("XGBoost hiện không hỗ trợ CUDA. Hãy chọn CPU hoặc Tự động.")
