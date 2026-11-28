"""Hardware device selection utility (CPU/CUDA) for edge and research."""

import logging
from typing import Optional

logger = logging.getLogger("CL-IDS.Device")


def get_device(preference: str = "auto"):
    """Returns the torch device based on preference and system capability.

    Args:
        preference: "auto", "cuda", or "cpu".

    Returns:
        torch.device
    """
    import torch

    preference = preference.lower().strip()
    if preference == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif preference == "cpu":
        device = torch.device("cpu")
    else:  # "auto"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return device

