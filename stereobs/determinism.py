"""Configure deterministic execution and record backend settings and warnings."""

import os
import warnings
from typing import Dict, List, Optional

import torch

_PREEXISTING = "CUBLAS_WORKSPACE_CONFIG" in os.environ

_TOO_LATE = not _PREEXISTING and torch.cuda.is_initialized()
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

_SHOWWARNING = warnings.showwarning
_captured: List[str] = []
_enabled = False
_warn_only = False


def _showwarning(message, category, filename, lineno, file=None, line=None):
    text = str(message)
    if "determinis" not in text.lower():
        return _SHOWWARNING(message, category, filename, lineno, file, line)
    if text not in _captured:
        _captured.append(text)


def enable(warn_only: bool = True) -> None:
    global _enabled, _warn_only
    warnings.showwarning = _showwarning
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    _enabled = True
    _warn_only = warn_only
    if _TOO_LATE:
        print(
            "  determinism: WARNING -- CUBLAS_WORKSPACE_CONFIG was not in the "
            "environment and the CUDA context already existed when "
            "stereobs.determinism was imported, so cuBLAS determinism is NOT "
            "guaranteed for this process. Import stereobs.determinism earlier, "
            "or set the variable in the launching environment.",
            flush=True,
        )


def captured() -> List[str]:
    return list(_captured)


def settings() -> Dict[str, object]:
    return {
        "enabled": _enabled,
        "warn_only": _warn_only,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }

GATED: tuple = (
    "cudnn_deterministic",
    "cudnn_benchmark",
    "cublas_workspace_config",
)


def record(run_dir: str) -> Optional[str]:
    seen = captured()
    if not seen:
        return None
    from . import config

    config.ensure_dirs(run_dir)
    path = os.path.join(run_dir, "determinism.txt")
    lines = ["nondeterministic operations skipped by warn_only=True", ""]
    lines += [f"{k:24s} {v}" for k, v in settings().items()]
    lines += ["", f"{len(seen)} distinct op(s):", ""]
    lines += [f"  * {s}" for s in seen]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path
