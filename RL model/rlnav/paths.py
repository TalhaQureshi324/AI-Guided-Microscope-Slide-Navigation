"""Path bootstrap for the standalone RL-model package.

Everything this package needs from the main project is imported from the
COPIES under ``RL model/project_copy`` - never from the project root, so the
root code is never touched by this work.
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]          # .../RL model
PROJECT_COPY = BASE / "project_copy"                # copied src/ + configs/
DATA_DIR = BASE / "data" / "rl_dataset"             # extracted labelled dataset
MODELS_DIR = BASE / "models"                        # trained weights
OUTPUTS_DIR = BASE / "outputs"                      # training logs, reports
LIVE_CFG = PROJECT_COPY / "configs" / "live.yaml"   # copied, unmodified


def use_project_copy() -> Path:
    """Put the copied project tree first on sys.path and prove it is used."""
    p = str(PROJECT_COPY)
    if p not in sys.path:
        sys.path.insert(0, p)
    else:
        while sys.path.count(p) > 1:
            sys.path.remove(p)
        sys.path.remove(p)
        sys.path.insert(0, p)
    import src  # noqa: E402

    got = Path(src.__file__).resolve()
    if PROJECT_COPY.resolve() not in got.parents:
        raise RuntimeError(
            f"'src' resolved to {got}, not the copy under {PROJECT_COPY}")
    return PROJECT_COPY


def bootstrap() -> Path:
    """Make ``rlnav`` importable when run with ``python -I``."""
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))
    return BASE
