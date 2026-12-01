"""Local data-path configuration for the project."""

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOLD_DATA_DIR = REPO_ROOT / "IDX_private_data" / "CRMLSSold"


def sold_data_dir() -> Path:
    """Return the local folder containing the private CRMLS sold CSV files."""
    configured_path = os.getenv("CRMLS_SOLD_DATA_DIR")
    if configured_path:
        return Path(configured_path).expanduser().resolve()
    return DEFAULT_SOLD_DATA_DIR
