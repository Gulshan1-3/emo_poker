"""Environment configuration and secure secret loader for EmoPoker."""

import os
from pathlib import Path
from typing import Optional


def load_env(env_path: Optional[str] = None) -> None:
    """Load key-value pairs from .env file into os.environ securely."""
    if env_path is None:
        project_root = Path(__file__).resolve().parent.parent
        env_file = project_root / ".env"
    else:
        env_file = Path(env_path)

    if not env_file.exists():
        return

    with open(env_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip("\"'")
                if key and key not in os.environ:
                    os.environ[key] = val
