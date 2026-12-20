import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent

TEXT_SAMPLING_ENV = "SPOKENUS_TEXT_SAMPLING"
TEXT_SAMPLINGS = ("nucleus", "ras")


class MissingSetting(RuntimeError):
    """A required environment variable is unset or points at nothing."""


def load_env_file() -> None:
    """Read .env (or $SPOKENUS_ENV_FILE) as the launch scripts do; variables already set win."""
    load_dotenv(os.environ.get("SPOKENUS_ENV_FILE") or REPO_ROOT / ".env", override=False)


def require_path(name: str) -> Path:
    load_env_file()
    value = os.environ.get(name)
    if not value:
        raise MissingSetting(f"Environment variable {name} is not set. See .env.example.")
    path = Path(value)
    if not path.exists():
        raise MissingSetting(f"Environment variable {name} points at {value}, which does not exist.")
    return path


def text_sampling_from_env() -> str:
    load_env_file()
    value = os.environ.get(TEXT_SAMPLING_ENV) or TEXT_SAMPLINGS[0]
    if value not in TEXT_SAMPLINGS:
        raise ValueError(f"{TEXT_SAMPLING_ENV}={value!r} is not valid; choose one of {TEXT_SAMPLINGS}")
    return value
