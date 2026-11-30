"""Load local settings from this checkout without searching unrelated directories."""
import os
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

# Values this module copied from .env into os.environ, so a later load can refresh
# or remove them without ever touching variables set by the real environment.
_LOADED: dict[str, str] = {}


def _ours(key):
    return key in _LOADED and os.environ.get(key) == _LOADED[key]


def load_project_env() -> bool:
    """Load project .env settings; return True if the file provided any values.

    Safe to call repeatedly (the web demo and the generator do), and it picks up
    edits without a restart:
    - a non-empty process environment value always wins over .env;
    - blank .env entries (OPENAI_API_KEY=) are skipped, so the shipped blank
      template never pins an empty key;
    - values that came from .env are refreshed when the file changes, and removed
      when they are blanked or deleted there.
    """
    values = dotenv_values(PROJECT_ENV_PATH) if PROJECT_ENV_PATH.is_file() else {}
    for key, value in values.items():
        if not value:
            if _ours(key):
                del os.environ[key]
            _LOADED.pop(key, None)
            continue
        if os.environ.get(key) and not _ours(key):
            _LOADED.pop(key, None)   # Set by the real environment: leave it alone.
            continue
        os.environ[key] = _LOADED[key] = value
    for key in [k for k in _LOADED if k not in values]:
        if _ours(key):
            del os.environ[key]
        del _LOADED[key]
    return any(values.values())
