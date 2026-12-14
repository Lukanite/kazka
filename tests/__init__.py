"""
Kazka test suite.

Importing this package isolates the tests from the local install, so they
behave the same on every machine:

- Settings come from tests/test_settings.toml, not assistant_settings.toml,
  and Kazka's environment-variable overrides (LLM_API_URL and so on) are
  ignored.
- The memory file and database, self_model.md, conversation logs, backups,
  and the search and recall indexes live in a temporary directory that is removed when the run ends, and
  self-wake timers aren't saved to disk.
- The working directory is the repo root, so relative paths such as
  prompts/ resolve wherever the tests are started from.

Every test module imports tests.support before anything from core/, which
imports this package first. Tests that need a real LLM are opt-in; see
tests/integration/test_live_llm.py.
"""

import atexit
import os
import shutil
import sys
import tempfile

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
TEST_SETTINGS = os.path.join(TESTS_DIR, "test_settings.toml")

# Read by core/config.py's _load_env_overrides
_ENV_OVERRIDES = (
    "ASSISTANT_NAME", "COMPUTE_TYPE", "DEVICE", "ENABLE_THINKING_MODE",
    "INPUT_DEVICE_NAME", "LLM_API_KEY", "LLM_API_URL", "LLM_MODEL",
    "OUTPUT_DEVICE_NAME", "PIPER_BINARY", "PIPER_VOICE", "REMOTE_API_MODEL",
    "REMOTE_API_URL", "REMOTE_API_USE_MULTIPART", "REMOTE_TTS_FORMAT",
    "REMOTE_TTS_MODEL", "REMOTE_TTS_URL", "REMOTE_TTS_VOICE", "SYSTEM_PROMPT",
    "SYSTEM_PROMPT_FILE", "USE_REMOTE_API", "USE_REMOTE_TTS",
    "WAKE_WORD_CONFIDENCE", "WAKE_WORD_MODEL_FILE", "WAKE_WORD_TARGET",
)

if 'core.config' in sys.modules:
    raise RuntimeError(
        "core.config was imported before the tests package, so the tests would "
        "run against your local settings. Import tests.support before anything "
        "from core/ in every test module."
    )

os.chdir(REPO_ROOT)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Keep the real environment for the opt-in live tests, which load your settings
LIVE_ENV = {name: os.environ[name] for name in _ENV_OVERRIDES if name in os.environ}
for _name in _ENV_OVERRIDES:
    os.environ.pop(_name, None)
os.environ["KAZKA_CONFIG"] = TEST_SETTINGS

from core.config import config  # noqa: E402  (must follow the environment setup)

SCRATCH_DIR = tempfile.mkdtemp(prefix="kazka-tests-")
atexit.register(shutil.rmtree, SCRATCH_DIR, ignore_errors=True)

config.memory.file_path = os.path.join(SCRATCH_DIR, "memories.json")
config.memory.db_path = os.path.join(SCRATCH_DIR, "kazka_memory.db")
config.self_model.file_path = os.path.join(SCRATCH_DIR, "self_model.md")
config.memory.conversation_log_dir = os.path.join(SCRATCH_DIR, "log")
config.memory.memory_backup_dir = os.path.join(SCRATCH_DIR, "log")
config.conversation_search.index_dir = os.path.join(SCRATCH_DIR, "search_index")
config.recall.index_file = os.path.join(SCRATCH_DIR, "search_index", "memory_index.npz")
# Timers stay in memory, so one test's timers are never restored in another;
# the persistence tests give the scheduler a file of their own.
config.scheduler.timers_file = None
