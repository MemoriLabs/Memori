r"""
 __  __                           _
|  \/  | ___ _ __ ___   ___  _ __(_)
| |\/| |/ _ \ '_ ` _ \ / _ \| '__| |
| |  | |  __/ | | | | | (_) | |  | |
|_|  |_|\___|_| |_| |_|\___/|_|  |_|
                  perfectam memoriam
                       memorilabs.ai
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from memori.provisioning import ProvisionResult


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(str(raw).strip())
    except ValueError:
        return default


def _env_str(name: str, default: str | None) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return default
    raw = str(raw).strip()
    return raw if raw else default


class Cache:
    def __init__(self):
        self.conversation_id = None
        self.entity_id = None
        self.process_id = None
        self.session_id = None


class Storage:
    def __init__(self):
        self.cockroachdb = False


class Embeddings:
    def __init__(self):
        self.model = "all-MiniLM-L6-v2"


class Config:
    def __init__(self):
        self.api_key = None
        self.api_url_base = _env_str("MEMORI_API_URL_BASE", None)
        self.augmentation = None
        self.cache = Cache()
        self.debug_truncate = True  # Truncate long content in debug logs
        self.embeddings = Embeddings()
        self.embeddings.model = (
            _env_str("MEMORI_EMBEDDINGS_MODEL", self.embeddings.model)
            or self.embeddings.model
        )
        self.cloud: bool | None = None
        self.byodb: bool = False
        self.llm = Llm()
        self.framework = Framework()
        self.platform = Platform()
        self.entity_id = None
        self.process_id = None
        self.provision_result: ProvisionResult | None = None
        self.raise_final_request_attempt = True
        self.recall_embeddings_limit = _env_int("MEMORI_RECALL_EMBEDDINGS_LIMIT", 1000)
        self.recall_facts_limit = 5
        self.recall_relevance_threshold = 0.1
        # Exponential recency decay half-life for fused recall ranking.
        # 0 disables decay and preserves legacy ranking behavior.
        self.recall_temporal_decay_half_life_days = _env_float(
            "MEMORI_RECALL_TEMPORAL_DECAY_HALF_LIFE_DAYS", 0.0
        )
        self.request_backoff_factor = 1
        self.request_num_backoff = 5
        self.request_secs_timeout = 5
        self.session_id = None
        self.session_timeout_minutes = 30
        self.storage = None
        self.storage_config = Storage()
        self.thread_pool_executor = ThreadPoolExecutor(max_workers=15)
        if _env_bool("MEMORI_DISABLE_RUST_CORE", False):
            self.use_rust_core = False
        elif os.environ.get("MEMORI_USE_RUST_CORE") is not None:
            self.use_rust_core = _env_bool("MEMORI_USE_RUST_CORE", False)
        else:
            self.use_rust_core = True
        self.rust_core = None
        self.version = version("memori")

    def is_test_mode(self):
        return os.environ.get("MEMORI_TEST_MODE", None) is not None

    def reset_cache(self):
        self.cache = Cache()
        return self


class Framework:
    def __init__(self):
        self.provider = None


class Platform:
    def __init__(self):
        self.provider = None


class Llm:
    def __init__(self):
        self.provider = None
        self.provider_sdk_version = None
        self.version = None
