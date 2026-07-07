import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent


def _strip_optional_quotes(value: str) -> str:
    normalized = value.strip()
    if (
        len(normalized) >= 2
        and normalized[0] == normalized[-1]
        and normalized[0] in {"'", '"'}
    ):
        return normalized[1:-1].strip()
    return normalized


def _load_repo_env_file() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", maxsplit=1)
        key = key.strip()
        value = _strip_optional_quotes(value)
        if not key:
            continue
        os.environ.setdefault(key, value)


_load_repo_env_file()


def _read_optional_env_text(name: str, default: str | None = None) -> str | None:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    normalized = str(raw_value).strip()
    return normalized or default


def _read_env_choice(name: str, allowed_values: set[str], default: str) -> str:
    value = _read_optional_env_text(name, default)
    if value not in allowed_values:
        allowed_text = ", ".join(sorted(allowed_values))
        raise ValueError(f"Invalid {name}={value!r}. Expected one of: {allowed_text}")
    return str(value)


def _read_env_int(name: str, default: int) -> int:
    value = _read_optional_env_text(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {value!r}") from exc


def _read_env_float(name: str, default: float) -> float:
    value = _read_optional_env_text(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid float for {name}: {value!r}") from exc


MAX_RELATED_WEBSITES = 8
MAX_REASONING_STEPS = 4
DECAY_FACTOR = 0.8
SIMHASH_HAMMING_THRESHOLD = 5
M3_MAX_IP_DISTANCE = 254.0

DEFAULT_HIDDEN_SPLITS = ("val", "test")
DEFAULT_QUERY_SPLIT_PRIORITY = ("test", "val", "train", "unspecified")
SUPPORTED_DATA_SUFFIXES = (".json", ".jsonl", ".csv", ".tsv")
DEFAULT_LLM_BACKEND = _read_env_choice("METARAG_LLM_BACKEND", {"api", "debug"}, "api")
DEFAULT_LLM_PROVIDER = _read_env_choice(
    "METARAG_LLM_PROVIDER", {"deepseek", "gemini", "openai"}, "openai"
)
DEFAULT_LLM_MODEL = _read_optional_env_text("METARAG_LLM_MODEL")
DEFAULT_LLM_BASE_URL = _read_optional_env_text("METARAG_LLM_BASE_URL")
DEFAULT_LLM_TIMEOUT_SECONDS = _read_env_int("METARAG_LLM_TIMEOUT_SECONDS", 120)
DEFAULT_LLM_TEMPERATURE = 0.0
DEFAULT_LLM_MAX_RETRIES = _read_env_int("METARAG_LLM_MAX_RETRIES", 4)
DEFAULT_LLM_RETRY_BACKOFF_SECONDS = _read_env_float("METARAG_LLM_RETRY_BACKOFF_SECONDS", 2.0)

PROVIDER_DEFAULT_MODELS = {
    "deepseek": "deepseek-reasoner",
    "openai": "gpt-5.4",
    "gemini": "gemini-2.5-flash",
}

PROVIDER_DEFAULT_BASE_URLS = {
    "deepseek": "https://api.deepseek.com/v1",
    "openai": "https://kuaipao.ai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}

PROVIDER_API_KEY_ENV_VARS = {
    "deepseek": "DEEPSEEK_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

META_PATH_SCORES = {
    "m1": 4,
    "m2": 3,
    "m3": 2,
    "m4": 1,
    "m5": 1.75,
    "m6": 1.25,
}

META_PATH_TO_LABEL = {
    "m1": "same primary domain",
    "m2": "similar webpage content",
    "m3": "same IP C-block",
    "m4": "same IP-geolocated city",
    "m5": "same BGP prefix",
    "m6": "same ASN",
}

PATH_LABEL_TO_META_PATH = {
    "same primary domain": "m1",
    "same domain": "m1",
    "same domain name": "m1",
    "similar webpage content": "m2",
    "same ip c block": "m3",
    "same subnet": "m3",
    "same ip geolocated city": "m4",
    "same geographic location": "m4",
    "same city": "m4",
    "same bgp prefix": "m5",
    "same prefix": "m5",
    "same network prefix": "m5",
    "same asn": "m6",
    "same autonomous system": "m6",
    "same as number": "m6",
}

MAX_RETRIEVED_PATHS_PER_META_PATH = {
    "m1": 256,
    "m2": 48,
    "m3": 48,
    "m4": 48,
    "m5": 128,
    "m6": 128,
}

VISIBLE_OWNER_QUOTA_PER_META_PATH = {
    "m1": 248,
    "m2": 32,
    "m3": 24,
    "m4": 24,
    "m5": 120,
    "m6": 120,
}

MAX_WEBSITES_PER_OWNER_PER_META_PATH = {
    "m1": 16,
    "m2": 6,
    "m3": 4,
    "m4": 4,
    "m5": 12,
    "m6": 12,
}
