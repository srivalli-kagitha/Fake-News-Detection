"""Application settings, loaded from backend/.env."""
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    app_name: str = "TruthLens AI"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    database_url: str = f"sqlite:///{(BACKEND_DIR / 'truthlens.db').as_posix()}"

    text_en_model: str = "models/text_en"
    text_te_model: str = "models/text_te"
    image_model: str = "models/image_detector"
    modern_image_model: str = "haywoodsloan/ai-image-detector-deploy"

    nli_en_model: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    nli_multi_model: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    embed_model: str = "BAAI/bge-m3"  # NLI pipeline (fallback)
    llm_embed_model: str = "intfloat/multilingual-e5-small"  # LLM checker: picks evidence, 470 MB
    preload_models: bool = True  # load the models in the background as soon as the backend starts

    evidence_dir: str = "data/evidence"
    google_factcheck_api_key: str = ""
    live_search: bool = True
    live_top_k: int = 2
    web_search: bool = False  # NLI pipeline only; the LLM checker always searches the web
    evidence_weight: float = 0.7
    llm_provider: str = "groq"  # groq | ollama | none
    groq_api_key: str = ""
    llm_model: str = "openai/gpt-oss-120b"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b"
    llm_timeout: int = 60
    support_verifier: str = "nli"  # minicheck | nli  (English claims; Telugu always uses NLI)
    minicheck_model: str = "lytang/MiniCheck-DeBERTa-v3-Large"

    max_text_length: int = 256
    explain_method: str = "occlusion"  # occlusion (one run per word, default) | lime (200 runs)
    lime_num_samples: int = 200
    max_claims: int = 8
    evidence_top_k: int = 3
    evidence_min_similarity: float = 0.45
    max_batch_rows: int = 500
    device: str = "auto"

    @field_validator("llm_provider", "support_verifier", "explain_method", "device", mode="before")
    @classmethod
    def _lowercase(cls, value):  # "Groq" or "CPU" in .env should work too
        return value.strip().lower() if isinstance(value, str) else value

    @property
    def outputs_dir(self) -> Path:
        path = BACKEND_DIR / "outputs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def evidence_path(self) -> Path:
        return resolve_local(self.evidence_dir)


def is_local_reference(ref: str) -> bool:
    """True when `ref` looks like a folder path rather than a HuggingFace id."""
    return (
        ref.startswith(("models/", "models\\", "./", ".\\", "../", "..\\", "data/"))
        or Path(ref).is_absolute()
        or (BACKEND_DIR / ref).exists()
    )


def resolve_local(ref: str) -> Path:
    path = Path(ref)
    return path if path.is_absolute() else BACKEND_DIR / path


@lru_cache
def get_settings() -> Settings:
    return Settings()
