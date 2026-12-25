from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DocuMind AI"
    app_env: str = "development"

    upload_dir: Path = Path("storage/uploads")
    vector_db_dir: Path = Path("storage/chroma")
    metadata_db_path: Path = Path("storage/documents.json")

    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    min_native_chars_per_page: int = 40
    ocr_render_dpi: int = 200

    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2

    embedding_provider: str = "local"
    openai_embedding_model: str = "text-embedding-3-small"

    def ensure_directories(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.vector_db_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_db_path.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
