"""
Centralized, environment-based configuration.
All values are overridable via a .env file (see .env.example).
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # LLM
    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-2.5-flash"
    gemini_embed_model: str = "models/gemini-embedding-001"

    # Storage
    raw_docs_dir: str = "./data/raw_documents"
    vector_db_dir: str = "./data/vector_db"
    dataset_dir: str = "./data/dataset"
    model_path: str = "./models/classifier.keras"
    tokenizer_path: str = "./models/tfidf_vectorizer.pickle"
    labels_path: str = "./models/labels.json"

    # DB
    database_url: str = "sqlite:///./data/app.db"

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Retrieval
    top_k: int = 4

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
