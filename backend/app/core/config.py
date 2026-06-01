from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    APP_NAME: str = "ai-personal-notes-rag"
    API_PREFIX: str = "/api"


settings = Settings()