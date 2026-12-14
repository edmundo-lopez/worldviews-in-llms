"""Configuration: API keys and the data directory (WORLDVIEWS_DATA_DIR, default dialogues/results/)."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # variables already set in the environment take precedence over .env


class Settings:
    """Application settings loaded from environment."""

    def __init__(self) -> None:
        self.OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
        self.ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
        self.OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
        self.DATA_DIR: Path = Path(os.getenv("WORLDVIEWS_DATA_DIR", "dialogues/results"))


settings = Settings()
