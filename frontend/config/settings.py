from dataclasses import dataclass
import os


@dataclass(frozen=True)
class FrontendSettings:
    """Frontend application configuration."""

    app_name: str = "SolvixAI"
    api_mode: str = "local"
    api_base_url: str = "http://localhost:8000"


settings = FrontendSettings(
    api_mode=os.getenv("SOLVIX_API_MODE", "local").lower(),
    api_base_url=os.getenv(
        "SOLVIX_API_BASE_URL",
        "http://localhost:8000",
    ),
)
