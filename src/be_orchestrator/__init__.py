import uvicorn

from be_orchestrator.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "be_orchestrator.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.app_env == "development",
    )
