from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Supabase (THREEPROJECTKM) — mendukung SUPABASE_SECRET_KEY (modern) maupun SUPABASE_SERVICE_ROLE_KEY (legacy)
    supabase_url: str = "https://ztcnhzzcnskfausihjwm.supabase.co"
    supabase_secret_key: str = ""
    supabase_service_role_key: str = ""
    supabase_publishable_key: str = "sb_publishable_ctixMriNxyRwGEMO1yfVUQ_Gn0X3Yla"

    @property
    def effective_supabase_secret_key(self) -> str:
        for candidate in (self.supabase_secret_key, self.supabase_service_role_key):
            val = (candidate or "").strip()
            if val and val != "your_supabase_service_role_key_here" and val != "your_supabase_secret_key_here":
                return val
        return ""

    # Gemini / LLM (default ke gemini-3.5-flash-lite yang cepat & stabil + auto-fallback)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_models: str = "gemini-3.1-flash-lite,gemini-3.8-flash"
    gemini_image_model: str = "gemini-3.1-flash-lite-image"
    hf_token: str = ""
    hf_image_model: str = "black-forest-labs/FLUX.1-schnell"

    @property
    def effective_gemini_model(self) -> str:
        if self.gemini_model.strip() in ("", "gemini-2.5-flash"):
            return "gemini-3.5-flash-lite"
        return self.gemini_model.strip()

    @property
    def gemini_model_chain(self) -> list[str]:
        chain = [self.effective_gemini_model]
        for m in self.gemini_fallback_models.split(","):
            name = m.strip()
            if name and name not in chain:
                chain.append(name)
        return chain

    # Server
    app_env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "*"

    # Centralized Platform WhatsApp Admin Bot
    wa_provider: str = "fonnte"
    wa_api_token: str = ""
    wa_api_base_url: str = "https://api.fonnte.com"
    wa_bot_number: str = ""
    wa_webhook_secret: str = ""
    backend_public_url: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
