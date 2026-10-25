from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Application
    app_name: str = "Content Creation API"
    app_version: str = "1.0.0"
    debug: bool = False
    allowed_origins: str = "http://localhost:3000,http://localhost:8000"

    # Default admin credentials (change in production via env)
    admin_username: str = "admin"
    admin_password: str = "Admin@1234!"
    admin_email: str = "admin@contentplatform.local"

    # Database
    database_url: str = "postgresql+asyncpg://editor:changeme@localhost:5432/video_editor"

    # Redis / Celery
    redis_url: str = "redis://localhost:6379/0"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""

    # MinIO
    minio_endpoint: str = "localhost:9000"
    minio_public_url: str = ""
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin123"
    minio_bucket: str = "videos"
    minio_secure: bool = False

    # vLLM / LLM
    vllm_base_url: str = ""
    vllm_model: str = "Qwen/Qwen3-VL-7B-Instruct"
    llm_temperature: float = 0.2

    # Whisper
    whisper_model: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"

    # Security
    secret_key: str = "changeme-use-a-long-random-string-in-production"
    jwt_secret: str = "changeme-use-a-long-random-string-in-production"
    access_token_expire_minutes: int = 15
    # Fernet key for encrypting TOTP secrets at rest (generate: Fernet.generate_key().decode())
    totp_encryption_key: str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="

    # Frontend base URL (used in email links)
    frontend_url: str = "http://localhost:8081"

    # SMTP (optional — emails are no-ops if smtp_host is empty)
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_from: str = "noreply@reelzoy.com"
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_tls: bool = True


    # LLM provider: openrouter (default) | gemini | custom
    llm_provider: str = "openrouter"
    openrouter_api_key: str = ""
    gemini_api_key: str = ""
    llm_api_key: str = ""  # overrides the provider-specific key when set

    # Vision model (OpenAI-compatible). Empty base URL / name -> provider defaults
    vision_model_base_url: str = ""
    vision_model_name: str = ""
    vision_input_mode: str = "auto"  # auto | video | frames
    vision_frame_count: int = 3  # frames sampled per chunk in "frames" mode

    # Planning model (may differ from vision model)
    planning_model_base_url: str = ""
    planning_model_name: str = ""
    planning_temperature: float = 0.1

    # Render
    render_output_prefix: str = "renders"
    crossfade_duration: float = 0.4  # seconds between clips
    # Rate limiting (slowapi format: "N/period")
    rate_limit_upload: str = "5/minute"
    rate_limit_default: str = "60/minute"
    rate_limit_agent: str = "10/minute"

    # PostHog analytics
    posthog_api_key: str = ""
    posthog_host: str = "https://app.posthog.com"

    # Timeline confidence filtering — events below threshold excluded from LLM context
    # (kept in DB for auditing; only filtered from planning/revision prompts)
    timeline_confidence_threshold: float = 0.5

    # Revision governance — max /revise calls per user per UTC day
    revision_daily_cap: int = 20

    # Localization / TTS
    tts_provider: str = "auto"  # auto | edge | openai | stub
    tts_model: str = "tts-1"

    # Proxy preview
    proxy_height: int = 720
    proxy_enabled: bool = True

    # ── Creative editing engine ───────────────────────────────────────────────
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    # Analysis: frames sampled per second for motion/quality (capped per video)
    analysis_sample_fps: float = 2.0
    analysis_max_frames: int = 1500
    # Whisper word-level timestamps (needed for word-synced captions / safe cuts)
    whisper_word_timestamps: bool = True
    # Render engine
    render_fps: int = 30
    render_preset: str = "veryfast"
    render_timeout_s: int = 3600
    # Render automatically after planning when the user picked Auto Edit
    auto_render_default: bool = False
    # Default creative template when the user doesn't choose one ("auto" = pick from footage)
    default_template_id: str = "auto"

    # Music & sound effects
    # Curated local library: a directory with library.json (see docs/music-library.md)
    music_library_dir: str = "/app/media-library/music"
    sfx_library_dir: str = "/app/media-library/sfx"
    # Jamendo API (https://developer.jamendo.com) — client id enables catalogue search
    jamendo_client_id: str = ""
    # Only use tracks whose licence allows commercial use (Jamendo: CC BY / CC BY-SA)
    music_require_commercial: bool = True
    # Freesound API (https://freesound.org/docs/api/) — token enables SFX search
    freesound_api_key: str = ""
    provider_timeout_s: float = 15.0

    # Thumbnails
    thumbnail_fonts_dir: str = "/usr/share/fonts"
    thumbnail_concepts: int = 6  # 5-8 recommended

    # Usage limits (0 = unlimited) — enforced on upload/render/AI revise
    usage_monthly_uploads: int = 0
    usage_monthly_render_minutes: int = 0

    class Config:
        env_file = ".env"
        extra = "ignore"

    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",")]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

