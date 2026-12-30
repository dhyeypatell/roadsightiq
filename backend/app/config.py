"""Settings, read from ROADSIGHTIQ_* environment variables or a local .env file."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ml.checkpoints import REPO_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ROADSIGHTIQ_", env_file=REPO_ROOT / ".env", extra="ignore"
    )

    # Browsers may call the API only from these origins, and only under these host names.
    allowed_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    allowed_hosts: list[str] = ["localhost", "127.0.0.1"]

    device: str = "auto"  # "auto" uses the GPU when there is one
    finetuned_run: str = Field(default="yolo26n-960-e40", pattern=r"^[A-Za-z0-9_-]+$")
    # The final comparison gave both models 960-pixel input, so both are served that way.
    baseline_image_size: int = Field(default=960, ge=32, le=1920, multiple_of=32)

    max_upload_bytes: int = Field(default=10_000_000, gt=0)
    max_pixels: int = Field(default=20_000_000, gt=0)
    max_side: int = Field(default=10_000, gt=0)
    min_side: int = Field(default=16, gt=0)
    max_pending: int = Field(default=4, gt=0)  # one image in progress plus the ones waiting

    max_video_bytes: int = Field(default=50_000_000, gt=0)
    max_video_seconds: float = Field(default=30, gt=0)
    max_video_long_side: int = Field(default=1920, gt=0)
    max_video_short_side: int = Field(default=1080, gt=0)
    max_queued_videos: int = Field(default=2, ge=0)  # besides the one being processed
    video_timeout_seconds: float = Field(default=300, gt=0)
    max_stored_videos: int = Field(default=10, gt=0)
    max_stored_bytes: int = Field(default=1_000_000_000, gt=0)
    video_ttl_seconds: float = Field(default=7200, gt=0)
    jobs_dir: Path = REPO_ROOT / "artifacts" / "jobs"

    # Recordings that ml.evaluate_research prepared for the Research Replay page.
    research_dir: Path = REPO_ROOT / "artifacts" / "research" / "scenarios"

    # Names of the saved reports that GET /api/v1/evaluation reads.
    reports_dir: Path = REPO_ROOT / "artifacts" / "evaluations"
    baseline_report: str = "baseline_holdout_960"
    finetuned_report: str = "yolo26n-960-e40_holdout"
    difference_report: str = "holdout_difference_960"
    errors_report: str = "yolo26n-960-e40_holdout_errors"
    tracking_report: str = "tracking_test"
    research_report: str = "research_test"
    speed_reports: list[str] = ["speed_960_cuda", "speed_960_cpu"]
