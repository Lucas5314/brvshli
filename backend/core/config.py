"""Configuración central de AI Video Background Remover."""
import os
from pathlib import Path
from pydantic import BaseModel

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
    _HAS_PYDANTIC_SETTINGS = True
except ImportError:
    BaseSettings = BaseModel  # type: ignore[assignment,misc]
    SettingsConfigDict = None  # type: ignore[assignment]
    _HAS_PYDANTIC_SETTINGS = False


class Settings(BaseSettings):  # type: ignore[valid-type,misc]
    """Parámetros configurables vía variables de entorno o .env."""

    if _HAS_PYDANTIC_SETTINGS:
        model_config = SettingsConfigDict(env_prefix="AVBR_", env_file=".env", extra="ignore")

    app_name: str = "AI Video Background Remover"
    app_version: str = "0.3.0"
    debug: bool = True

    base_dir: Path = Path(__file__).resolve().parents[2]
    storage_dir: Path = base_dir / "backend" / "storage"
    processing_dir: Path = base_dir / "processing"
    models_dir: Path = base_dir / "models"

    max_upload_size_mb: int = 1024
    allowed_extensions: tuple[str, ...] = (".mp4", ".mov", ".mkv", ".avi", ".webm")
    extraction_batch_size: int = 32
    default_frame_format: str = "png"

    # Optimización de inferencia
    prefer_fp16: bool = True
    use_onnx_runtime: bool = False

    # Checkpoints esperados (SAM 2.1, Depth Anything V2, Video Depth Anything, RAFT, Matting)
    sam2_checkpoint: Path = base_dir / "models" / "sam2" / "sam2.1_hiera_large.pt"
    depth_checkpoint: Path = base_dir / "models" / "depth" / "depth_anything_v2_vitl.pth"
    video_depth_checkpoint: Path = base_dir / "models" / "depth" / "video_depth_anything_vitl.pth"
    raft_checkpoint: Path = base_dir / "models" / "raft" / "raft_large.pth"
    matting_checkpoint: Path = base_dir / "models" / "matting" / "matting_model.pth"

    def model_post_init(self, __context: object) -> None:
        if not _HAS_PYDANTIC_SETTINGS:
            env_paths = (
                "sam2_checkpoint",
                "depth_checkpoint",
                "video_depth_checkpoint",
                "raft_checkpoint",
                "matting_checkpoint",
                "processing_dir",
                "storage_dir",
                "models_dir",
            )
            for name in env_paths:
                val = os.environ.get(f"AVBR_{name.upper()}")
                if val:
                    setattr(self, name, Path(val))

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    @property
    def frames_dir(self) -> Path:
        return self.storage_dir / "frames"

    @property
    def masks_dir(self) -> Path:
        return self.storage_dir / "masks"

    @property
    def exports_dir(self) -> Path:
        return self.storage_dir / "exports"

    def ensure_directories(self) -> None:
        for directory in (
            self.uploads_dir,
            self.frames_dir,
            self.masks_dir,
            self.exports_dir,
            self.processing_dir,
            self.models_dir / "sam2",
            self.models_dir / "depth",
            self.models_dir / "raft",
            self.models_dir / "matting",
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
