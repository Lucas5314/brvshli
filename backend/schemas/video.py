"""Esquemas Pydantic para vídeos y metadatos."""
from typing import Optional
from pydantic import BaseModel, Field


class VideoMetadata(BaseModel):
    video_id: str
    filename: str
    file_path: str
    size_bytes: int
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    has_audio: bool = False
    codec: Optional[str] = None
    frames_extracted: int = 0


class ExtractFramesRequest(BaseModel):
    batch_size: int = Field(default=32, ge=1, le=256)
    max_frames: Optional[int] = Field(default=None, ge=1)
    image_format: str = Field(default="png", pattern="^(png|jpg)$")
