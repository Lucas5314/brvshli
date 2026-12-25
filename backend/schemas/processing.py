"""Esquemas Pydantic para procesamiento y exportación."""
from typing import Literal, Optional
from pydantic import BaseModel, Field


class TrackingRequest(BaseModel):
    object_ids: list[str] = Field(
        default_factory=list,
        description="Lista de IDs de objeto a propagar. Vacío = todos los objetos con puntos o máscara.",
    )
    seed_frame_index: Optional[int] = Field(
        default=None,
        ge=1,
        description="Fotograma semilla (1-based) para propagar o corregir. Si es None, usa el primer fotograma con puntos/máscara.",
    )
    reverse: bool = Field(
        default=False,
        description="Si es True, propaga hacia atrás desde el fotograma semilla.",
    )


class DepthRequest(BaseModel):
    engine: Literal["depth_anything_v2", "video_depth_anything"] = "depth_anything_v2"
    batch_size: int = Field(default=8, ge=1, le=64)
    resume: bool = True


class MattingRequest(BaseModel):
    object_ids: list[str] = Field(default_factory=list)
    mode: Literal["pymatting", "guided_filter", "feather"] = "pymatting"
    erode_size: int = Field(default=8, ge=1, le=50)
    dilate_size: int = Field(default=12, ge=1, le=60)
    radius: int = Field(default=6, ge=1, le=30)
    resume: bool = True


class TemporalRequest(BaseModel):
    object_ids: list[str] = Field(default_factory=list)
    engine: Literal["farneback", "raft"] = "farneback"
    temporal_weight: float = Field(default=0.35, ge=0.0, le=0.7)
    iou_skip_threshold: float = Field(default=0.96, ge=0.5, le=1.0)


class ProcessingRequest(BaseModel):
    object_ids: list[str] = Field(default_factory=list)
    use_depth: bool = False
    use_matting: bool = False
    use_temporal: bool = False


class AutoRemoveRequest(BaseModel):
    object_ids: list[str] = Field(
        default_factory=list,
        description="IDs de objetos a conservar. Vacío = todos los objetos seleccionados.",
    )
    seed_frame_index: Optional[int] = Field(default=None, ge=1)
    export_format: Literal["webm_vp9", "mov_prores", "png_sequence"] = "webm_vp9"
    preserve_audio: bool = True
    use_depth: bool = True
    depth_engine: Literal["depth_anything_v2", "video_depth_anything"] = "depth_anything_v2"
    matting_mode: Literal["auto", "pymatting", "guided_filter", "feather"] = "auto"
    temporal_engine: Literal["auto", "raft", "farneback"] = "auto"
    resume: bool = True
    allow_flow_fallback: bool = False


class ExportRequest(BaseModel):
    object_ids: list[str] = Field(
        default_factory=list,
        description="Lista de IDs de objeto a conservar. Vacío = todos los objetos con máscara.",
    )
    export_format: Literal["png_sequence", "webm_vp9", "mov_prores"] = "webm_vp9"
    preserve_audio: bool = True
    feather_radius: int = Field(default=0, ge=0, le=25)
    prefer_matting_masks: bool = True
