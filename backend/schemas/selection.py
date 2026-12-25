"""Esquemas Pydantic para selección de objetos y máscaras."""
from typing import Literal, Optional
from pydantic import BaseModel, Field


class SelectionPoint(BaseModel):
    x: int = Field(..., ge=0)
    y: int = Field(..., ge=0)
    label: Literal[0, 1] = Field(
        ..., description="1 = punto positivo (incluir), 0 = punto negativo (excluir)"
    )


class SelectionObject(BaseModel):
    object_id: str
    label: str
    color: str = "#00e5a3"
    category: str = "object"
    points_by_frame: dict[str, list[SelectionPoint]] = Field(default_factory=dict)


class CreateObjectRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=80)
    color: Optional[str] = "#00e5a3"
    category: str = "object"


class AddPointsRequest(BaseModel):
    frame_index: int = Field(..., ge=0)
    points: list[SelectionPoint] = Field(..., min_length=1)
    generate_mask: bool = True
    engine: Literal["grabcut", "sam2", "rembg_anime"] = "grabcut"
