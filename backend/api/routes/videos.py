"""Rutas para importar, listar, consultar y eliminar vídeos."""
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.core.config import settings
from backend.core.storage import storage_manager
from backend.engines.video_engine import VideoEngine
from backend.schemas.video import VideoMetadata
from backend.utils.frame_utils import list_frame_files

router = APIRouter(prefix="/api/videos", tags=["videos"])
video_engine = VideoEngine()


@router.get("", response_model=list[VideoMetadata])
def list_videos() -> list[dict]:
    return storage_manager.list_videos()


@router.post("/upload", response_model=VideoMetadata)
async def upload_video(file: UploadFile = File(...)) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Nombre de archivo inválido.")

    ext = Path(file.filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Formato no soportado ({ext}). Permitidos: {', '.join(settings.allowed_extensions)}",
        )

    video_id = str(uuid.uuid4())
    upload_dir = storage_manager.video_upload_dir(video_id)
    dest_path = upload_dir / f"source{ext}"

    size_bytes = 0
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    try:
        with dest_path.open("wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                size_bytes += len(chunk)
                if size_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"El vídeo supera el límite de {settings.max_upload_size_mb} MB.",
                    )
                buffer.write(chunk)
    except HTTPException:
        storage_manager.delete_video(video_id)
        raise
    except Exception as exc:
        storage_manager.delete_video(video_id)
        raise HTTPException(status_code=500, detail=f"Error al guardar el vídeo: {exc}") from exc

    try:
        probe = video_engine.get_metadata(dest_path)
    except Exception as exc:
        storage_manager.delete_video(video_id)
        raise HTTPException(status_code=400, detail=f"No se pudo leer el vídeo: {exc}") from exc

    metadata = {
        "video_id": video_id,
        "filename": file.filename,
        "file_path": str(dest_path),
        "size_bytes": size_bytes,
        "width": probe["width"],
        "height": probe["height"],
        "fps": probe["fps"],
        "frame_count": probe["frame_count"],
        "duration_seconds": probe["duration_seconds"],
        "has_audio": probe["has_audio"],
        "codec": probe["codec"],
        "frames_extracted": 0,
    }
    storage_manager.save_metadata(video_id, metadata)
    return metadata


@router.get("/{video_id}", response_model=VideoMetadata)
def get_video(video_id: str) -> dict:
    meta = storage_manager.load_metadata(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")
    frames = list_frame_files(storage_manager.video_frames_dir(video_id))
    meta["frames_extracted"] = len(frames)
    return meta


@router.delete("/{video_id}")
def delete_video(video_id: str) -> dict:
    meta = storage_manager.load_metadata(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")
    storage_manager.delete_video(video_id)
    return {"deleted": True, "video_id": video_id}
