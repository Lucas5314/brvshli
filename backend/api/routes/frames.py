"""Rutas para extracción y lectura de fotogramas (con soporte a FrameExtractionEngine)."""
import json
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.core.config import settings
from backend.core.job_manager import job_manager
from backend.core.storage import storage_manager
from backend.engines.frame_extraction_engine import FrameExtractionEngine
from backend.schemas.video import ExtractFramesRequest
from backend.utils.frame_utils import find_frame_path, list_frame_files

router = APIRouter(prefix="/api/frames", tags=["frames"])
extraction_engine = FrameExtractionEngine()


def _processing_frames_dir(video_id: str) -> Path:
    return settings.processing_dir / video_id / "frames"


def _resolve_frames_dir(video_id: str) -> Path:
    proc_dir = _processing_frames_dir(video_id)
    if list_frame_files(proc_dir):
        return proc_dir
    return storage_manager.video_frames_dir(video_id)


@router.post("/{video_id}/extract")
def extract_frames(video_id: str, payload: Optional[ExtractFramesRequest] = None) -> dict:
    meta = storage_manager.load_metadata(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")

    req = payload or ExtractFramesRequest()
    source_path = Path(meta["file_path"])

    def _task(progress_cb=None):
        manifest = extraction_engine.extract_all(
            source_path,
            settings.processing_dir,
            video_id,
            batch_size=req.batch_size,
            image_format=req.image_format,
            resume=True,
            progress_cb=progress_cb,
        )
        updated = storage_manager.load_metadata(video_id)
        if updated:
            updated["frames_extracted"] = manifest["frame_count"]
            updated["processing_dir"] = str(settings.processing_dir / video_id)
            updated["audio_path"] = manifest.get("audio_path")
            storage_manager.save_metadata(video_id, updated)
        return {
            "extracted_frames": manifest["frame_count"],
            "audio_path": manifest.get("audio_path"),
            "processing_dir": str(settings.processing_dir / video_id),
        }

    job = job_manager.run_in_background("extract_frames", video_id, _task)
    return job.to_dict()


@router.get("/{video_id}/manifest")
def get_manifest(video_id: str) -> dict:
    manifest_path = settings.processing_dir / video_id / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Manifiesto no encontrado. Extrae los fotogramas primero.")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@router.get("/{video_id}")
def list_frames(video_id: str) -> dict:
    meta = storage_manager.load_metadata(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")
    frames_dir = _resolve_frames_dir(video_id)
    files = list_frame_files(frames_dir)
    return {
        "video_id": video_id,
        "count": len(files),
        "source_dir": str(frames_dir),
        "frames": [
            {"index": idx, "filename": p.name, "url": f"/api/frames/{video_id}/{idx}"}
            for idx, p in enumerate(files, start=1)
        ],
    }


@router.get("/{video_id}/{frame_index}")
def get_frame(video_id: str, frame_index: int) -> FileResponse:
    frames_dir = _resolve_frames_dir(video_id)
    path = find_frame_path(frames_dir, frame_index)
    if not path:
        raise HTTPException(status_code=404, detail=f"Fotograma {frame_index} no encontrado.")
    return FileResponse(path)
