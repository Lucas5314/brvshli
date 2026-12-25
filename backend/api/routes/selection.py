"""Rutas para gestión de objetos seleccionados, puntos y máscaras."""
import uuid
import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.core.config import settings
from backend.core.storage import storage_manager
from backend.engines.selection_engine import GrabCutSelectionEngine, RembgSelectionEngine, SAM2SelectionEngine
from backend.models.sam2_model import ModelNotAvailableError
from backend.schemas.selection import AddPointsRequest, CreateObjectRequest
from backend.utils.frame_utils import find_frame_path, list_frame_files, read_frame
from backend.utils.mask_utils import save_mask

router = APIRouter(prefix="/api/selection", tags=["selection"])
grabcut_engine = GrabCutSelectionEngine()
sam2_engine = SAM2SelectionEngine()
rembg_anime_engine = RembgSelectionEngine(model_name="isnet-anime")


def _resolve_frames_dir(video_id: str):
    proc_dir = settings.processing_dir / video_id / "frames"
    if list_frame_files(proc_dir):
        return proc_dir
    return storage_manager.video_frames_dir(video_id)


@router.get("/{video_id}/objects")
def list_objects(video_id: str) -> dict:
    if not storage_manager.load_metadata(video_id):
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")
    return {"video_id": video_id, "objects": storage_manager.load_objects(video_id)}


@router.post("/{video_id}/objects")
def create_object(video_id: str, payload: CreateObjectRequest) -> dict:
    if not storage_manager.load_metadata(video_id):
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")
    objects = storage_manager.load_objects(video_id)
    obj = {
        "object_id": f"obj_{uuid.uuid4().hex[:8]}",
        "label": payload.label,
        "color": payload.color or "#00e5a3",
        "category": payload.category,
        "points_by_frame": {},
    }
    objects.append(obj)
    storage_manager.save_objects(video_id, objects)
    storage_manager.object_masks_dir(video_id, obj["object_id"])
    return obj


@router.delete("/{video_id}/objects/{object_id}")
def delete_object(video_id: str, object_id: str) -> dict:
    objects = storage_manager.load_objects(video_id)
    filtered = [o for o in objects if o["object_id"] != object_id]
    if len(filtered) == len(objects):
        raise HTTPException(status_code=404, detail="Objeto no encontrado.")
    storage_manager.save_objects(video_id, filtered)
    return {"deleted": True, "object_id": object_id}


@router.post("/{video_id}/objects/{object_id}/points")
def add_points_and_segment(video_id: str, object_id: str, payload: AddPointsRequest) -> dict:
    objects = storage_manager.load_objects(video_id)
    target = next((o for o in objects if o["object_id"] == object_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Objeto no encontrado.")

    frame_key = str(payload.frame_index)
    existing = target["points_by_frame"].get(frame_key, [])
    existing.extend([p.model_dump() for p in payload.points])
    target["points_by_frame"][frame_key] = existing
    storage_manager.save_objects(video_id, objects)

    mask_url = None
    if payload.generate_mask:
        frame_path = find_frame_path(_resolve_frames_dir(video_id), payload.frame_index)
        if not frame_path:
            raise HTTPException(status_code=404, detail="Fotograma no encontrado. Extrae los fotogramas primero.")
        frame_bgr = read_frame(frame_path)
        pos_pts = [(p["x"], p["y"]) for p in existing if p["label"] == 1]
        neg_pts = [(p["x"], p["y"]) for p in existing if p["label"] == 0]
        if not pos_pts:
            raise HTTPException(status_code=400, detail="Se requiere al menos un punto positivo (+).")

        engine = (
            sam2_engine
            if payload.engine == "sam2"
            else rembg_anime_engine
            if payload.engine == "rembg_anime"
            else grabcut_engine
        )
        try:
            mask = engine.segment_from_points(frame_bgr, pos_pts, neg_pts)
        except ModelNotAvailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        mask_path = storage_manager.object_masks_dir(video_id, object_id) / f"frame_{payload.frame_index:06d}.png"
        save_mask(mask_path, mask)
        mask_url = f"/api/selection/{video_id}/objects/{object_id}/mask/{payload.frame_index}"

    return {
        "object_id": object_id,
        "frame_index": payload.frame_index,
        "points": existing,
        "mask_url": mask_url,
    }


@router.delete("/{video_id}/objects/{object_id}/points/{frame_index}")
def clear_points(video_id: str, object_id: str, frame_index: int) -> dict:
    objects = storage_manager.load_objects(video_id)
    target = next((o for o in objects if o["object_id"] == object_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Objeto no encontrado.")
    target["points_by_frame"].pop(str(frame_index), None)
    storage_manager.save_objects(video_id, objects)
    mask_path = storage_manager.object_masks_dir(video_id, object_id) / f"frame_{frame_index:06d}.png"
    if mask_path.exists():
        mask_path.unlink()
    return {"cleared": True, "object_id": object_id, "frame_index": frame_index}


@router.put("/{video_id}/objects/{object_id}/mask/{frame_index}")
async def upload_manual_mask(
    video_id: str,
    object_id: str,
    frame_index: int,
    file: UploadFile = File(...),
) -> dict:
    """Permite corregir manualmente una máscara PNG y darle prioridad sobre el seguimiento."""
    objects = storage_manager.load_objects(video_id)
    target = next((o for o in objects if o["object_id"] == object_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Objeto no encontrado.")

    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    mask = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise HTTPException(status_code=400, detail="El archivo subido no es una imagen de máscara válida.")

    mask_path = storage_manager.object_masks_dir(video_id, object_id) / f"frame_{frame_index:06d}.png"
    save_mask(mask_path, mask)
    return {
        "updated": True,
        "object_id": object_id,
        "frame_index": frame_index,
        "mask_url": f"/api/selection/{video_id}/objects/{object_id}/mask/{frame_index}",
    }


@router.get("/{video_id}/objects/{object_id}/mask/{frame_index}")
def get_mask(video_id: str, object_id: str, frame_index: int) -> FileResponse:
    mask_path = storage_manager.object_masks_dir(video_id, object_id) / f"frame_{frame_index:06d}.png"
    if not mask_path.exists():
        raise HTTPException(status_code=404, detail="Máscara no encontrada para este fotograma.")
    return FileResponse(mask_path, media_type="image/png")
