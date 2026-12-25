"""Rutas para exportación RGBA y reconstrucción de vídeo con CompositionEngine."""
import json
from pathlib import Path
import cv2
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.core.config import settings
from backend.core.job_manager import job_manager
from backend.core.storage import storage_manager
from backend.engines.composition_engine import CompositionEngine
from backend.engines.export_engine import ExportEngine
from backend.schemas.processing import ExportRequest
from backend.utils.frame_utils import list_frame_files, read_frame
from backend.utils.mask_utils import combine_masks, feather_mask, load_mask

router = APIRouter(prefix="/api/export", tags=["export"])
export_engine = ExportEngine()
composition_engine = CompositionEngine()


@router.post("/{video_id}")
def start_export(video_id: str, payload: ExportRequest) -> dict:
    meta = storage_manager.load_metadata(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")

    all_objects = storage_manager.load_objects(video_id)
    object_ids = payload.object_ids or [o["object_id"] for o in all_objects]
    if not object_ids:
        raise HTTPException(status_code=400, detail="No hay objetos seleccionados para exportar.")

    proc_base = settings.processing_dir / video_id
    proc_frames = proc_base / "frames"
    frames_dir = proc_frames if list_frame_files(proc_frames) else storage_manager.video_frames_dir(video_id)
    masks_dir = storage_manager.video_masks_dir(video_id)
    matting_dir = proc_base / "matting"

    proc_output = proc_base / "output"
    proc_output.mkdir(parents=True, exist_ok=True)
    rgba_dir = proc_output / "rgba_sequence"
    rgba_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = proc_base / "manifest.json"
    audio_source = Path(meta["file_path"])
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("audio_path") and Path(manifest["audio_path"]).exists():
            audio_source = Path(manifest["audio_path"])

    manual_keyframes_by_obj = {
        o["object_id"]: {int(k) for k in o.get("points_by_frame", {}).keys() if str(k).isdigit()}
        for o in all_objects
    }

    def _task(progress_cb=None):
        frame_files = list_frame_files(frames_dir)
        if not frame_files:
            raise ValueError("No hay fotogramas extraídos para exportar.")

        total = len(frame_files)
        for idx, frame_path in enumerate(frame_files, start=1):
            bgr = read_frame(frame_path)
            h, w = bgr.shape[:2]
            frame_masks = []
            manual_masks = []
            for obj_id in object_ids:
                # Priorizar máscara refinada de Alpha Matting si existe
                refined_path = matting_dir / obj_id / f"frame_{idx:06d}.png"
                coarse_path = masks_dir / obj_id / f"frame_{idx:06d}.png"

                if payload.prefer_matting_masks and refined_path.exists():
                    frame_masks.append(load_mask(refined_path))
                elif coarse_path.exists():
                    frame_masks.append(load_mask(coarse_path))

                # La selección manual siempre conserva prioridad
                if idx in manual_keyframes_by_obj.get(obj_id, set()) and coarse_path.exists():
                    manual_masks.append(load_mask(coarse_path))

            combined = combine_masks(frame_masks, (h, w))
            if payload.feather_radius > 0:
                combined = feather_mask(combined, payload.feather_radius)
            priority = combine_masks(manual_masks, (h, w)) if manual_masks else None
            composed = composition_engine.compose_frame(bgr, combined, manual_priority_mask=priority)
            cv2.imwrite(str(rgba_dir / f"frame_{idx:06d}.png"), composed)
            if progress_cb and (idx % 5 == 0 or idx == total):
                progress_cb((idx / total) * 85.0, f"Componiendo RGBA {idx}/{total}...")

        if payload.export_format == "png_sequence":
            return {
                "format": "png_sequence",
                "exported_frames": total,
                "output_dir": str(rgba_dir),
            }

        ext = "webm" if payload.export_format == "webm_vp9" else "mov"
        output_video = proc_output / f"output_alpha.{ext}"
        export_engine.rebuild_video_with_alpha(
            rgba_dir,
            output_video,
            fps=float(meta.get("fps") or 25.0),
            source_video_path=audio_source,
            export_format=payload.export_format,
            preserve_audio=payload.preserve_audio,
            progress_cb=progress_cb,
        )
        # Mantener compatibilidad con descargas existentes en storage/exports
        legacy_out = storage_manager.video_exports_dir(video_id) / output_video.name
        legacy_out.write_bytes(output_video.read_bytes())
        return {
            "format": payload.export_format,
            "exported_frames": total,
            "download_url": f"/api/export/{video_id}/download/{output_video.name}",
            "filename": output_video.name,
            "output_path": str(output_video),
        }

    job = job_manager.run_in_background("export", video_id, _task)
    return job.to_dict()


@router.get("/{video_id}/download/{filename}")
def download_export(video_id: str, filename: str) -> FileResponse:
    proc_target = settings.processing_dir / video_id / "output" / filename
    if proc_target.exists():
        return FileResponse(proc_target, filename=filename)
    target = storage_manager.video_exports_dir(video_id) / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="Archivo exportado no encontrado.")
    return FileResponse(target, filename=filename)
