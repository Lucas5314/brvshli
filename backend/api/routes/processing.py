"""Rutas de estado de motores de IA, ejecución de etapas del pipeline y seguimiento de trabajos."""
import json
from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.core.config import settings
from backend.core.job_manager import job_manager
from backend.core.storage import storage_manager
from backend.engines.depth_engine import DepthAnythingV2Engine, VideoDepthAnythingEngine
from backend.engines.matting_engine import AlphaMattingEngine
from backend.engines.pipeline_controller import PipelineController
from backend.engines.selection_engine import GrabCutSelectionEngine, SAM2SelectionEngine
from backend.engines.temporal_engine import (
    FarnebackTemporalEngine,
    RAFTOpticalFlowEngine,
    stabilize_masks_batch,
)
from backend.engines.tracking_engine import SAM2TrackingEngine
from backend.models.sam2_model import ModelNotAvailableError
from backend.schemas.processing import (
    AutoRemoveRequest,
    DepthRequest,
    MattingRequest,
    TemporalRequest,
    TrackingRequest,
)
from backend.utils.frame_utils import list_frame_files
from backend.utils.mask_utils import load_mask

router = APIRouter(prefix="/api/processing", tags=["processing"])


def _resolve_frames_dir(video_id: str) -> Path:
    proc_dir = settings.processing_dir / video_id / "frames"
    if list_frame_files(proc_dir):
        return proc_dir
    return storage_manager.video_frames_dir(video_id)


def _manual_keyframes(obj: dict) -> set[int]:
    return {int(k) for k in obj.get("points_by_frame", {}).keys() if str(k).isdigit()}


@router.get("/engines")
def get_engines_status() -> dict:
    return {
        "selection": [
            GrabCutSelectionEngine().status(),
            SAM2SelectionEngine().status(),
        ],
        "tracking": SAM2TrackingEngine().status(),
        "depth": [
            DepthAnythingV2Engine().status(),
            VideoDepthAnythingEngine().status(),
        ],
        "matting": AlphaMattingEngine().status(),
        "temporal": [
            FarnebackTemporalEngine().status(),
            RAFTOpticalFlowEngine().status(),
        ],
    }


@router.get("/{video_id}/status")
def get_pipeline_status(video_id: str) -> dict:
    """Devuelve el estado real de cada etapa en disco para poder reanudar trabajos."""
    meta = storage_manager.load_metadata(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")

    base = settings.processing_dir / video_id
    frames_dir = _resolve_frames_dir(video_id)
    depth_dir = base / "depth"
    matting_dir = base / "matting"
    output_dir = base / "output"
    masks_dir = storage_manager.video_masks_dir(video_id)
    report_path = masks_dir / "tracking_report.json"

    tracking_report = None
    if report_path.exists():
        tracking_report = json.loads(report_path.read_text(encoding="utf-8"))

    objects = storage_manager.load_objects(video_id)
    matting_count = len(list(matting_dir.rglob("frame_*.png"))) if matting_dir.exists() else 0
    depth_count = len(list_frame_files(depth_dir)) if depth_dir.exists() else 0
    rgba_count = len(list_frame_files(output_dir / "rgba_sequence")) if (output_dir / "rgba_sequence").exists() else 0

    return {
        "video_id": video_id,
        "frames_extracted": len(list_frame_files(frames_dir)),
        "objects_count": len(objects),
        "has_tracking_report": tracking_report is not None,
        "tracking_report": tracking_report,
        "depth_maps": depth_count,
        "matting_masks": matting_count,
        "rgba_frames": rgba_count,
        "exports": [p.name for p in output_dir.iterdir() if p.is_file()] if output_dir.exists() else [],
    }


@router.get("/{video_id}/pipeline-state")
def get_detailed_pipeline_state(video_id: str) -> dict:
    """Devuelve el estado detallado por etapa y por fotograma (`pipeline_state.json`)."""
    meta = storage_manager.load_metadata(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")
    state = PipelineController().load_state(video_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Aún no se ha ejecutado el pipeline automático.")
    return state


@router.post("/{video_id}/auto-remove")
def start_auto_remove(video_id: str, payload: AutoRemoveRequest) -> dict:
    """Ejecuta el pipeline completo automatizado fotograma a fotograma."""
    meta = storage_manager.load_metadata(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")

    all_objects = storage_manager.load_objects(video_id)
    if payload.object_ids:
        target_ids = set(payload.object_ids)
        targets = [o for o in all_objects if o["object_id"] in target_ids]
    else:
        targets = list(all_objects)

    if not targets:
        raise HTTPException(
            status_code=400,
            detail="Selecciona al menos un objeto en el primer fotograma antes de eliminar el fondo.",
        )

    controller = PipelineController()

    def _task(progress_cb=None):
        return controller.run(
            video_id=video_id,
            object_ids=payload.object_ids or None,
            seed_frame_index=payload.seed_frame_index,
            export_format=payload.export_format,
            preserve_audio=payload.preserve_audio,
            use_depth=payload.use_depth,
            depth_engine=payload.depth_engine,
            matting_mode=payload.matting_mode,
            temporal_engine=payload.temporal_engine,
            resume=payload.resume,
            allow_flow_fallback=payload.allow_flow_fallback,
            progress_cb=progress_cb,
        )

    job = job_manager.run_in_background("auto_remove", video_id, _task)
    return job.to_dict()


@router.post("/{video_id}/track")
def start_tracking(video_id: str, payload: TrackingRequest) -> dict:
    meta = storage_manager.load_metadata(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")

    tracking_engine = SAM2TrackingEngine()
    if not tracking_engine.adapter.is_available():
        raise HTTPException(
            status_code=503,
            detail=tracking_engine.status()["description"],
        )

    frames_dir = _resolve_frames_dir(video_id)
    if not list_frame_files(frames_dir):
        raise HTTPException(status_code=400, detail="Extrae los fotogramas antes de propagar máscaras.")

    all_objects = storage_manager.load_objects(video_id)
    target_ids = set(payload.object_ids) if payload.object_ids else {o["object_id"] for o in all_objects}
    targets = [o for o in all_objects if o["object_id"] in target_ids]
    if not targets:
        raise HTTPException(status_code=400, detail="No hay objetos seleccionados para seguir.")

    object_seeds: dict[str, dict] = {}
    manual_map: dict[str, set[int]] = {}
    for obj in targets:
        oid = obj["object_id"]
        manual_frames = _manual_keyframes(obj)
        manual_map[oid] = manual_frames
        seed_idx = payload.seed_frame_index or (min(manual_frames) if manual_frames else 1)

        mask_path = storage_manager.object_masks_dir(video_id, oid) / f"frame_{seed_idx:06d}.png"
        seed_mask = load_mask(mask_path) if mask_path.exists() else None
        pts = obj.get("points_by_frame", {}).get(str(seed_idx), [])
        pos_pts = [(p["x"], p["y"]) for p in pts if p["label"] == 1]
        neg_pts = [(p["x"], p["y"]) for p in pts if p["label"] == 0]

        if seed_mask is None and not pos_pts:
            continue

        object_seeds[oid] = {
            "frame_index": seed_idx,
            "mask": seed_mask,
            "positive_points": pos_pts,
            "negative_points": neg_pts,
        }

    if not object_seeds:
        raise HTTPException(
            status_code=400,
            detail="Ningún objeto seleccionado tiene máscara o puntos en el fotograma semilla.",
        )

    masks_base_dir = storage_manager.video_masks_dir(video_id)

    def _task(progress_cb=None):
        return tracking_engine.propagate_multi_objects(
            frames_dir=frames_dir,
            object_seeds=object_seeds,
            output_base_dir=masks_base_dir,
            reverse=payload.reverse,
            manual_keyframes_by_obj=manual_map,
            progress_cb=progress_cb,
        )

    job = job_manager.run_in_background("tracking", video_id, _task)
    return job.to_dict()


@router.post("/{video_id}/depth")
def start_depth_estimation(video_id: str, payload: DepthRequest) -> dict:
    meta = storage_manager.load_metadata(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")

    engine = (
        VideoDepthAnythingEngine()
        if payload.engine == "video_depth_anything"
        else DepthAnythingV2Engine()
    )
    if not engine.adapter.is_available():
        raise HTTPException(status_code=503, detail=engine.status()["description"])

    frames_dir = _resolve_frames_dir(video_id)
    depth_dir = settings.processing_dir / video_id / "depth"

    def _task(progress_cb=None):
        if payload.engine == "video_depth_anything":
            return engine.estimate_depth_batch(
                frames_dir,
                depth_dir,
                fps=float(meta.get("fps") or 25.0),
                segment_size=payload.batch_size,
                resume=payload.resume,
                progress_cb=progress_cb,
            )
        return engine.estimate_depth_batch(
            frames_dir,
            depth_dir,
            batch_size=payload.batch_size,
            resume=payload.resume,
            progress_cb=progress_cb,
        )

    job = job_manager.run_in_background("depth", video_id, _task)
    return job.to_dict()


@router.get("/{video_id}/depth/{frame_index}")
def get_depth_map(video_id: str, frame_index: int) -> FileResponse:
    path = settings.processing_dir / video_id / "depth" / f"frame_{frame_index:06d}.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Mapa de profundidad no encontrado.")
    return FileResponse(path, media_type="image/png")


@router.post("/{video_id}/matting")
def start_matting(video_id: str, payload: MattingRequest) -> dict:
    meta = storage_manager.load_metadata(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")

    engine = AlphaMattingEngine()
    if payload.mode == "pymatting" and not engine.adapter.is_available():
        raise HTTPException(status_code=503, detail=engine.status()["description"])

    all_objects = storage_manager.load_objects(video_id)
    object_ids = payload.object_ids or [o["object_id"] for o in all_objects]
    if not object_ids:
        raise HTTPException(status_code=400, detail="No hay objetos para refinar.")

    frames_dir = _resolve_frames_dir(video_id)
    masks_base = storage_manager.video_masks_dir(video_id)
    matting_base = settings.processing_dir / video_id / "matting"

    def _task(progress_cb=None):
        results = {}
        for i, oid in enumerate(object_ids):
            obj_cb = (
                (lambda pct, msg, _i=i: progress_cb((_i + pct / 100.0) / len(object_ids) * 100.0, f"[{oid}] {msg}"))
                if progress_cb
                else None
            )
            results[oid] = engine.refine_masks_batch(
                frames_dir=frames_dir,
                masks_dir=masks_base / oid,
                output_dir=matting_base / oid,
                mode=payload.mode,
                erode_size=payload.erode_size,
                dilate_size=payload.dilate_size,
                radius=payload.radius,
                resume=payload.resume,
                progress_cb=obj_cb,
            )
        return {"mode": payload.mode, "objects": results}

    job = job_manager.run_in_background("matting", video_id, _task)
    return job.to_dict()


@router.post("/{video_id}/temporal")
def start_temporal_stabilization(video_id: str, payload: TemporalRequest) -> dict:
    meta = storage_manager.load_metadata(video_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Vídeo no encontrado.")

    flow_engine = RAFTOpticalFlowEngine() if payload.engine == "raft" else FarnebackTemporalEngine()
    if payload.engine == "raft" and not flow_engine.is_available():
        raise HTTPException(status_code=503, detail=flow_engine.status()["description"])

    all_objects = storage_manager.load_objects(video_id)
    target_ids = set(payload.object_ids) if payload.object_ids else {o["object_id"] for o in all_objects}
    targets = [o for o in all_objects if o["object_id"] in target_ids]
    if not targets:
        raise HTTPException(status_code=400, detail="No hay objetos para estabilizar.")

    frames_dir = _resolve_frames_dir(video_id)
    masks_base = storage_manager.video_masks_dir(video_id)

    def _task(progress_cb=None):
        results = {}
        for i, obj in enumerate(targets):
            oid = obj["object_id"]
            obj_cb = (
                (lambda pct, msg, _i=i: progress_cb((_i + pct / 100.0) / len(targets) * 100.0, f"[{oid}] {msg}"))
                if progress_cb
                else None
            )
            try:
                results[oid] = stabilize_masks_batch(
                    frames_dir=frames_dir,
                    masks_dir=masks_base / oid,
                    output_dir=masks_base / oid,
                    engine=flow_engine,
                    temporal_weight=payload.temporal_weight,
                    iou_skip_threshold=payload.iou_skip_threshold,
                    manual_keyframes=_manual_keyframes(obj),
                    progress_cb=obj_cb,
                )
            except ModelNotAvailableError as exc:
                raise RuntimeError(str(exc)) from exc
        return {"engine": payload.engine, "objects": results}

    job = job_manager.run_in_background("temporal", video_id, _task)
    return job.to_dict()


@router.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> dict:
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
    return job.to_dict()


@router.get("/jobs")
def list_jobs(video_id: str | None = None) -> list[dict]:
    return job_manager.list_jobs(video_id=video_id)
