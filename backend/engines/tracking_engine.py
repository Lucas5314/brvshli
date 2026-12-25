"""Motor de seguimiento temporal de objetos con SAM 2.1 y detección de oclusiones/pérdidas."""
from abc import ABC, abstractmethod
import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional
import cv2
import numpy as np

from backend.engines.composition_engine import snap_mask_to_lineart
from backend.models.sam2_model import ModelNotAvailableError, SAM2ModelAdapter
from backend.utils.frame_utils import list_frame_files
from backend.utils.mask_utils import load_mask, save_mask


class BaseTrackingEngine(ABC):
    @abstractmethod
    def status(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def propagate_masks(
        self,
        frames_dir: Path,
        seed_frame_index: int,
        object_id: str,
        output_masks_dir: Path,
        seed_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        ...


def analyze_tracking_health(
    masks_dir: Path,
    total_frames: int,
    *,
    area_drop_ratio: float = 0.25,
    disappear_pixel_threshold: int = 16,
) -> dict[str, Any]:
    """Analiza continuidad de máscaras para detectar desapariciones, reapariciones y pérdidas."""
    events: list[dict[str, Any]] = []
    prev_area: Optional[int] = None
    missing_state = False
    present_count = 0

    for idx in range(1, total_frames + 1):
        mask_path = masks_dir / f"frame_{idx:06d}.png"
        if not mask_path.exists():
            if not missing_state and prev_area is not None:
                events.append({"frame_index": idx, "type": "missing_mask"})
                missing_state = True
            continue

        mask = load_mask(mask_path)
        area = int(np.count_nonzero(mask > 127))

        if area < disappear_pixel_threshold:
            if not missing_state and prev_area is not None and prev_area >= disappear_pixel_threshold:
                events.append({
                    "frame_index": idx,
                    "type": "disappearance_or_occlusion",
                    "prev_area": prev_area,
                    "curr_area": area,
                })
                missing_state = True
        else:
            present_count += 1
            if missing_state:
                events.append({
                    "frame_index": idx,
                    "type": "reappearance",
                    "curr_area": area,
                })
                missing_state = False
            elif prev_area is not None and prev_area > disappear_pixel_threshold:
                ratio = area / max(prev_area, 1)
                if ratio < area_drop_ratio:
                    events.append({
                        "frame_index": idx,
                        "type": "possible_tracking_loss",
                        "prev_area": prev_area,
                        "curr_area": area,
                        "ratio": round(ratio, 3),
                    })
        prev_area = area

    return {
        "total_frames": total_frames,
        "frames_with_object": present_count,
        "events": events,
        "needs_review": any(e["type"] in ("possible_tracking_loss", "disappearance_or_occlusion") for e in events),
    }


class SAM2TrackingEngine(BaseTrackingEngine):
    """Propagación temporal multi-objeto usando SAM2VideoPredictor en CUDA/CPU."""

    def __init__(self, adapter: Optional[SAM2ModelAdapter] = None) -> None:
        self.adapter = adapter or SAM2ModelAdapter()

    def status(self) -> dict[str, Any]:
        available = self.adapter.is_available()
        return {
            "engine": "sam2_tracking",
            "available": available,
            "checkpoint": str(self.adapter.checkpoint_path),
            "description": (
                "Seguimiento SAM 2.1 listo."
                if available
                else "Seguimiento temporal no disponible: falta checkpoint o `sam2`/`torch`."
            ),
        }

    def propagate_masks(
        self,
        frames_dir: Path,
        seed_frame_index: int,
        object_id: str,
        output_masks_dir: Path,
        seed_mask: np.ndarray | None = None,
        *,
        positive_points: Optional[list[tuple[int, int]]] = None,
        negative_points: Optional[list[tuple[int, int]]] = None,
        reverse: bool = False,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict[str, Any]:
        """Propaga una máscara de objeto desde `seed_frame_index` (1-based) a los demás fotogramas."""
        return self.propagate_multi_objects(
            frames_dir=frames_dir,
            object_seeds={
                object_id: {
                    "frame_index": seed_frame_index,
                    "mask": seed_mask,
                    "positive_points": positive_points or [],
                    "negative_points": negative_points or [],
                }
            },
            output_base_dir=output_masks_dir.parent if output_masks_dir.name == object_id else output_masks_dir,
            reverse=reverse,
            progress_cb=progress_cb,
        )

    def propagate_multi_objects(
        self,
        frames_dir: Path,
        object_seeds: dict[str, dict[str, Any]],
        output_base_dir: Path,
        *,
        reverse: bool = False,
        manual_keyframes_by_obj: Optional[dict[str, set[int]]] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict[str, Any]:
        """Propaga múltiples objetos manteniendo sus IDs y respetando keyframes manuales."""
        if not self.adapter.is_available():
            raise ModelNotAvailableError(
                "TrackingEngine (SAM 2.1) no está disponible. Verifica checkpoint, `torch` y `sam2`."
            )

        import torch

        frame_files = list_frame_files(frames_dir)
        total_frames = len(frame_files)
        if total_frames == 0:
            raise ValueError("No hay fotogramas en el directorio para propagar máscaras.")

        output_base_dir = Path(output_base_dir)
        output_base_dir.mkdir(parents=True, exist_ok=True)

        # Mapeo determinista de object_id (string) -> ID entero para SAM 2.1
        obj_id_to_int = {oid: i for i, oid in enumerate(sorted(object_seeds.keys()), start=1)}
        int_to_obj_id = {v: k for k, v in obj_id_to_int.items()}
        for oid in object_seeds:
            (output_base_dir / oid).mkdir(parents=True, exist_ok=True)

        predictor = self.adapter.load_video_predictor()
        device = self.adapter.device
        autocast_ctx = self.adapter._autocast_ctx()

        saved_by_obj = {oid: 0 for oid in object_seeds}
        manual_map = manual_keyframes_by_obj or {}

        # SAM 2.1 VideoPredictor exige archivos JPEG numerados (ignora .png)
        jpg_dir_obj = tempfile.TemporaryDirectory(prefix="sam2_jpg_")
        sam2_frames_dir = Path(jpg_dir_obj.name)
        for idx, fpath in enumerate(frame_files):
            if fpath.suffix.lower() in (".jpg", ".jpeg"):
                out_jpg = sam2_frames_dir / f"{idx:06d}.jpg"
                out_jpg.write_bytes(fpath.read_bytes())
            else:
                img = cv2.imread(str(fpath))
                if img is not None:
                    cv2.imwrite(str(sam2_frames_dir / f"{idx:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

        with torch.inference_mode(), autocast_ctx:
            try:
                state = predictor.init_state(video_path=str(sam2_frames_dir))
                for oid, seed in object_seeds.items():
                    sam_oid = obj_id_to_int[oid]
                    # Convertir de índice 1-based de la API a 0-based de SAM 2.1
                    api_frame_idx = int(seed["frame_index"])
                    sam_frame_idx = max(0, min(total_frames - 1, api_frame_idx - 1))

                    seed_mask = seed.get("mask")
                    pos_pts = seed.get("positive_points") or []
                    neg_pts = seed.get("negative_points") or []

                    if seed_mask is not None:
                        mask_bool = (seed_mask > 127).astype(bool)
                        predictor.add_new_mask(
                            inference_state=state,
                            frame_idx=sam_frame_idx,
                            obj_id=sam_oid,
                            mask=mask_bool,
                        )
                    elif pos_pts:
                        coords = np.array(
                            [[float(x), float(y)] for x, y in pos_pts]
                            + [[float(x), float(y)] for x, y in neg_pts],
                            dtype=np.float32,
                        )
                        labels = np.array([1] * len(pos_pts) + [0] * len(neg_pts), dtype=np.int32)
                        predictor.add_new_points_or_box(
                            inference_state=state,
                            frame_idx=sam_frame_idx,
                            obj_id=sam_oid,
                            points=coords,
                            labels=labels,
                        )

                processed = 0
                for sam_frame_idx, obj_ids, mask_logits in predictor.propagate_in_video(
                    state,
                    reverse=reverse,
                ):
                    api_frame_idx = int(sam_frame_idx) + 1
                    for idx, sam_oid in enumerate(obj_ids):
                        oid = int_to_obj_id.get(int(sam_oid))
                        if not oid:
                            continue
                        # Respetar siempre selecciones manuales existentes
                        if api_frame_idx in manual_map.get(oid, set()):
                            continue
                        mask_2d = (mask_logits[idx, 0] > 0.0).detach().cpu().numpy().astype(np.uint8) * 255
                        frame_idx_0 = max(0, min(total_frames - 1, int(sam_frame_idx)))
                        frame_bgr = cv2.imread(str(frame_files[frame_idx_0]))
                        if frame_bgr is not None:
                            mask_2d = snap_mask_to_lineart(frame_bgr, mask_2d)
                        out_path = output_base_dir / oid / f"frame_{api_frame_idx:06d}.png"
                        save_mask(out_path, mask_2d)
                        saved_by_obj[oid] += 1

                    processed += 1
                    if progress_cb and (processed % 5 == 0 or processed == total_frames):
                        pct = min(98.0, (processed / max(total_frames, 1)) * 98.0)
                        progress_cb(pct, f"Propagando máscaras SAM 2.1 ({processed}/{total_frames})...")
            finally:
                jpg_dir_obj.cleanup()
                if device == "cuda":
                    torch.cuda.empty_cache()

        reports = {
            oid: analyze_tracking_health(output_base_dir / oid, total_frames)
            for oid in object_seeds
        }
        report_path = output_base_dir / "tracking_report.json"
        report_path.write_text(
            json.dumps({"saved_by_object": saved_by_obj, "health": reports}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if progress_cb:
            progress_cb(100.0, "Seguimiento SAM 2.1 completado.")

        return {
            "engine": "sam2_tracking",
            "frames_saved": sum(saved_by_obj.values()),
            "saved_by_object": saved_by_obj,
            "health": reports,
            "output_dir": str(output_base_dir),
            "report_path": str(report_path),
        }
