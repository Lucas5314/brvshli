"""Controlador central del pipeline automatizado fotograma a fotograma."""
from __future__ import annotations

import gc
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from backend.core.config import settings
from backend.core.storage import storage_manager
from backend.engines.composition_engine import CompositionEngine
from backend.engines.depth_engine import DepthAnythingV2Engine, VideoDepthAnythingEngine
from backend.engines.export_engine import ExportEngine
from backend.engines.frame_extraction_engine import FrameExtractionEngine
from backend.engines.matting_engine import AlphaMattingEngine, guided_filter_gray
from backend.engines.temporal_engine import (
    BaseTemporalEngine,
    FarnebackTemporalEngine,
    RAFTOpticalFlowEngine,
    compute_mask_iou,
    warp_mask_with_flow,
)
from backend.engines.tracking_engine import SAM2TrackingEngine
from backend.utils.frame_utils import list_frame_files, read_frame, save_rgba_frame
from backend.utils.mask_utils import combine_masks, load_mask, save_mask


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _release_if_possible(obj: Any) -> None:
    if obj is None:
        return
    release_fn = getattr(obj, "release", None)
    if callable(release_fn):
        try:
            release_fn()
        except Exception:
            pass


def _manual_keyframes(obj: dict[str, Any]) -> set[int]:
    return {int(k) for k in obj.get("points_by_frame", {}).keys() if str(k).isdigit()}


def _remove_small_islands(alpha_u8: np.ndarray, min_area: int) -> np.ndarray:
    """Elimina manchas/ruido desconectados muy pequeños fuera del objeto principal."""
    binary = (alpha_u8 > 127).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 2:
        return alpha_u8

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max()) if areas.size else 0
    if max_area < min_area:
        return alpha_u8

    keep_mask = np.zeros_like(binary, dtype=bool)
    for label_idx in range(1, num_labels):
        if int(stats[label_idx, cv2.CC_STAT_AREA]) >= min_area:
            keep_mask |= labels == label_idx

    cleaned = alpha_u8.copy()
    cleaned[~keep_mask & (alpha_u8 > 0)] = 0
    return cleaned


def _count_small_islands(alpha_u8: np.ndarray, min_area: int) -> int:
    binary = (alpha_u8 > 127).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 2:
        return 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.size == 0 or int(areas.max()) < min_area:
        return 0
    return int(np.sum((areas > 0) & (areas < min_area)))


def _tighten_halo_edges(frame_bgr: np.ndarray, alpha_u8: np.ndarray) -> np.ndarray:
    """Reduce halos/sangrado en bordes semitransparentes usando filtro guiado."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    guided = guided_filter_gray(gray, alpha_u8, radius=4, eps=1e-4)
    # Suaviza únicamente la banda de transición para no destruir transparencia válida ni interior
    band = (alpha_u8 > 8) & (alpha_u8 < 247)
    out = alpha_u8.copy()
    if np.any(band):
        f = guided[band].astype(np.float32) / 255.0
        # Contraste leve hacia 0/1 para limpiar halo residual del fondo
        f = np.clip((f - 0.15) / 0.70, 0.0, 1.0)
        out[band] = np.round(f * 255.0).astype(np.uint8)
    return out


def _clamp_alpha_with_fine_edge_protection(
    original_bgr: np.ndarray,
    coarse_mask_u8: np.ndarray,
    refined_alpha_u8: np.ndarray,
    *,
    outer_pad_px: int = 2,
    core_erode_px: int = 3,
    band_px: int = 4,
) -> np.ndarray:
    """Restringe la máscara tras PyMatting a la silueta real y protege bordes finos.

    - Fuera de `coarse` + `outer_pad_px`: alpha = 0 (cero desborde respecto a la máscara previa).
    - Dentro del núcleo erosionado: alpha conserva >= 255 (cero agujeros internos).
    - En la banda fina (2–4 px): si un píxel pertenece al color del objeto más que al fondo,
      evita que el matting lo borre o lo vuelva semitransparente de más.
    """
    h, w = original_bgr.shape[:2]
    coarse = coarse_mask_u8
    if coarse.shape[:2] != (h, w):
        coarse = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_NEAREST)
    out = refined_alpha_u8.copy()
    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)

    fg_bin = (coarse > 127).astype(np.uint8)
    if not np.any(fg_bin):
        return np.zeros((h, w), dtype=np.uint8)

    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outer_pad_px * 2 + 1, outer_pad_px * 2 + 1))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (core_erode_px * 2 + 1, core_erode_px * 2 + 1))
    outer_allowed = cv2.dilate(fg_bin, k_out) > 0
    core_keep = cv2.erode(fg_bin, k_in) > 0

    # 1. Barrera estricta exterior: ningún píxel fuera de la máscara (+ margen mínimo) puede sobrevivir
    out[~outer_allowed] = 0

    # 2. Núcleo protegido: nunca perforar el interior sólido
    out[core_keep] = np.maximum(out[core_keep], 255)

    # 3. Protección de píxeles finos en banda estrecha dentro de la máscara original
    fine_band = (fg_bin > 0) & (~core_keep)
    if np.any(fine_band):
        r = max(3, int(band_px) * 2 + 1)
        ksize = (r, r)
        f_bgr = original_bgr.astype(np.float32)
        w_fg = (fg_bin > 0).astype(np.float32)
        w_bg = (~outer_allowed).astype(np.float32)

        fg_mean = cv2.boxFilter(f_bgr * w_fg[:, :, None], cv2.CV_32F, ksize, normalize=False) / np.maximum(
            cv2.boxFilter(w_fg, cv2.CV_32F, ksize, normalize=False)[:, :, None], 1e-4
        )
        bg_mean = cv2.boxFilter(f_bgr * w_bg[:, :, None], cv2.CV_32F, ksize, normalize=False) / np.maximum(
            cv2.boxFilter(w_bg, cv2.CV_32F, ksize, normalize=False)[:, :, None], 1e-4
        )
        dist_fg = np.linalg.norm(f_bgr - fg_mean, axis=2)
        dist_bg = np.linalg.norm(f_bgr - bg_mean, axis=2)
        protect = fine_band & (dist_fg * 1.05 < dist_bg) & (out < 235)
        out[protect] = np.maximum(out[protect], 240)

    return out


class PipelineController:
    """Orquesta extracción, selección inicial, profundidad, tracking, procesamiento por frame, QC y reconstrucción."""

    def __init__(
        self,
        *,
        extraction_engine: Optional[FrameExtractionEngine] = None,
        depth_engine: Optional[DepthAnythingV2Engine] = None,
        video_depth_engine: Optional[VideoDepthAnythingEngine] = None,
        tracking_engine: Optional[SAM2TrackingEngine] = None,
        matting_engine: Optional[AlphaMattingEngine] = None,
        temporal_engine: Optional[BaseTemporalEngine] = None,
        raft_engine: Optional[RAFTOpticalFlowEngine] = None,
        composition_engine: Optional[CompositionEngine] = None,
        export_engine: Optional[ExportEngine] = None,
    ) -> None:
        self.extraction_engine = extraction_engine or FrameExtractionEngine()
        self.depth_engine = depth_engine or DepthAnythingV2Engine()
        self.video_depth_engine = video_depth_engine or VideoDepthAnythingEngine()
        self.tracking_engine = tracking_engine or SAM2TrackingEngine()
        self.matting_engine = matting_engine or AlphaMattingEngine()
        self.temporal_engine = temporal_engine or FarnebackTemporalEngine()
        self.raft_engine = raft_engine or RAFTOpticalFlowEngine()
        self.composition_engine = composition_engine or CompositionEngine()
        self.export_engine = export_engine or ExportEngine()

    def state_path(self, video_id: str) -> Path:
        return settings.processing_dir / video_id / "pipeline_state.json"

    def load_state(self, video_id: str) -> Optional[dict[str, Any]]:
        path = self.state_path(video_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _save_state(self, video_id: str, state: dict[str, Any]) -> None:
        state["updated_at"] = _utc_now()
        path = self.state_path(video_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def _propagate_with_optical_flow(
        self,
        frames_dir: Path,
        object_seeds: dict[str, dict[str, Any]],
        masks_base_dir: Path,
        manual_keyframes_by_obj: dict[str, set[int]],
        flow_engine: BaseTemporalEngine,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict[str, Any]:
        """Fallback explícito por flujo óptico cuando SAM 2.1 no está disponible."""
        frame_files = list_frame_files(frames_dir)
        total = len(frame_files)
        generated = 0

        for obj_idx, (oid, seed) in enumerate(object_seeds.items()):
            seed_frame = int(seed["frame_index"])
            obj_dir = masks_base_dir / oid
            obj_dir.mkdir(parents=True, exist_ok=True)
            seed_mask = seed.get("mask")
            if seed_mask is None:
                seed_path = obj_dir / f"frame_{seed_frame:06d}.png"
                if seed_path.exists():
                    seed_mask = load_mask(seed_path)
            if seed_mask is None:
                continue
            manual_frames = manual_keyframes_by_obj.get(oid, set())

            # Hacia adelante
            prev_bgr = read_frame(frame_files[seed_frame - 1])
            prev_mask = seed_mask
            for idx in range(seed_frame + 1, total + 1):
                curr_bgr = read_frame(frame_files[idx - 1])
                out_path = obj_dir / f"frame_{idx:06d}.png"
                if idx in manual_frames and out_path.exists():
                    prev_mask = load_mask(out_path)
                else:
                    flow = flow_engine.compute_optical_flow(prev_bgr, curr_bgr)
                    warped = warp_mask_with_flow(prev_mask, flow)
                    warped = (warped > 127).astype(np.uint8) * 255
                    save_mask(out_path, warped)
                    prev_mask = warped
                    generated += 1
                prev_bgr = curr_bgr
                if progress_cb and (idx % 5 == 0 or idx == total):
                    progress_cb(
                        ((obj_idx + idx / max(total, 1)) / max(len(object_seeds), 1)) * 100.0,
                        f"Propagación por flujo óptico [{oid}] {idx}/{total}...",
                    )

            # Hacia atrás
            prev_bgr = read_frame(frame_files[seed_frame - 1])
            prev_mask = seed_mask
            for idx in range(seed_frame - 1, 0, -1):
                curr_bgr = read_frame(frame_files[idx - 1])
                out_path = obj_dir / f"frame_{idx:06d}.png"
                if idx in manual_frames and out_path.exists():
                    prev_mask = load_mask(out_path)
                else:
                    flow = flow_engine.compute_optical_flow(prev_bgr, curr_bgr)
                    warped = warp_mask_with_flow(prev_mask, flow)
                    warped = (warped > 127).astype(np.uint8) * 255
                    save_mask(out_path, warped)
                    prev_mask = warped
                    generated += 1
                prev_bgr = curr_bgr

        return {"engine": flow_engine.status()["engine"], "generated_masks": generated}

    def check_frame_quality(
        self,
        alpha_u8: np.ndarray,
        *,
        prev_alpha: Optional[np.ndarray] = None,
        warped_prev_alpha: Optional[np.ndarray] = None,
        is_manual_keyframe: bool = False,
        iou_threshold: float = 0.60,
        area_drop_ratio: float = 0.45,
        halo_ratio_threshold: float = 0.25,
    ) -> dict[str, Any]:
        """Analiza un fotograma Alpha procesado y detecta defectos objetivos."""
        h, w = alpha_u8.shape[:2]
        total_px = max(1, h * w)
        fg_mask = alpha_u8 > 127
        fg_area = int(np.count_nonzero(fg_mask))
        area_ratio = fg_area / total_px
        issues: list[str] = []

        # 1. Máscara vacía cuando antes había objeto
        prev_ratio = (int(np.count_nonzero(prev_alpha > 127)) / total_px) if prev_alpha is not None else 0.0
        if fg_area == 0 and prev_ratio > 0.005:
            issues.append("empty_alpha")

        # 2. Pérdida brusca de área (posible parte del objeto perdida)
        if prev_ratio > 0.005 and fg_area > 0 and area_ratio < prev_ratio * (1.0 - area_drop_ratio):
            issues.append("area_drop")

        # 3. Restos de fondo / islas de ruido desconectadas
        min_island = max(16, int(0.002 * total_px))
        small_islands = _count_small_islands(alpha_u8, min_island)
        if small_islands > 0:
            issues.append("noise_islands")

        # 4. Halo o sangrado excesivo en bordes semitransparentes
        if fg_area > 0:
            semi_px = int(np.count_nonzero((alpha_u8 > 10) & (alpha_u8 < 245)))
            if (semi_px / fg_area) > halo_ratio_threshold:
                issues.append("edge_halo")

        # 5. Inconsistencia temporal respecto al fotograma anterior proyectado con flujo óptico
        iou_val: Optional[float] = None
        if warped_prev_alpha is not None and not is_manual_keyframe:
            iou_val = round(compute_mask_iou(alpha_u8, warped_prev_alpha), 4)
            if iou_val < iou_threshold and (prev_ratio > 0.002 or area_ratio > 0.002):
                issues.append("temporal_inconsistency")

        return {
            "passed": len(issues) == 0,
            "issues": issues,
            "area_ratio": round(area_ratio, 6),
            "small_islands": small_islands,
            "iou_vs_warped_prev": iou_val,
        }

    def run(
        self,
        video_id: str,
        *,
        object_ids: Optional[list[str]] = None,
        seed_frame_index: Optional[int] = None,
        export_format: str = "webm_vp9",
        preserve_audio: bool = True,
        use_depth: bool = True,
        depth_engine: str = "depth_anything_v2",
        matting_mode: str = "auto",
        temporal_engine: str = "auto",
        resume: bool = True,
        allow_flow_fallback: bool = False,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict[str, Any]:
        """Ejecuta el pipeline completo de eliminación de fondo fotograma a fotograma."""
        meta = storage_manager.load_metadata(video_id)
        if not meta:
            raise ValueError(f"Vídeo no encontrado: {video_id}")

        video_path_str = meta.get("stored_path") or meta.get("video_path")
        video_path = Path(video_path_str) if video_path_str else None
        if video_path is None or not video_path.exists():
            upload_dir = storage_manager.video_upload_dir(video_id)
            candidates = [
                c for c in upload_dir.iterdir()
                if c.is_file() and c.suffix.lower() in (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")
            ]
            video_path = candidates[0] if candidates else None
        if not video_path or not video_path.exists():
            raise ValueError(f"Archivo de vídeo original no encontrado para {video_id}.")

        base_dir = settings.processing_dir / video_id
        frames_dir = base_dir / "frames"
        depth_dir = base_dir / "depth"
        matting_dir = base_dir / "matting"
        output_dir = base_dir / "output"
        rgba_dir = output_dir / "rgba_sequence"
        masks_base_dir = storage_manager.video_masks_dir(video_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        rgba_dir.mkdir(parents=True, exist_ok=True)

        state: dict[str, Any] = {
            "video_id": video_id,
            "status": "running",
            "current_stage": "decomposition",
            "started_at": _utc_now(),
            "updated_at": _utc_now(),
            "completed_at": None,
            "export_format": export_format,
            "preserve_audio": preserve_audio,
            "warnings": [],
            "stages": {
                "decomposition": {"status": "pending", "detail": ""},
                "initial_selection": {"status": "pending", "detail": ""},
                "depth": {"status": "pending", "detail": ""},
                "tracking": {"status": "pending", "detail": ""},
                "per_frame_processing": {"status": "pending", "detail": ""},
                "quality_check": {"status": "pending", "detail": ""},
                "reconstruction": {"status": "pending", "detail": ""},
            },
            "frames": {},
            "summary": {},
        }
        self._save_state(video_id, state)

        def _report(pct: float, msg: str) -> None:
            if progress_cb:
                progress_cb(pct, msg)

        try:
            # 1. Descomposición del vídeo (FFmpeg -> PNG ordenados + audio separado + manifest)
            _report(2.0, "Etapa 1/7: Descomponiendo vídeo en fotogramas individuales...")
            manifest = self.extraction_engine.extract_all(
                video_path=video_path,
                processing_root=settings.processing_dir,
                video_key=video_id,
                resume=resume,
                progress_cb=lambda p, m: _report(2.0 + p * 0.10, f"Etapa 1/7: {m}"),
            )
            frame_files = list_frame_files(frames_dir)
            total_frames = len(frame_files)
            if total_frames == 0:
                raise RuntimeError("No se pudieron extraer fotogramas del vídeo.")

            fps = float(manifest.get("fps") or meta.get("fps") or 25.0)
            audio_path_str = manifest.get("audio_path")
            audio_path = Path(audio_path_str) if audio_path_str and Path(audio_path_str).exists() else None

            state["frame_count"] = total_frames
            state["fps"] = fps
            state["width"] = int(manifest.get("width") or meta.get("width") or 0)
            state["height"] = int(manifest.get("height") or meta.get("height") or 0)
            state["duration_seconds"] = float(manifest.get("duration_seconds") or meta.get("duration_seconds") or 0.0)
            state["stages"]["decomposition"] = {
                "status": "completed",
                "detail": f"{total_frames} fotogramas extraídos ({fps:.2f} fps).",
            }
            for idx in range(1, total_frames + 1):
                state["frames"][str(idx)] = {
                    "depth": False,
                    "mask": False,
                    "matted": False,
                    "composed": False,
                    "manual_keyframe": False,
                    "qc_passed": False,
                    "qc_reprocessed": False,
                    "qc_issues": [],
                    "area_ratio": 0.0,
                    "iou_vs_warped_prev": None,
                    "error": None,
                }
            self._save_state(video_id, state)

            # 2. Validación de la selección inicial de objetos
            state["current_stage"] = "initial_selection"
            _report(13.0, "Etapa 2/7: Verificando selección inicial de objetos...")
            all_objects = storage_manager.load_objects(video_id)
            if object_ids:
                requested = set(object_ids)
                targets = [o for o in all_objects if o["object_id"] in requested]
            else:
                targets = list(all_objects)

            if not targets:
                raise ValueError(
                    "No hay objetos seleccionados. Selecciona al menos un objeto en el primer fotograma."
                )

            target_ids = [o["object_id"] for o in targets]
            manual_map: dict[str, set[int]] = {}
            all_manual_frames: set[int] = set()
            object_seeds: dict[str, dict[str, Any]] = {}

            for obj in targets:
                oid = obj["object_id"]
                m_frames = _manual_keyframes(obj)
                manual_map[oid] = m_frames
                all_manual_frames.update(m_frames)

                seed_idx = seed_frame_index or (min(m_frames) if m_frames else 1)
                mask_path = masks_base_dir / oid / f"frame_{seed_idx:06d}.png"
                seed_mask = load_mask(mask_path) if mask_path.exists() else None
                pts = obj.get("points_by_frame", {}).get(str(seed_idx), [])
                pos_pts = [(p["x"], p["y"]) for p in pts if p["label"] == 1]
                neg_pts = [(p["x"], p["y"]) for p in pts if p["label"] == 0]

                if seed_mask is None and not pos_pts:
                    # Buscar cualquier máscara existente del objeto como semilla
                    existing_masks = sorted((masks_base_dir / oid).glob("frame_*.png")) if (masks_base_dir / oid).exists() else []
                    if existing_masks:
                        fallback_idx = int(existing_masks[0].stem.split("_")[-1])
                        seed_idx = fallback_idx
                        seed_mask = load_mask(existing_masks[0])
                        m_frames.add(fallback_idx)
                        all_manual_frames.add(fallback_idx)

                if seed_mask is not None or pos_pts:
                    object_seeds[oid] = {
                        "frame_index": seed_idx,
                        "mask": seed_mask,
                        "positive_points": pos_pts,
                        "negative_points": neg_pts,
                    }

            if not object_seeds:
                raise ValueError(
                    "Ningún objeto seleccionado tiene máscara o puntos en el fotograma de referencia."
                )

            for m_idx in all_manual_frames:
                if str(m_idx) in state["frames"]:
                    state["frames"][str(m_idx)]["manual_keyframe"] = True

            state["object_ids"] = target_ids
            state["seed_frame_index"] = seed_frame_index or min(s["frame_index"] for s in object_seeds.values())
            state["stages"]["initial_selection"] = {
                "status": "completed",
                "detail": f"{len(object_seeds)} objeto(s) con referencia inicial validada.",
            }
            self._save_state(video_id, state)

            # 3. Análisis de profundidad por fotograma (apoyo auxiliar)
            state["current_stage"] = "depth"
            if use_depth:
                selected_depth = (
                    self.video_depth_engine
                    if depth_engine == "video_depth_anything"
                    else self.depth_engine
                )
                if selected_depth.adapter.is_available():
                    _report(16.0, f"Etapa 3/7: Analizando profundidad por fotograma ({depth_engine})...")
                    try:
                        if depth_engine == "video_depth_anything":
                            depth_res = selected_depth.estimate_depth_batch(
                                frames_dir,
                                depth_dir,
                                fps=fps,
                                resume=resume,
                                progress_cb=lambda p, m: _report(16.0 + p * 0.14, f"Etapa 3/7: {m}"),
                            )
                        else:
                            depth_res = selected_depth.estimate_depth_batch(
                                frames_dir,
                                depth_dir,
                                resume=resume,
                                progress_cb=lambda p, m: _report(16.0 + p * 0.14, f"Etapa 3/7: {m}"),
                            )
                        state["stages"]["depth"] = {
                            "status": "completed",
                            "detail": f"{depth_res.get('processed', 0)} generados, {depth_res.get('skipped', 0)} en caché.",
                            "engine": depth_engine,
                        }
                    finally:
                        _release_if_possible(selected_depth.adapter)
                        gc.collect()
                else:
                    msg = f"Profundidad omitida: {depth_engine} no está disponible en este entorno."
                    state["warnings"].append(msg)
                    state["stages"]["depth"] = {"status": "skipped", "detail": msg}
            else:
                state["stages"]["depth"] = {"status": "skipped", "detail": "Desactivado por configuración."}

            for idx in range(1, total_frames + 1):
                if (depth_dir / f"frame_{idx:06d}.png").exists():
                    state["frames"][str(idx)]["depth"] = True
            self._save_state(video_id, state)

            # 4. Identificación y seguimiento de objetos por fotograma
            state["current_stage"] = "tracking"
            all_covered = all(
                all((masks_base_dir / oid / f"frame_{idx:06d}.png").exists() for idx in range(1, total_frames + 1))
                for oid in object_seeds.keys()
            )
            if all_covered and resume:
                state["stages"]["tracking"] = {
                    "status": "completed",
                    "detail": "Máscaras completas reutilizadas desde caché.",
                }
            elif self.tracking_engine.adapter.is_available():
                _report(32.0, "Etapa 4/7: Siguiendo objetos entre fotogramas con SAM 2.1...")
                try:
                    track_res = self.tracking_engine.propagate_multi_objects(
                        frames_dir=frames_dir,
                        object_seeds=object_seeds,
                        output_base_dir=masks_base_dir,
                        reverse=False,
                        manual_keyframes_by_obj=manual_map,
                        progress_cb=lambda p, m: _report(32.0 + p * 0.18, f"Etapa 4/7: {m}"),
                    )
                    state["stages"]["tracking"] = {
                        "status": "completed",
                        "detail": f"Propagación SAM 2.1 completada ({track_res.get('frames_total', total_frames)} frames).",
                        "engine": "sam2_tracking",
                    }
                finally:
                    _release_if_possible(self.tracking_engine.adapter)
                    gc.collect()
            elif allow_flow_fallback:
                _report(32.0, "Etapa 4/7: Propagando máscaras por flujo óptico (fallback explícito)...")
                flow_res = self._propagate_with_optical_flow(
                    frames_dir=frames_dir,
                    object_seeds=object_seeds,
                    masks_base_dir=masks_base_dir,
                    manual_keyframes_by_obj=manual_map,
                    flow_engine=self.temporal_engine,
                    progress_cb=lambda p, m: _report(32.0 + p * 0.18, f"Etapa 4/7: {m}"),
                )
                msg = (
                    "SAM 2.1 no disponible: se usó propagación por flujo óptico "
                    f"({flow_res['engine']}) por solicitud explícita."
                )
                state["warnings"].append(msg)
                state["stages"]["tracking"] = {
                    "status": "completed_fallback",
                    "detail": msg,
                    "engine": flow_res["engine"],
                }
            else:
                msg = (
                    "SAM 2.1 no está disponible y no todos los fotogramas tienen máscara. "
                    "Se procesarán individualmente las máscaras existentes."
                )
                state["warnings"].append(msg)
                state["stages"]["tracking"] = {"status": "partial", "detail": msg}

            for idx in range(1, total_frames + 1):
                has_any = any(
                    (masks_base_dir / oid / f"frame_{idx:06d}.png").exists() for oid in target_ids
                )
                state["frames"][str(idx)]["mask"] = has_any
            self._save_state(video_id, state)

            # 5. Procesamiento individual completo por fotograma (matting + separación + RGBA)
            state["current_stage"] = "per_frame_processing"
            if matting_mode == "auto":
                resolved_matting = "pymatting" if self.matting_engine.adapter.is_available() else "guided_filter"
            else:
                resolved_matting = matting_mode

            if resolved_matting == "pymatting" and not self.matting_engine.adapter.is_available():
                msg = "PyMatting no disponible; usando guided_filter explícito para refinar bordes."
                state["warnings"].append(msg)
                resolved_matting = "guided_filter"

            _report(52.0, f"Etapa 5/7: Procesando cada fotograma individualmente ({resolved_matting})...")
            composed_count = 0
            for idx, frame_path in enumerate(frame_files, start=1):
                original_bgr = read_frame(frame_path)
                h, w = original_bgr.shape[:2]

                depth_path = depth_dir / f"frame_{idx:06d}.png"
                depth_map = cv2.imread(str(depth_path), cv2.IMREAD_GRAYSCALE) if depth_path.exists() else None

                refined_masks: list[np.ndarray] = []
                manual_priority_masks: list[np.ndarray] = []
                frame_matted = False

                for oid in target_ids:
                    coarse_path = masks_base_dir / oid / f"frame_{idx:06d}.png"
                    if not coarse_path.exists():
                        continue
                    coarse = load_mask(coarse_path)
                    if idx in manual_map.get(oid, set()):
                        manual_priority_masks.append(coarse)

                    out_mask_path = matting_dir / oid / f"frame_{idx:06d}.png"
                    out_mask_path.parent.mkdir(parents=True, exist_ok=True)
                    if resume and out_mask_path.exists() and idx not in manual_map.get(oid, set()):
                        refined = load_mask(out_mask_path)
                    else:
                        if resolved_matting == "pymatting":
                            refined = self.matting_engine.refine_alpha(original_bgr, coarse)
                        elif resolved_matting == "guided_filter":
                            refined = self.matting_engine.guided_filter_refine(original_bgr, coarse, radius=6)
                        else:
                            refined = self.matting_engine.basic_feather(coarse, 2)
                        refined = _clamp_alpha_with_fine_edge_protection(
                            original_bgr, coarse, refined
                        )
                        save_mask(out_mask_path, refined)
                    refined_masks.append(refined)
                    frame_matted = True

                combined_alpha = combine_masks(refined_masks, (h, w))
                priority_alpha = (
                    combine_masks(manual_priority_masks, (h, w)) if manual_priority_masks else None
                )
                # La profundidad es auxiliar; nunca debe borrar selecciones manuales
                bgra = self.composition_engine.compose_frame(
                    original_bgr,
                    combined_alpha,
                    depth_map=depth_map,
                    depth_threshold=None,
                    manual_priority_mask=priority_alpha,
                )
                save_rgba_frame(rgba_dir / f"frame_{idx:06d}.png", bgra[:, :, :3], bgra[:, :, 3])
                composed_count += 1

                f_state = state["frames"][str(idx)]
                f_state["matted"] = frame_matted
                f_state["composed"] = True

                if idx % 5 == 0 or idx == total_frames:
                    pct = 52.0 + (idx / total_frames) * 24.0
                    _report(pct, f"Etapa 5/7: Fotograma {idx}/{total_frames} procesado con transparencia real...")
                if idx % 50 == 0:
                    gc.collect()

            _release_if_possible(self.matting_engine.adapter)
            state["stages"]["per_frame_processing"] = {
                "status": "completed",
                "detail": f"{composed_count}/{total_frames} fotogramas compuestos en RGBA ({resolved_matting}).",
                "matting_mode": resolved_matting,
            }
            self._save_state(video_id, state)

            # 6. Refinamiento y control de calidad (QC) por fotograma + reprocesado focalizado
            state["current_stage"] = "quality_check"
            if temporal_engine == "raft" and self.raft_engine.is_available():
                flow_engine: BaseTemporalEngine = self.raft_engine
                resolved_flow = "raft_optical_flow"
            elif temporal_engine == "auto" and self.raft_engine.is_available():
                flow_engine = self.raft_engine
                resolved_flow = "raft_optical_flow"
            else:
                flow_engine = self.temporal_engine
                resolved_flow = flow_engine.status()["engine"]

            _report(77.0, f"Etapa 6/7: Verificando calidad por fotograma ({resolved_flow})...")
            prev_bgr: Optional[np.ndarray] = None
            prev_alpha: Optional[np.ndarray] = None
            qc_passed_count = 0
            qc_reprocessed_count = 0

            try:
                for idx, frame_path in enumerate(frame_files, start=1):
                    rgba_path = rgba_dir / f"frame_{idx:06d}.png"
                    curr_bgr = read_frame(frame_path)
                    rgba = cv2.imread(str(rgba_path), cv2.IMREAD_UNCHANGED)
                    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
                        raise RuntimeError(f"Fotograma RGBA inválido detectado en QC: {rgba_path.name}")
                    alpha = rgba[:, :, 3].copy()
                    h, w = alpha.shape[:2]

                    warped_prev: Optional[np.ndarray] = None
                    if prev_bgr is not None and prev_alpha is not None:
                        flow = flow_engine.compute_optical_flow(prev_bgr, curr_bgr)
                        warped_prev = warp_mask_with_flow(prev_alpha, flow)

                    is_manual = idx in all_manual_frames
                    qc = self.check_frame_quality(
                        alpha,
                        prev_alpha=prev_alpha,
                        warped_prev_alpha=warped_prev,
                        is_manual_keyframe=is_manual,
                    )

                    reprocessed = False
                    if not qc["passed"]:
                        repaired = alpha.copy()
                        issues = qc["issues"]

                        if "noise_islands" in issues:
                            min_island = max(16, int(0.002 * h * w))
                            repaired = _remove_small_islands(repaired, min_island)

                        if "edge_halo" in issues:
                            repaired = _tighten_halo_edges(curr_bgr, repaired)

                        if (
                            ("empty_alpha" in issues or "area_drop" in issues or "temporal_inconsistency" in issues)
                            and warped_prev is not None
                            and not is_manual
                        ):
                            weight = 0.65 if ("empty_alpha" in issues or "area_drop" in issues) else 0.50
                            blended = (
                                repaired.astype(np.float32) * (1.0 - weight)
                                + warped_prev.astype(np.float32) * weight
                            )
                            repaired = np.clip(blended, 0, 255).astype(np.uint8)

                        # Mantener prioridad absoluta de máscaras manuales en ese frame
                        manual_masks = [
                            load_mask(masks_base_dir / oid / f"frame_{idx:06d}.png")
                            for oid in target_ids
                            if idx in manual_map.get(oid, set())
                            and (masks_base_dir / oid / f"frame_{idx:06d}.png").exists()
                        ]
                        if manual_masks:
                            priority = combine_masks(manual_masks, (h, w))
                            repaired = np.maximum(repaired, priority)

                        save_rgba_frame(rgba_path, curr_bgr, repaired)
                        alpha = repaired
                        reprocessed = True
                        qc_reprocessed_count += 1

                    if qc["passed"] or reprocessed:
                        qc_passed_count += 1

                    f_state = state["frames"][str(idx)]
                    f_state["qc_passed"] = True if (qc["passed"] or reprocessed) else False
                    f_state["qc_reprocessed"] = reprocessed
                    f_state["qc_issues"] = qc["issues"]
                    f_state["area_ratio"] = qc["area_ratio"]
                    f_state["iou_vs_warped_prev"] = qc["iou_vs_warped_prev"]

                    prev_bgr = curr_bgr
                    prev_alpha = alpha

                    if idx % 5 == 0 or idx == total_frames:
                        pct = 77.0 + (idx / total_frames) * 11.0
                        _report(pct, f"Etapa 6/7: Control de calidad {idx}/{total_frames}...")
            finally:
                _release_if_possible(flow_engine)
                gc.collect()

            state["stages"]["quality_check"] = {
                "status": "completed",
                "detail": (
                    f"{qc_passed_count}/{total_frames} verificados; "
                    f"{qc_reprocessed_count} fotograma(s) reprocesado(s) automáticamente."
                ),
                "flow_engine": resolved_flow,
                "reprocessed_frames": qc_reprocessed_count,
            }
            self._save_state(video_id, state)

            # 7. Verificación de integridad y reconstrucción ordenada del vídeo
            state["current_stage"] = "reconstruction"
            _report(90.0, "Etapa 7/7: Verificando secuencia y reconstruyendo vídeo final...")
            missing_indices = [
                idx for idx in range(1, total_frames + 1) if not (rgba_dir / f"frame_{idx:06d}.png").exists()
            ]
            if missing_indices:
                raise RuntimeError(
                    f"Secuencia RGBA incompleta; faltan fotogramas: {missing_indices[:10]}"
                )

            exports_dir = storage_manager.video_exports_dir(video_id)
            exports_dir.mkdir(parents=True, exist_ok=True)
            download_url: Optional[str] = None
            output_path_str: str

            if export_format == "png_sequence":
                output_path_str = str(rgba_dir)
                archive_base = exports_dir / "rgba_sequence"
                shutil.make_archive(str(archive_base), "zip", str(rgba_dir))
                download_url = f"/api/export/{video_id}/download/rgba_sequence.zip"
            else:
                ext = "webm" if export_format == "webm_vp9" else "mov"
                out_name = f"output_alpha.{ext}"
                out_video_path = output_dir / out_name
                audio_source = audio_path if (preserve_audio and audio_path) else video_path
                self.export_engine.rebuild_video_with_alpha(
                    rgba_dir=rgba_dir,
                    output_video_path=out_video_path,
                    fps=fps,
                    source_video_path=audio_source,
                    export_format=export_format,
                    preserve_audio=preserve_audio,
                    progress_cb=lambda p, m: _report(min(99.0, p), f"Etapa 7/7: {m}"),
                )
                compat_path = exports_dir / out_name
                shutil.copy2(out_video_path, compat_path)
                output_path_str = str(out_video_path)
                download_url = f"/api/export/{video_id}/download/{out_name}"

            state["stages"]["reconstruction"] = {
                "status": "completed",
                "detail": f"Vídeo reconstruido ({export_format}) con {total_frames} fotogramas en orden.",
            }
            state["status"] = "completed"
            state["current_stage"] = "completed"
            state["completed_at"] = _utc_now()
            state["summary"] = {
                "video_id": video_id,
                "object_ids": target_ids,
                "exported_frames": total_frames,
                "qc_passed_frames": qc_passed_count,
                "qc_reprocessed_frames": qc_reprocessed_count,
                "depth_engine": depth_engine if use_depth else None,
                "matting_mode": resolved_matting,
                "flow_engine": resolved_flow,
                "export_format": export_format,
                "output_path": output_path_str,
                "download_url": download_url,
                "pipeline_state_url": f"/api/processing/{video_id}/pipeline-state",
                "warnings": state["warnings"],
            }
            self._save_state(video_id, state)
            _report(100.0, f"Fondo eliminado ({total_frames} frames, {qc_reprocessed_count} corregidos en QC).")
            return state["summary"]

        except Exception as exc:
            state["status"] = "failed"
            state["error"] = str(exc)
            curr = state.get("current_stage")
            if curr in state["stages"]:
                state["stages"][curr]["status"] = "failed"
                state["stages"][curr]["detail"] = str(exc)
            self._save_state(video_id, state)
            raise
