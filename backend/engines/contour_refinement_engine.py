"""Fase 8: Orquestador modular que integra separación de instancias, seguimiento geométrico,
barrera espacial estricta, caché ROI y refinamiento GrabCut acotado.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np

from backend.engines.boundary_tracer import BoundaryTracer, TracedBoundary, is_lineart_style
from backend.engines.composition_engine import snap_mask_to_lineart
from backend.engines.contour_cache import ContourCache
from backend.engines.instance_separator import InstanceSeparator, SeparationResult
from backend.engines.spatial_barrier import AllowedRegion, SpatialBarrierBuilder


@dataclass
class RefinementResult:
    """Salida estructurada del pipeline de identificación, contorno y barrera."""

    mask: np.ndarray               # Máscara Alpha/binaria final (uint8 0..255)
    separation: SeparationResult
    boundary: TracedBoundary
    allowed_region: AllowedRegion
    is_lineart: bool
    used_cache: bool = False


class ContourRefinementEngine:
    """Integra Fases 1–8 y 10 sin reemplazar ni eliminar los motores existentes."""

    def __init__(
        self,
        *,
        separator: Optional[InstanceSeparator] = None,
        tracer: Optional[BoundaryTracer] = None,
        barrier_builder: Optional[SpatialBarrierBuilder] = None,
        cache: Optional[ContourCache] = None,
    ) -> None:
        self.separator = separator or InstanceSeparator()
        self.tracer = tracer or BoundaryTracer()
        self.barrier_builder = barrier_builder or SpatialBarrierBuilder()
        self.cache = cache if cache is not None else ContourCache(max_entries=256)

    def refine(
        self,
        frame_bgr: np.ndarray,
        coarse_mask_u8: np.ndarray,
        *,
        positive_points: Optional[list[tuple[int, int]]] = None,
        negative_points: Optional[list[tuple[int, int]]] = None,
        manual_keep_mask: Optional[np.ndarray] = None,
        run_restricted_grabcut: bool = False,
        cache_key: Optional[str] = None,
        frame_index: int = 0,
        object_id: str = "default",
    ) -> RefinementResult:
        """Ejecuta el pipeline completo sobre un fotograma respetando prioridad manual."""
        h, w = frame_bgr.shape[:2]
        pos_pts = positive_points or []
        neg_pts = negative_points or []
        is_la = is_lineart_style(frame_bgr)

        # Fase 1: Identificar y separar objetos próximos/en contacto
        sep = self.separator.separate(
            frame_bgr,
            coarse_mask_u8,
            positive_points=pos_pts,
            negative_points=neg_pts,
        )
        sel_mask = sep.selected_mask if sep.selected_mask is not None else np.zeros((h, w), dtype=np.uint8)
        nei_mask = sep.neighbor_mask if sep.neighbor_mask is not None else np.zeros((h, w), dtype=np.uint8)

        # Fase 10: Reutilizar contorno/barrera si está en caché
        used_cache = False
        boundary: Optional[TracedBoundary] = None
        allowed_region: Optional[AllowedRegion] = None
        if cache_key is not None:
            cached = self.cache.get(cache_key, frame_index, object_id)
            if cached is not None:
                boundary, allowed_region = cached
                used_cache = True

        # Fases 2–5: Frontera exterior + seguimiento geométrico + confianza + reconstrucción
        if boundary is None or allowed_region is None:
            # Trazar primero para medir confianza real de la frontera exterior
            boundary = self.tracer.trace_and_reconstruct(
                frame_bgr,
                sel_mask,
                force_lineart=is_la,
                use_roi=True,
            )
            # Solo aplicar snap_mask_to_lineart si el lineart tiene confianza suficiente;
            # evita que el fallback de inundación recorte el objeto en bajo contraste.
            if is_la and np.any(sel_mask) and boundary.mean_confidence >= 0.45:
                snapped = snap_mask_to_lineart(frame_bgr, sel_mask, positive_points=pos_pts or None)
                boundary = self.tracer.trace_and_reconstruct(
                    frame_bgr,
                    snapped,
                    force_lineart=is_la,
                    use_roi=True,
                )
            # Fase 6: Construir barrera espacial estricta (separada de la máscara Alpha final)
            allowed_region = self.barrier_builder.build_from_boundary(
                (h, w),
                boundary,
                neighbor_mask_u8=nei_mask,
                manual_keep_mask_u8=manual_keep_mask,
                margin_px=2,
            )
            if cache_key is not None:
                self.cache.put(cache_key, frame_index, boundary, allowed_region, object_id)

        # Fase 7: Refinamiento opcional con GrabCut estrictamente acotado a AllowedRegion
        working_mask = sel_mask
        if run_restricted_grabcut and np.any(sel_mask) and np.any(allowed_region.allowed_mask):
            gc_mask = allowed_region.to_grabcut_init(sel_mask, pos_pts, neg_pts)
            # GrabCut requiere al menos un píxel de fondo y uno de objeto
            has_fg = bool(np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)))
            has_bg = bool(np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)))
            if has_fg and has_bg:
                bgd_model = np.zeros((1, 65), np.float64)
                fgd_model = np.zeros((1, 65), np.float64)
                cv2.grabCut(frame_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
                working_mask = np.where(
                    (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
                ).astype(np.uint8)

        # Regla absoluta: ningún píxel fuera de AllowedRegion (excepto prioridad manual)
        final_mask = allowed_region.clamp_mask(working_mask, manual_keep_mask=manual_keep_mask)

        return RefinementResult(
            mask=final_mask,
            separation=sep,
            boundary=boundary,
            allowed_region=allowed_region,
            is_lineart=is_la,
            used_cache=used_cache,
        )
