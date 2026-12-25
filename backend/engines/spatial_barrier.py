"""Fase 6 y 7: Barrera espacial estricta (AllowedRegion) separada de la máscara Alpha final."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np

from backend.engines.boundary_tracer import TracedBoundary


@dataclass
class AllowedRegion:
    """Región espacial permitida para algoritmos posteriores (NO es la máscara Alpha final).

    Reglas:
    - Dentro de `allowed_mask`: los algoritmos (ej. GrabCut) pueden clasificar libremente.
    - Fuera de `allowed_mask` o dentro de `neighbor_protected_mask`: prohibido agregar píxeles.
    """

    allowed_mask: np.ndarray             # uint8 (0 o 255)
    barrier_ring: np.ndarray             # uint8 (0 o 255)
    neighbor_protected_mask: np.ndarray  # uint8 (0 o 255)
    confidence_mean: float
    roi_bbox: Optional[tuple[int, int, int, int]] = None

    def clamp_mask(self, mask_u8: np.ndarray, *, manual_keep_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Garantiza que ningún píxel fuera de la región permitida entre en la selección."""
        h, w = self.allowed_mask.shape[:2]
        m = mask_u8
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        clamped = np.where((m > 127) & (self.allowed_mask > 127) & (self.neighbor_protected_mask == 0), 255, 0).astype(np.uint8)

        # Prioridad manual absoluta del usuario
        if manual_keep_mask is not None:
            mk = manual_keep_mask
            if mk.shape[:2] != (h, w):
                mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)
            clamped[mk > 127] = 255
        return clamped

    def to_grabcut_init(
        self,
        coarse_mask_u8: np.ndarray,
        positive_points: list[tuple[int, int]],
        negative_points: list[tuple[int, int]],
    ) -> np.ndarray:
        """Construye la máscara de inicialización GrabCut estrictamente acotada por `allowed_mask`."""
        h, w = self.allowed_mask.shape[:2]
        cm = coarse_mask_u8
        if cm.shape[:2] != (h, w):
            cm = cv2.resize(cm, (w, h), interpolation=cv2.INTER_NEAREST)

        gc_mask = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)
        allowed = self.allowed_mask > 127
        protected = self.neighbor_protected_mask > 127

        # Dentro de la región permitida se permite clasificar como probable fondo/objeto
        gc_mask[allowed & (~protected)] = cv2.GC_PR_BGD
        gc_mask[allowed & (~protected) & (cm > 127)] = cv2.GC_PR_FGD

        # Píxeles vecinos siempre son fondo seguro
        gc_mask[protected] = cv2.GC_BGD

        brush = max(3, min(h, w) // 90)
        for px, py in positive_points:
            ix = max(0, min(w - 1, int(px)))
            iy = max(0, min(h - 1, int(py)))
            cv2.circle(gc_mask, (ix, iy), brush, cv2.GC_FGD, -1)
        for nx, ny in negative_points:
            ix = max(0, min(w - 1, int(nx)))
            iy = max(0, min(h - 1, int(ny)))
            cv2.circle(gc_mask, (ix, iy), brush, cv2.GC_BGD, -1)

        return gc_mask


class SpatialBarrierBuilder:
    """Convierte una frontera trazada y validada en una `AllowedRegion` estricta."""

    def build_from_boundary(
        self,
        frame_shape: tuple[int, int],
        boundary: TracedBoundary,
        *,
        neighbor_mask_u8: Optional[np.ndarray] = None,
        manual_keep_mask_u8: Optional[np.ndarray] = None,
        margin_px: int = 2,
    ) -> AllowedRegion:
        h, w = frame_shape[:2]
        filled = np.zeros((h, w), dtype=np.uint8)

        if boundary.all_outer_contours:
            for cnt in boundary.all_outer_contours:
                if len(cnt) >= 3:
                    cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
        elif len(boundary.outer_contour) >= 3:
            cv2.drawContours(filled, [boundary.outer_contour], -1, 255, thickness=cv2.FILLED)

        # Perforar huecos internos reconstruidos (ej. entre el brazo y el torso)
        for h_cnt in boundary.hole_contours:
            if len(h_cnt) >= 3:
                cv2.drawContours(filled, [h_cnt], -1, 0, thickness=cv2.FILLED)

        # Margen mínimo controlado para no comerse trazos anti-aliased
        if margin_px > 0 and np.any(filled):
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin_px * 2 + 1, margin_px * 2 + 1))
            allowed = cv2.dilate(filled, k)
        else:
            allowed = filled.copy()

        # Construir anillo estricto de barrera
        k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        barrier_ring = cv2.subtract(cv2.dilate(filled, k_ring), cv2.erode(filled, k_ring))

        # Proteger objetos vecinos
        if neighbor_mask_u8 is not None:
            nm = neighbor_mask_u8
            if nm.shape[:2] != (h, w):
                nm = cv2.resize(nm, (w, h), interpolation=cv2.INTER_NEAREST)
            protected = ((nm > 127) & (filled == 0)).astype(np.uint8) * 255
        else:
            protected = np.zeros((h, w), dtype=np.uint8)

        # Prioridad manual: los píxeles marcados manualmente siempre quedan permitidos
        if manual_keep_mask_u8 is not None:
            mk = manual_keep_mask_u8
            if mk.shape[:2] != (h, w):
                mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)
            allowed[mk > 127] = 255
            protected[mk > 127] = 0

        allowed[protected > 0] = 0

        return AllowedRegion(
            allowed_mask=allowed,
            barrier_ring=barrier_ring,
            neighbor_protected_mask=protected,
            confidence_mean=boundary.mean_confidence,
            roi_bbox=boundary.roi_bbox,
        )
