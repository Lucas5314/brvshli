"""Adaptador real para PyMatting (Closed-Form / KNN / LKM) sin simulación."""
from pathlib import Path
from typing import Literal, Optional
import cv2
import numpy as np

from backend.core.config import settings
from backend.models.sam2_model import ModelNotAvailableError


def build_trimap(
    coarse_mask: np.ndarray,
    *,
    erode_size: int = 6,
    dilate_size: int = 8,
) -> np.ndarray:
    """Genera un trimap uint8 (0=fondo, 128=desconocido, 255=objeto) a partir de una máscara."""
    binary = (coarse_mask > 127).astype(np.uint8) * 255
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, erode_size * 2 + 1), max(1, erode_size * 2 + 1)))
    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, dilate_size * 2 + 1), max(1, dilate_size * 2 + 1)))

    foreground = cv2.erode(binary, erode_k, iterations=1)
    expanded = cv2.dilate(binary, dilate_k, iterations=1)

    trimap = np.zeros_like(binary, dtype=np.uint8)
    trimap[expanded > 127] = 128
    trimap[foreground > 127] = 255
    return trimap


class PyMattingAdapter:
    """Refinamiento real de bordes, cabello y transparencias usando PyMatting."""

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        method: Literal["cf", "knn", "lkm"] = "lkm",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path or settings.matting_checkpoint)
        self.method = method

    def is_available(self) -> bool:
        try:
            import pymatting  # noqa: F401
            return True
        except ImportError:
            return False

    def refine_alpha(
        self,
        frame_bgr: np.ndarray,
        coarse_mask: np.ndarray,
        *,
        erode_size: int = 6,
        dilate_size: int = 8,
        method: Optional[Literal["cf", "knn", "lkm"]] = None,
    ) -> np.ndarray:
        if not self.is_available():
            raise ModelNotAvailableError(
                "PyMatting no está instalado (`pip install pymatting`). "
                "No se simula refinamiento neural; usa `guided_filter` o `feather` explícito."
            )

        from pymatting import estimate_alpha_cf, estimate_alpha_knn, estimate_alpha_lkm

        h, w = frame_bgr.shape[:2]
        mask = coarse_mask
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        binary_u8 = (mask > 127).astype(np.uint8) * 255
        trimap_u8 = build_trimap(binary_u8, erode_size=erode_size, dilate_size=dilate_size)

        if not (np.any(trimap_u8 == 128) and np.any(trimap_u8 == 255) and np.any(trimap_u8 == 0)):
            trimap_u8 = build_trimap(binary_u8, erode_size=2, dilate_size=3)
            if not (np.any(trimap_u8 == 128) and np.any(trimap_u8 == 255) and np.any(trimap_u8 == 0)):
                return binary_u8

        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
        trimap_f = trimap_u8.astype(np.float64) / 255.0
        algo = method or self.method

        def _solve(selected_algo: str, t_f: np.ndarray) -> np.ndarray:
            if selected_algo == "knn":
                return estimate_alpha_knn(image_rgb, t_f)
            if selected_algo == "lkm":
                return estimate_alpha_lkm(image_rgb, t_f)
            return estimate_alpha_cf(image_rgb, t_f)

        try:
            alpha_f = _solve(algo, trimap_f)
        except Exception:
            try:
                tight = build_trimap(binary_u8, erode_size=2, dilate_size=3)
                if np.any(tight == 128) and np.any(tight == 255) and np.any(tight == 0):
                    alpha_f = _solve("lkm", tight.astype(np.float64) / 255.0)
                else:
                    return binary_u8
            except Exception:
                return binary_u8

        return np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)


AlphaMattingAdapter = PyMattingAdapter
