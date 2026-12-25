"""Motor de refinamiento de bordes y canal Alpha (PyMatting + Guided Filter)."""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Literal, Optional
import cv2
import numpy as np

from backend.models.matting_model import AlphaMattingAdapter
from backend.utils.frame_utils import list_frame_files, read_frame
from backend.utils.mask_utils import feather_mask, load_mask, save_mask


class BaseMattingEngine(ABC):
    @abstractmethod
    def status(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def refine_alpha(self, frame_bgr: np.ndarray, coarse_mask: np.ndarray) -> np.ndarray:
        ...


def guided_filter_gray(guide: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 1e-3) -> np.ndarray:
    """Filtro guiado (He et al.) en NumPy/OpenCV puro para alinear bordes Alpha a la imagen."""
    g = guide.astype(np.float32) / 255.0
    p = src.astype(np.float32) / 255.0
    ksize = (radius * 2 + 1, radius * 2 + 1)

    mean_g = cv2.boxFilter(g, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
    mean_gp = cv2.boxFilter(g * p, cv2.CV_32F, ksize)
    cov_gp = mean_gp - mean_g * mean_p

    mean_gg = cv2.boxFilter(g * g, cv2.CV_32F, ksize)
    var_g = mean_gg - mean_g * mean_g

    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    q = mean_a * g + mean_b
    return np.clip(q * 255.0, 0, 255).astype(np.uint8)


class AlphaMattingEngine(BaseMattingEngine):
    """Usa PyMatting si está instalado; no simula matting neural si falta la librería."""

    def __init__(self, adapter: Optional[AlphaMattingAdapter] = None) -> None:
        self.adapter = adapter or AlphaMattingAdapter()

    def status(self) -> dict[str, Any]:
        available = self.adapter.is_available()
        return {
            "engine": "pymatting_alpha_matting",
            "available": available,
            "checkpoint": str(self.adapter.checkpoint_path),
            "description": (
                "PyMatting Alpha Matting listo (CF/KNN/LKM)."
                if available
                else "PyMatting no instalado (`pip install pymatting`); disponible `guided_filter` OpenCV explícito."
            ),
        }

    def refine_alpha(
        self,
        frame_bgr: np.ndarray,
        coarse_mask: np.ndarray,
        *,
        erode_size: int = 8,
        dilate_size: int = 12,
        method: Optional[Literal["cf", "knn", "lkm"]] = None,
    ) -> np.ndarray:
        return self.adapter.refine_alpha(
            frame_bgr,
            coarse_mask,
            erode_size=erode_size,
            dilate_size=dilate_size,
            method=method,
        )

    def guided_filter_refine(
        self,
        frame_bgr: np.ndarray,
        coarse_mask: np.ndarray,
        *,
        radius: int = 8,
        eps: float = 1e-3,
    ) -> np.ndarray:
        """Refinamiento geométrico explícito de bordes basado en intensidad (no neuronal)."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        mask = coarse_mask
        if mask.shape[:2] != gray.shape[:2]:
            mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        return guided_filter_gray(gray, mask, radius=radius, eps=eps)

    def basic_feather(self, coarse_mask: np.ndarray, radius: int) -> np.ndarray:
        return feather_mask(coarse_mask, radius)

    def refine_masks_batch(
        self,
        frames_dir: Path,
        masks_dir: Path,
        output_dir: Path,
        *,
        mode: Literal["pymatting", "guided_filter", "feather"] = "pymatting",
        erode_size: int = 8,
        dilate_size: int = 12,
        radius: int = 6,
        resume: bool = True,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict[str, Any]:
        """Refina máscaras por lotes sin cargar todo el vídeo en memoria."""
        frame_files = list_frame_files(frames_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        total = len(frame_files)
        processed = 0
        skipped = 0

        for idx, frame_path in enumerate(frame_files, start=1):
            in_mask_path = masks_dir / f"frame_{idx:06d}.png"
            out_mask_path = output_dir / f"frame_{idx:06d}.png"
            if not in_mask_path.exists():
                continue
            if resume and out_mask_path.exists():
                skipped += 1
                continue

            frame_bgr = read_frame(frame_path)
            coarse = load_mask(in_mask_path)

            if mode == "pymatting":
                refined = self.refine_alpha(
                    frame_bgr,
                    coarse,
                    erode_size=erode_size,
                    dilate_size=dilate_size,
                )
            elif mode == "guided_filter":
                refined = self.guided_filter_refine(frame_bgr, coarse, radius=radius)
            else:
                refined = self.basic_feather(coarse, max(1, radius))

            save_mask(out_mask_path, refined)
            processed += 1
            if progress_cb and (idx % 5 == 0 or idx == total):
                progress_cb((idx / max(total, 1)) * 100.0, f"Refinando Alpha ({mode}) {idx}/{total}...")

        return {
            "mode": mode,
            "processed": processed,
            "skipped": skipped,
            "output_dir": str(output_dir),
        }
