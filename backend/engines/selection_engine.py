"""Motor de selección de objetos (interfaz abstracta + GrabCut real + adaptador SAM 2 + refinamiento de contornos)."""
from abc import ABC, abstractmethod
from typing import Any, Optional
import cv2
import numpy as np

from backend.engines.composition_engine import snap_mask_to_lineart
from backend.engines.contour_refinement_engine import ContourRefinementEngine
from backend.engines.spatial_barrier import AllowedRegion
from backend.models.sam2_model import ModelNotAvailableError, SAM2ModelAdapter


class BaseSelectionEngine(ABC):
    @abstractmethod
    def status(self) -> dict[str, Any]:
        """Devuelve disponibilidad real del motor."""

    @abstractmethod
    def segment_from_points(
        self,
        frame_bgr: np.ndarray,
        positive_points: list[tuple[int, int]],
        negative_points: list[tuple[int, int]],
    ) -> np.ndarray:
        """Genera una máscara uint8 (0..255) a partir de puntos positivos y negativos."""


class GrabCutSelectionEngine(BaseSelectionEngine):
    """Segmentación interactiva real usando OpenCV GrabCut (sin pesos externos)."""

    def __init__(self, refiner: Optional[ContourRefinementEngine] = None) -> None:
        self.refiner = refiner or ContourRefinementEngine()

    def status(self) -> dict[str, Any]:
        return {
            "engine": "grabcut",
            "available": True,
            "description": "Segmentación interactiva real basada en OpenCV GrabCut.",
        }

    def segment_from_points(
        self,
        frame_bgr: np.ndarray,
        positive_points: list[tuple[int, int]],
        negative_points: list[tuple[int, int]],
        *,
        allowed_region: Optional[AllowedRegion] = None,
        use_contour_refinement: bool = True,
    ) -> np.ndarray:
        if not positive_points:
            raise ValueError("Se requiere al menos un punto positivo para segmentar.")

        h, w = frame_bgr.shape[:2]
        if allowed_region is not None:
            # Fase 7: GrabCut estrictamente restringido dentro de la región permitida
            init_coarse = np.zeros((h, w), dtype=np.uint8)
            brush = max(4, min(h, w) // 80)
            for px, py in positive_points:
                cv2.circle(init_coarse, (int(px), int(py)), brush * 2, 255, -1)
            mask = allowed_region.to_grabcut_init(init_coarse, positive_points, negative_points)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            if np.any((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)) and np.any((mask == cv2.GC_BGD) | (mask == cv2.GC_PR_BGD)):
                cv2.grabCut(frame_bgr, mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
            output = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            return allowed_region.clamp_mask(output)

        mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

        # Región inicial alrededor de los puntos positivos
        xs = [max(0, min(w - 1, p[0])) for p in positive_points]
        ys = [max(0, min(h - 1, p[1])) for p in positive_points]
        pad_x = max(25, w // 10)
        pad_y = max(25, h // 10)
        x1, x2 = max(0, min(xs) - pad_x), min(w - 1, max(xs) + pad_x)
        y1, y2 = max(0, min(ys) - pad_y), min(h - 1, max(ys) + pad_y)
        mask[y1:y2, x1:x2] = cv2.GC_PR_FGD

        brush = max(4, min(h, w) // 80)
        for px, py in positive_points:
            cv2.circle(mask, (int(px), int(py)), brush, cv2.GC_FGD, -1)
        for nx, ny in negative_points:
            cv2.circle(mask, (int(nx), int(ny)), brush, cv2.GC_BGD, -1)

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(frame_bgr, mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)

        output = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        if use_contour_refinement:
            return self.refiner.refine(
                frame_bgr,
                output,
                positive_points=positive_points,
                negative_points=negative_points,
            ).mask
        return snap_mask_to_lineart(frame_bgr, output, positive_points=positive_points)


class SAM2SelectionEngine(BaseSelectionEngine):
    """Adaptador de selección para SAM 2 (no simula resultados)."""

    def __init__(self, refiner: Optional[ContourRefinementEngine] = None) -> None:
        self.adapter = SAM2ModelAdapter()
        self.refiner = refiner or ContourRefinementEngine()

    def status(self) -> dict[str, Any]:
        return {
            "engine": "sam2",
            "available": self.adapter.is_available(),
            "checkpoint": str(self.adapter.checkpoint_path),
            "description": (
                "SAM 2 listo."
                if self.adapter.is_available()
                else "No disponible: falta instalar `torch`/`sam2` y colocar el checkpoint."
            ),
        }

    def segment_from_points(
        self,
        frame_bgr: np.ndarray,
        positive_points: list[tuple[int, int]],
        negative_points: list[tuple[int, int]],
        *,
        use_contour_refinement: bool = True,
    ) -> np.ndarray:
        raw_mask = self.adapter.predict_mask(frame_bgr, positive_points, negative_points)
        if use_contour_refinement:
            return self.refiner.refine(
                frame_bgr,
                raw_mask,
                positive_points=positive_points,
                negative_points=negative_points,
            ).mask
        return snap_mask_to_lineart(frame_bgr, raw_mask, positive_points=positive_points)


class RembgSelectionEngine(BaseSelectionEngine):
    """Segmentación de personajes/animación con rembg (isnet-anime) + selección por 1 clic."""

    def __init__(
        self,
        model_name: str = "isnet-anime",
        refiner: Optional[ContourRefinementEngine] = None,
    ) -> None:
        self.model_name = model_name
        self.refiner = refiner or ContourRefinementEngine()
        self._session: Any = None

    def _is_installed(self) -> bool:
        try:
            import rembg  # noqa: F401
            return True
        except Exception:
            return False

    def _get_session(self) -> Any:
        if self._session is None:
            try:
                from rembg import new_session
            except Exception as exc:
                raise ModelNotAvailableError(
                    "rembg no está instalado. Ejecuta: pip install \"rembg[cpu]\""
                ) from exc
            self._session = new_session(self.model_name)
        return self._session

    def status(self) -> dict[str, Any]:
        avail = self._is_installed()
        return {
            "engine": "rembg_anime",
            "available": avail,
            "model": self.model_name,
            "description": (
                f"Rembg listo ({self.model_name}). Ideal para animación y dibujos."
                if avail
                else "No disponible: falta instalar rembg[cpu]."
            ),
        }

    def segment_from_points(
        self,
        frame_bgr: np.ndarray,
        positive_points: list[tuple[int, int]],
        negative_points: list[tuple[int, int]],
        *,
        use_contour_refinement: bool = True,
    ) -> np.ndarray:
        if not positive_points:
            raise ValueError("Se requiere al menos un punto positivo para segmentar.")

        try:
            from rembg import remove
        except Exception as exc:
            raise ModelNotAvailableError(
                "rembg no está instalado. Ejecuta: pip install \"rembg[cpu]\""
            ) from exc

        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        session = self._get_session()
        rgba = remove(frame_rgb, session=session, only_mask=False)
        rgba_arr = np.asarray(rgba)
        if rgba_arr.ndim == 3 and rgba_arr.shape[2] == 4:
            alpha = rgba_arr[:, :, 3]
        elif rgba_arr.ndim == 2:
            alpha = rgba_arr
        else:
            alpha = rgba_arr[:, :, 0]

        binary = (alpha >= 110).astype(np.uint8) * 255
        if not np.any(binary):
            return np.zeros((h, w), dtype=np.uint8)

        # Selección por clic: conserva solo la(s) componente(s) tocada(s) por puntos positivos
        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        selected = np.zeros((h, w), dtype=np.uint8)
        if num_cc > 1:
            pos_labels = set()
            for px, py in positive_points:
                ix = max(0, min(w - 1, int(px)))
                iy = max(0, min(h - 1, int(py)))
                lbl = int(labels[iy, ix])
                if lbl > 0:
                    pos_labels.add(lbl)
                else:
                    # Buscar el píxel de foreground más cercano dentro de un radio pequeño
                    r = 12
                    y0, y1 = max(0, iy - r), min(h, iy + r + 1)
                    x0, x1 = max(0, ix - r), min(w, ix + r + 1)
                    patch = labels[y0:y1, x0:x1]
                    nz = patch[patch > 0]
                    if nz.size > 0:
                        vals, counts = np.unique(nz, return_counts=True)
                        pos_labels.add(int(vals[int(np.argmax(counts))]))

            if pos_labels:
                selected[np.isin(labels, list(pos_labels))] = 255
            else:
                # Si el clic cayó muy lejos de cualquier objeto, conservar la componente más grande
                areas = stats[1:, cv2.CC_STAT_AREA]
                largest = 1 + int(np.argmax(areas))
                selected[labels == largest] = 255
        else:
            selected = binary

        # Excluir pequeños parches donde el usuario hizo clic negativo
        if negative_points:
            neg_brush = max(6, min(h, w) // 60)
            for nx, ny in negative_points:
                cv2.circle(selected, (int(nx), int(ny)), neg_brush, 0, -1)

        if use_contour_refinement:
            return self.refiner.refine(
                frame_bgr,
                selected,
                positive_points=positive_points,
                negative_points=negative_points,
            ).mask
        return snap_mask_to_lineart(frame_bgr, selected, positive_points=positive_points)
