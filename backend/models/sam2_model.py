"""Adaptador para SAM 2.1 (Segment Anything Model 2.1) con importación diferida de PyTorch."""
from pathlib import Path
from typing import Any, Optional
import cv2
import numpy as np

from backend.core.config import settings

_DEFAULT_CONFIGS = (
    "configs/sam2.1/sam2.1_hiera_l.yaml",
    "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "configs/sam2.1/sam2.1_hiera_s.yaml",
    "configs/sam2.1/sam2.1_hiera_t.yaml",
)


class ModelNotAvailableError(RuntimeError):
    """Se lanza cuando un modelo de IA aún no está instalado o configurado."""


def _import_torch() -> Any:
    try:
        import torch
        return torch
    except ImportError as exc:
        raise ModelNotAvailableError(
            "PyTorch (`torch`) no está instalado. Instala torch con soporte CUDA/CPU para usar SAM 2.1."
        ) from exc


class SAM2ModelAdapter:
    """Adaptador real para SAM 2.1 (imagen y vídeo) sin simulación."""

    model_version: str = "sam2.1"

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        config_name: Optional[str] = None,
        prefer_fp16: Optional[bool] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path or settings.sam2_checkpoint)
        self.config_name = config_name
        self.prefer_fp16 = settings.prefer_fp16 if prefer_fp16 is None else prefer_fp16
        self._image_predictor: Any = None
        self._video_predictor: Any = None
        self._device: Optional[str] = None

    @property
    def device(self) -> str:
        if self._device is None:
            try:
                torch = _import_torch()
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            except ModelNotAvailableError:
                self._device = "unavailable"
        return self._device

    def is_available(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        try:
            import torch  # noqa: F401
            from sam2.build_sam import build_sam2, build_sam2_video_predictor  # noqa: F401
            return True
        except ImportError:
            return False

    def _resolve_config_name(self) -> str:
        if self.config_name:
            return self.config_name
        name = self.checkpoint_path.stem.lower()
        if "tiny" in name or "_t" in name:
            return "configs/sam2.1/sam2.1_hiera_t.yaml"
        if "small" in name or "_s" in name:
            return "configs/sam2.1/sam2.1_hiera_s.yaml"
        if "base" in name or "_b+" in name or "b_plus" in name:
            return "configs/sam2.1/sam2.1_hiera_b+.yaml"
        if "large" in name or "_l" in name:
            return "configs/sam2.1/sam2.1_hiera_l.yaml"
        return _DEFAULT_CONFIGS[0]

    def _autocast_ctx(self) -> Any:
        torch = _import_torch()
        if self.device == "cuda" and self.prefer_fp16:
            return torch.autocast("cuda", dtype=torch.float16)
        return torch.autocast("cpu", enabled=False)

    def load(self) -> None:
        if not self.is_available():
            raise ModelNotAvailableError(
                f"SAM 2.1 no está disponible. Verifica que `torch`, `sam2` estén instalados "
                f"y el checkpoint exista en: {self.checkpoint_path}"
            )
        if self._image_predictor is not None:
            return

        torch = _import_torch()
        if not hasattr(torch.jit, "script"):
            torch.jit.script = lambda obj, *args, **kwargs: obj
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        cfg = self._resolve_config_name()
        model = build_sam2(cfg, str(self.checkpoint_path), device=self.device)
        self._image_predictor = SAM2ImagePredictor(model)

    def load_video_predictor(self) -> Any:
        if not self.is_available():
            raise ModelNotAvailableError(
                f"SAM 2.1 Video Predictor no está disponible. Verifica `torch`, `sam2` "
                f"y el checkpoint en: {self.checkpoint_path}"
            )
        if self._video_predictor is not None:
            return self._video_predictor

        torch = _import_torch()
        if not hasattr(torch.jit, "script"):
            torch.jit.script = lambda obj, *args, **kwargs: obj
        from sam2.build_sam import build_sam2_video_predictor

        cfg = self._resolve_config_name()
        self._video_predictor = build_sam2_video_predictor(
            cfg,
            str(self.checkpoint_path),
            device=self.device,
        )
        return self._video_predictor

    def release(self) -> None:
        """Libera VRAM y memoria del predictor cuando no se necesita."""
        self._image_predictor = None
        self._video_predictor = None
        try:
            torch = _import_torch()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ModelNotAvailableError:
            pass

    def predict_mask(
        self,
        frame_bgr: np.ndarray,
        positive_points: list[tuple[int, int]],
        negative_points: list[tuple[int, int]],
        *,
        box: Optional[tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        if not positive_points and box is None:
            raise ValueError("Se requiere al menos un punto positivo o una caja para segmentar.")
        self.load()
        torch = _import_torch()

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        coords = None
        labels = None
        if positive_points or negative_points:
            coords = np.array(
                [[float(x), float(y)] for x, y in positive_points]
                + [[float(x), float(y)] for x, y in negative_points],
                dtype=np.float32,
            )
            labels = np.array(
                [1] * len(positive_points) + [0] * len(negative_points),
                dtype=np.int32,
            )
        box_arr = np.array(box, dtype=np.float32) if box is not None else None

        with torch.inference_mode(), self._autocast_ctx():
            self._image_predictor.set_image(frame_rgb)
            masks, scores, _ = self._image_predictor.predict(
                point_coords=coords,
                point_labels=labels,
                box=box_arr,
                multimask_output=True,
            )

        # Elegir directamente la máscara más completa (personaje entero) sin agarrar todo el fondo
        max_allowed = int(frame_bgr.shape[0] * frame_bgr.shape[1] * 0.60)
        areas = [int(np.count_nonzero(m > 0)) for m in masks]
        valid = [i for i, a in enumerate(areas) if 0 < a <= max_allowed]
        if valid:
            best_idx = max(valid, key=lambda i: areas[i])
        else:
            best_idx = int(np.argmax(scores))
        return (masks[best_idx] > 0).astype(np.uint8) * 255
