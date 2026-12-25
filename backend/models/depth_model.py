"""Adaptadores reales para Depth Anything V2 y Video Depth Anything (sin simulación)."""
from pathlib import Path
from typing import Any, Optional
import cv2
import numpy as np

from backend.core.config import settings
from backend.models.sam2_model import ModelNotAvailableError


def _normalize_depth_to_uint8(depth: np.ndarray) -> np.ndarray:
    """Normaliza un mapa de profundidad float a uint8 [0..255] (mayor = más cercano)."""
    d = depth.astype(np.float32)
    d_min = float(np.nanmin(d))
    d_max = float(np.nanmax(d))
    if d_max - d_min < 1e-6:
        return np.zeros(d.shape[:2], dtype=np.uint8)
    norm = (d - d_min) / (d_max - d_min)
    return np.clip(norm * 255.0, 0, 255).astype(np.uint8)


class DepthAnythingV2Adapter:
    """Adaptador real para Depth Anything V2 (PyTorch o ONNX Runtime)."""

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        encoder: str = "vitl",
        use_onnx: Optional[bool] = None,
        prefer_fp16: Optional[bool] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path or settings.depth_checkpoint)
        self.encoder = self._infer_encoder(encoder)
        self.use_onnx = settings.use_onnx_runtime if use_onnx is None else use_onnx
        self.prefer_fp16 = settings.prefer_fp16 if prefer_fp16 is None else prefer_fp16
        self._model: Any = None
        self._ort_session: Any = None
        self._device: Optional[str] = None

    def _infer_encoder(self, default: str) -> str:
        name = self.checkpoint_path.stem.lower()
        for enc in ("vitg", "vitl", "vitb", "vits"):
            if enc in name:
                return enc
        return default

    def _is_onnx_checkpoint(self) -> bool:
        return self.checkpoint_path.suffix.lower() == ".onnx"

    def is_available(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        if self._is_onnx_checkpoint():
            try:
                import onnxruntime  # noqa: F401
                return True
            except ImportError:
                return False
        try:
            import torch  # noqa: F401
            from depth_anything_v2.dpt import DepthAnythingV2  # noqa: F401
            return True
        except ImportError:
            return False

    def load(self) -> None:
        if not self.is_available():
            raise ModelNotAvailableError(
                f"Depth Anything V2 no está disponible. Coloca el checkpoint en: {self.checkpoint_path} "
                "e instala `depth_anything_v2` + `torch` (o `onnxruntime` para .onnx)."
            )
        if self._is_onnx_checkpoint():
            if self._ort_session is not None:
                return
            import onnxruntime as ort
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._ort_session = ort.InferenceSession(str(self.checkpoint_path), providers=providers)
            return

        if self._model is not None:
            return
        import torch
        from depth_anything_v2.dpt import DepthAnythingV2

        configs = {
            "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
            "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
            "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
        }
        model_cfg = configs.get(self.encoder, configs["vitl"])
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model = DepthAnythingV2(**model_cfg)
        state = torch.load(str(self.checkpoint_path), map_location="cpu")
        model.load_state_dict(state)
        self._model = model.to(self._device).eval()

    def release(self) -> None:
        self._model = None
        self._ort_session = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def estimate_depth(self, frame_bgr: np.ndarray, *, input_size: int = 518) -> np.ndarray:
        self.load()
        h, w = frame_bgr.shape[:2]

        if self._is_onnx_checkpoint():
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            resized = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_CUBIC)
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            tensor = ((resized - mean) / std).transpose(2, 0, 1)[None, ...]
            input_name = self._ort_session.get_inputs()[0].name
            out = self._ort_session.run(None, {input_name: tensor})[0]
            depth = np.squeeze(out)
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC)
            return _normalize_depth_to_uint8(depth)

        import torch
        autocast_ctx = (
            torch.autocast("cuda", dtype=torch.float16)
            if self._device == "cuda" and self.prefer_fp16
            else torch.autocast("cpu", enabled=False)
        )
        with torch.inference_mode(), autocast_ctx:
            depth = self._model.infer_image(frame_bgr, input_size=input_size)
        return _normalize_depth_to_uint8(depth)


class VideoDepthAnythingAdapter(DepthAnythingV2Adapter):
    """Adaptador real para Video Depth Anything con consistencia temporal."""

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        encoder: str = "vitl",
        prefer_fp16: Optional[bool] = None,
    ) -> None:
        super().__init__(
            checkpoint_path or settings.video_depth_checkpoint,
            encoder=encoder,
            prefer_fp16=prefer_fp16,
        )

    def is_available(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        try:
            import torch  # noqa: F401
            from video_depth_anything.video_depth import VideoDepthAnything  # noqa: F401
            return True
        except ImportError:
            return False

    def load(self) -> None:
        if not self.is_available():
            raise ModelNotAvailableError(
                f"Video Depth Anything no está disponible. Coloca el checkpoint en: {self.checkpoint_path} "
                "e instala `video_depth_anything` + `torch`."
            )
        if self._model is not None:
            return
        import torch
        from video_depth_anything.video_depth import VideoDepthAnything

        configs = {
            "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        }
        model_cfg = configs.get(self.encoder, configs["vitl"])
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model = VideoDepthAnything(**model_cfg)
        state = torch.load(str(self.checkpoint_path), map_location="cpu")
        model.load_state_dict(state, strict=True)
        self._model = model.to(self._device).eval()

    def estimate_sequence_depth(
        self,
        frames_bgr: list[np.ndarray],
        *,
        fps: float = 25.0,
        input_size: int = 518,
    ) -> list[np.ndarray]:
        if not frames_bgr:
            return []
        self.load()
        import torch

        frames_rgb = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr], axis=0)
        autocast_ctx = (
            torch.autocast("cuda", dtype=torch.float16)
            if self._device == "cuda" and self.prefer_fp16
            else torch.autocast("cpu", enabled=False)
        )
        with torch.inference_mode(), autocast_ctx:
            depths, _ = self._model.infer_video_depth(
                frames_rgb,
                target_fps=fps,
                input_size=input_size,
                device=self._device,
            )

        # Normalización global del lote para mantener consistencia de escala temporal
        d_min = float(np.nanmin(depths))
        d_max = float(np.nanmax(depths))
        denom = max(d_max - d_min, 1e-6)
        return [np.clip(((d - d_min) / denom) * 255.0, 0, 255).astype(np.uint8) for d in depths]
