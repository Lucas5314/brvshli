"""Motor de consistencia temporal: Optical Flow Farneback (activo), RAFT y estabilización de máscaras."""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Optional
import cv2
import numpy as np

from backend.core.config import settings
from backend.models.sam2_model import ModelNotAvailableError
from backend.utils.frame_utils import list_frame_files, read_frame
from backend.utils.mask_utils import load_mask, save_mask


class BaseTemporalEngine(ABC):
    @abstractmethod
    def status(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def compute_optical_flow(self, prev_frame_bgr: np.ndarray, curr_frame_bgr: np.ndarray) -> np.ndarray:
        ...


def warp_mask_with_flow(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Proyecta una máscara del fotograma anterior al actual usando Optical Flow denso (x, y)."""
    h, w = flow.shape[:2]
    m = mask.astype(np.float32)
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x - flow[:, :, 0]
    map_y = grid_y - flow[:, :, 1]
    warped = cv2.remap(m, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.clip(warped, 0, 255).astype(np.uint8)


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Calcula la intersección sobre unión (IoU) entre dos máscaras binarias."""
    a = mask_a > 127
    b = mask_b > 127
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 1.0
    inter = int(np.count_nonzero(a & b))
    return inter / union


class FarnebackTemporalEngine(BaseTemporalEngine):
    """Cálculo real de Optical Flow denso mediante OpenCV Farneback."""

    def status(self) -> dict[str, Any]:
        return {
            "engine": "optical_flow_farneback",
            "available": True,
            "description": "Optical Flow denso disponible vía OpenCV (Farneback).",
        }

    def compute_optical_flow(self, prev_frame_bgr: np.ndarray, curr_frame_bgr: np.ndarray) -> np.ndarray:
        prev_gray = cv2.cvtColor(prev_frame_bgr, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.calcOpticalFlowFarneback(
            prev_gray,
            curr_gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )


class RAFTOpticalFlowEngine(BaseTemporalEngine):
    """Adaptador real para RAFT (PyTorch/torchvision) sin simulación."""

    def __init__(self, checkpoint_path: Optional[Path] = None, prefer_fp16: Optional[bool] = None) -> None:
        self.checkpoint_path = Path(checkpoint_path or settings.raft_checkpoint)
        self.prefer_fp16 = settings.prefer_fp16 if prefer_fp16 is None else prefer_fp16
        self._model: Any = None
        self._device: Optional[str] = None

    def is_available(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        try:
            import torch  # noqa: F401
            from torchvision.models.optical_flow import raft_large  # noqa: F401
            return True
        except ImportError:
            return False

    def load(self) -> None:
        if not self.is_available():
            raise ModelNotAvailableError(
                f"RAFT no está disponible. Coloca el checkpoint en: {self.checkpoint_path} "
                "e instala `torch` + `torchvision`."
            )
        if self._model is not None:
            return
        import torch
        from torchvision.models.optical_flow import raft_large

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model = raft_large(weights=None)
        state = torch.load(str(self.checkpoint_path), map_location="cpu")
        model.load_state_dict(state)
        self._model = model.to(self._device).eval()

    def release(self) -> None:
        self._model = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def status(self) -> dict[str, Any]:
        available = self.is_available()
        return {
            "engine": "raft_optical_flow",
            "available": available,
            "checkpoint": str(self.checkpoint_path),
            "description": (
                "RAFT listo (CUDA/CPU)."
                if available
                else "No disponible: falta checkpoint RAFT en /models/raft/ o `torchvision` optical_flow."
            ),
        }

    def compute_optical_flow(self, prev_frame_bgr: np.ndarray, curr_frame_bgr: np.ndarray) -> np.ndarray:
        self.load()
        import torch
        import torch.nn.functional as F

        h, w = prev_frame_bgr.shape[:2]
        # RAFT requiere dimensiones múltiplos de 8
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8

        img1 = torch.from_numpy(cv2.cvtColor(prev_frame_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
        img2 = torch.from_numpy(cv2.cvtColor(curr_frame_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
        img1 = (img1 * 2.0 - 1.0).unsqueeze(0).to(self._device)
        img2 = (img2 * 2.0 - 1.0).unsqueeze(0).to(self._device)

        if pad_h or pad_w:
            img1 = F.pad(img1, (0, pad_w, 0, pad_h), mode="replicate")
            img2 = F.pad(img2, (0, pad_w, 0, pad_h), mode="replicate")

        autocast_ctx = (
            torch.autocast("cuda", dtype=torch.float16)
            if self._device == "cuda" and self.prefer_fp16
            else torch.autocast("cpu", enabled=False)
        )
        with torch.inference_mode(), autocast_ctx:
            flow_preds = self._model(img1, img2)
            flow = flow_preds[-1][0, :, :h, :w].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
        return flow


def stabilize_masks_batch(
    frames_dir: Path,
    masks_dir: Path,
    output_dir: Path,
    *,
    engine: BaseTemporalEngine | None = None,
    temporal_weight: float = 0.35,
    iou_skip_threshold: float = 0.96,
    manual_keyframes: Optional[set[int]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict[str, Any]:
    """Estabiliza máscaras usando Optical Flow solo cuando el IoU sugiere parpadeo."""
    flow_engine = engine or FarnebackTemporalEngine()
    frame_files = list_frame_files(frames_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    keyframes = manual_keyframes or set()

    total = len(frame_files)
    prev_frame: Optional[np.ndarray] = None
    prev_mask: Optional[np.ndarray] = None
    stabilized_count = 0
    skipped_stable = 0

    for idx, frame_path in enumerate(frame_files, start=1):
        mask_path = masks_dir / f"frame_{idx:06d}.png"
        if not mask_path.exists():
            continue

        curr_frame = read_frame(frame_path)
        curr_mask = load_mask(mask_path)

        # Las selecciones manuales siempre tienen prioridad absoluta
        if idx in keyframes or prev_frame is None or prev_mask is None:
            out_mask = curr_mask
            skipped_stable += 1
        else:
            flow = flow_engine.compute_optical_flow(prev_frame, curr_frame)
            warped_prev = warp_mask_with_flow(prev_mask, flow)
            iou = compute_mask_iou(curr_mask, warped_prev)

            if iou >= iou_skip_threshold:
                # SAM 2 ya dio resultado consistente: evitar suavizado innecesario
                out_mask = curr_mask
                skipped_stable += 1
            else:
                alpha_blend = float(np.clip(temporal_weight, 0.0, 0.7))
                blended = (
                    curr_mask.astype(np.float32) * (1.0 - alpha_blend)
                    + warped_prev.astype(np.float32) * alpha_blend
                )
                out_mask = np.clip(blended, 0, 255).astype(np.uint8)
                stabilized_count += 1

        save_mask(output_dir / f"frame_{idx:06d}.png", out_mask)
        prev_frame = curr_frame
        prev_mask = out_mask

        if progress_cb and (idx % 5 == 0 or idx == total):
            progress_cb((idx / max(total, 1)) * 100.0, f"Estabilizando temporalmente {idx}/{total}...")

    return {
        "engine": flow_engine.status()["engine"],
        "stabilized_frames": stabilized_count,
        "skipped_stable_or_manual": skipped_stable,
        "output_dir": str(output_dir),
    }
