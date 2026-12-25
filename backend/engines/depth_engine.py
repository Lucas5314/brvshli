"""Motor de estimación de profundidad (Depth Anything V2 y Video Depth Anything)."""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Optional
import cv2
import numpy as np

from backend.models.depth_model import DepthAnythingV2Adapter, VideoDepthAnythingAdapter
from backend.utils.frame_utils import list_frame_files, read_frame


class BaseDepthEngine(ABC):
    @abstractmethod
    def status(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def estimate_depth(self, frame_bgr: np.ndarray) -> np.ndarray:
        ...


class DepthAnythingV2Engine(BaseDepthEngine):
    def __init__(self, adapter: Optional[DepthAnythingV2Adapter] = None) -> None:
        self.adapter = adapter or DepthAnythingV2Adapter()

    def status(self) -> dict[str, Any]:
        available = self.adapter.is_available()
        return {
            "engine": "depth_anything_v2",
            "available": available,
            "checkpoint": str(self.adapter.checkpoint_path),
            "description": (
                "Depth Anything V2 listo."
                if available
                else "No disponible: falta instalar pesos de Depth Anything V2."
            ),
        }

    def estimate_depth(self, frame_bgr: np.ndarray) -> np.ndarray:
        return self.adapter.estimate_depth(frame_bgr)

    def estimate_depth_batch(
        self,
        frames_dir: Path,
        output_dir: Path,
        *,
        batch_size: int = 8,
        resume: bool = True,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict[str, Any]:
        """Genera mapas de profundidad fotograma a fotograma sin saturar RAM."""
        frame_files = list_frame_files(frames_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        total = len(frame_files)
        processed = 0
        skipped = 0

        for start in range(0, total, max(1, batch_size)):
            batch = frame_files[start : start + max(1, batch_size)]
            for offset, fpath in enumerate(batch):
                idx = start + offset + 1
                out_path = output_dir / f"frame_{idx:06d}.png"
                if resume and out_path.exists():
                    skipped += 1
                    continue
                bgr = read_frame(fpath)
                depth_u8 = self.estimate_depth(bgr)
                cv2.imwrite(str(out_path), depth_u8)
                processed += 1
            if progress_cb:
                done = min(start + len(batch), total)
                progress_cb((done / max(total, 1)) * 100.0, f"Estimando profundidad ({done}/{total})...")

        return {
            "engine": "depth_anything_v2",
            "processed": processed,
            "skipped": skipped,
            "output_dir": str(output_dir),
        }


class VideoDepthAnythingEngine(BaseDepthEngine):
    def __init__(self, adapter: Optional[VideoDepthAnythingAdapter] = None) -> None:
        self.adapter = adapter or VideoDepthAnythingAdapter()

    def status(self) -> dict[str, Any]:
        available = self.adapter.is_available()
        return {
            "engine": "video_depth_anything",
            "available": available,
            "checkpoint": str(self.adapter.checkpoint_path),
            "description": (
                "Video Depth Anything listo."
                if available
                else "No disponible: falta checkpoint de Video Depth Anything."
            ),
        }

    def estimate_depth(self, frame_bgr: np.ndarray) -> np.ndarray:
        return self.adapter.estimate_sequence_depth([frame_bgr])[0]

    def estimate_depth_batch(
        self,
        frames_dir: Path,
        output_dir: Path,
        *,
        fps: float = 25.0,
        segment_size: int = 32,
        resume: bool = True,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict[str, Any]:
        frame_files = list_frame_files(frames_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        total = len(frame_files)
        processed = 0
        skipped = 0

        for start in range(0, total, max(1, segment_size)):
            batch_paths = frame_files[start : start + max(1, segment_size)]
            out_paths = [output_dir / f"frame_{start + i + 1:06d}.png" for i in range(len(batch_paths))]
            if resume and all(p.exists() for p in out_paths):
                skipped += len(batch_paths)
                continue

            frames_bgr = [read_frame(p) for p in batch_paths]
            depths = self.adapter.estimate_sequence_depth(frames_bgr, fps=fps)
            for out_path, d in zip(out_paths, depths):
                cv2.imwrite(str(out_path), d)
                processed += 1
            if progress_cb:
                done = min(start + len(batch_paths), total)
                progress_cb((done / max(total, 1)) * 100.0, f"Profundidad temporal ({done}/{total})...")

        return {
            "engine": "video_depth_anything",
            "processed": processed,
            "skipped": skipped,
            "output_dir": str(output_dir),
        }
