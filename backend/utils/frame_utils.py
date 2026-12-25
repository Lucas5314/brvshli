"""Utilidades para nombrar, leer y escribir fotogramas."""
from pathlib import Path
from typing import Optional
import cv2
import numpy as np


def frame_filename(index: int, ext: str = "png") -> str:
    return f"frame_{index:06d}.{ext}"


def list_frame_files(frames_dir: Path) -> list[Path]:
    if not frames_dir.exists():
        return []
    files = sorted(
        p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    return files


def read_frame(frame_path: Path) -> np.ndarray:
    img = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer el fotograma: {frame_path}")
    return img


def save_rgba_frame(output_path: Path, bgr_frame: np.ndarray, alpha_mask: np.ndarray) -> Path:
    """Guarda un PNG con canal alfa (BGRA) a partir de BGR + máscara 0..255."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if alpha_mask.shape[:2] != bgr_frame.shape[:2]:
        alpha_mask = cv2.resize(
            alpha_mask,
            (bgr_frame.shape[1], bgr_frame.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    alpha_u8 = np.clip(alpha_mask, 0, 255).astype(np.uint8)
    bgra = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = alpha_u8
    cv2.imwrite(str(output_path), bgra)
    return output_path


def find_frame_path(frames_dir: Path, index: int) -> Optional[Path]:
    for ext in ("png", "jpg", "jpeg"):
        candidate = frames_dir / frame_filename(index, ext)
        if candidate.exists():
            return candidate
    all_frames = list_frame_files(frames_dir)
    if 0 <= index < len(all_frames):
        return all_frames[index]
    return None
