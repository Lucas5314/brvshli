"""Utilidades para combinar, suavizar y persistir máscaras."""
from pathlib import Path
import cv2
import numpy as np


def save_mask(mask_path: Path, mask: np.ndarray) -> Path:
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask_u8 = np.clip(mask, 0, 255).astype(np.uint8)
    cv2.imwrite(str(mask_path), mask_u8)
    return mask_path


def load_mask(mask_path: Path) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"No se pudo leer la máscara: {mask_path}")
    return mask


def combine_masks(masks: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Combina múltiples máscaras mediante máximo (unión lógica)."""
    combined = np.zeros(shape, dtype=np.uint8)
    for mask in masks:
        if mask.shape[:2] != shape:
            mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        combined = np.maximum(combined, mask.astype(np.uint8))
    return combined


def feather_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    ksize = radius * 2 + 1
    return cv2.GaussianBlur(mask, (ksize, ksize), 0)
