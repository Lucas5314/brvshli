"""Fase 10: Caché LRU de contornos y utilidades ROI para optimizar procesamiento por fotograma."""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional
import numpy as np

from backend.engines.boundary_tracer import TracedBoundary
from backend.engines.spatial_barrier import AllowedRegion


class ContourCache:
    """Almacena en memoria los contornos y regiones permitidas ya calculados por fotograma."""

    def __init__(self, max_entries: int = 256) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: OrderedDict[tuple[str, int, str], tuple[TracedBoundary, AllowedRegion]] = OrderedDict()

    def get(self, key: str, frame_index: int, object_id: str = "default") -> Optional[tuple[TracedBoundary, AllowedRegion]]:
        full_key = (key, int(frame_index), object_id)
        item = self._store.get(full_key)
        if item is not None:
            self._store.move_to_end(full_key)
        return item

    def put(
        self,
        key: str,
        frame_index: int,
        boundary: TracedBoundary,
        region: AllowedRegion,
        object_id: str = "default",
    ) -> None:
        full_key = (key, int(frame_index), object_id)
        self._store[full_key] = (boundary, region)
        self._store.move_to_end(full_key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


def compute_roi_bbox(
    mask_u8: np.ndarray,
    frame_shape: tuple[int, int],
    *,
    pad: int = 24,
) -> tuple[int, int, int, int]:
    """Calcula el bounding box (x, y, w, h) de la región de interés alrededor de la máscara."""
    h, w = frame_shape[:2]
    ys, xs = np.nonzero(mask_u8 > 127)
    if xs.size == 0:
        return (0, 0, w, h)
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    return (x0, y0, x1 - x0, y1 - y0)
