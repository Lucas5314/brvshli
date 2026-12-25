"""Fase 1: Identificación y separación de instancias de objetos (CC + Watershed + identidad temporal)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import cv2
import numpy as np


@dataclass
class InstanceInfo:
    """Representa un objeto individual separado dentro de un fotograma."""

    instance_id: int
    mask: np.ndarray  # uint8 (0 o 255)
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    area: int
    centroid: tuple[float, float]
    touched_positive: bool = False
    touched_negative: bool = False
    source: str = "connected_components"
    matched_object_id: Optional[str] = None


@dataclass
class SeparationResult:
    """Resultado completo de la fase de identificación y separación de instancias."""

    instances: list[InstanceInfo] = field(default_factory=list)
    selected_mask: np.ndarray | None = None
    neighbor_mask: np.ndarray | None = None
    method_used: str = "none"


def _compute_instance_stats(
    instance_id: int,
    mask_bool: np.ndarray,
    pos_pts: list[tuple[int, int]],
    neg_pts: list[tuple[int, int]],
    source: str,
) -> InstanceInfo:
    h, w = mask_bool.shape[:2]
    ys, xs = np.nonzero(mask_bool)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    area = int(xs.size)
    cx, cy = float(xs.mean()), float(ys.mean())

    touched_pos = False
    for px, py in pos_pts:
        ix = max(0, min(w - 1, int(px)))
        iy = max(0, min(h - 1, int(py)))
        if mask_bool[iy, ix]:
            touched_pos = True
            break

    touched_neg = False
    for nx, ny in neg_pts:
        ix = max(0, min(w - 1, int(nx)))
        iy = max(0, min(h - 1, int(ny)))
        if mask_bool[iy, ix]:
            touched_neg = True
            break

    return InstanceInfo(
        instance_id=instance_id,
        mask=mask_bool.astype(np.uint8) * 255,
        bbox=(x0, y0, x1 - x0 + 1, y1 - y0 + 1),
        area=area,
        centroid=(cx, cy),
        touched_positive=touched_pos,
        touched_negative=touched_neg,
        source=source,
    )


class InstanceSeparator:
    """Separa objetos próximos o en contacto preservando prioridad manual del usuario."""

    def __init__(self, *, min_instance_area: int = 24, watershed_dist_ratio: float = 0.32) -> None:
        self.min_instance_area = min_instance_area
        self.watershed_dist_ratio = watershed_dist_ratio

    def separate(
        self,
        frame_bgr: np.ndarray,
        coarse_mask_u8: np.ndarray,
        *,
        positive_points: Optional[list[tuple[int, int]]] = None,
        negative_points: Optional[list[tuple[int, int]]] = None,
        use_watershed_for_touching: bool = True,
    ) -> SeparationResult:
        """Identifica instancias individuales y separa la seleccionada de objetos vecinos."""
        h, w = frame_bgr.shape[:2]
        m = coarse_mask_u8
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        binary = (m > 127).astype(np.uint8)
        pos_pts = positive_points or []
        neg_pts = negative_points or []

        if not np.any(binary):
            empty = np.zeros((h, w), dtype=np.uint8)
            return SeparationResult(instances=[], selected_mask=empty, neighbor_mask=empty, method_used="empty")

        # Si hay puntos positivos y negativos dentro del mismo componente, usar Watershed guiado por marcadores
        if use_watershed_for_touching and pos_pts and neg_pts:
            ws_res = self._watershed_with_markers(frame_bgr, binary, pos_pts, neg_pts)
            if ws_res is not None:
                return ws_res

        # Paso base: componentes conectados
        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        instances: list[InstanceInfo] = []
        next_id = 1

        for cid in range(1, num_cc):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < self.min_instance_area:
                continue
            comp_bool = labels == cid

            # Si el usuario no puso negativos pero un solo componente parece contener
            # dos objetos unidos por un cuello estrecho, intentar separación por distancia + Watershed
            if use_watershed_for_touching and pos_pts and not neg_pts:
                sub = self._split_touching_by_distance(frame_bgr, comp_bool, pos_pts)
                if sub is not None and len(sub) > 1:
                    for sub_bool in sub:
                        if int(np.count_nonzero(sub_bool)) >= self.min_instance_area:
                            instances.append(
                                _compute_instance_stats(next_id, sub_bool, pos_pts, neg_pts, source="watershed_distance")
                            )
                            next_id += 1
                    continue

            instances.append(
                _compute_instance_stats(next_id, comp_bool, pos_pts, neg_pts, source="connected_components")
            )
            next_id += 1

        if not instances:
            empty = np.zeros((h, w), dtype=np.uint8)
            return SeparationResult(instances=[], selected_mask=empty, neighbor_mask=empty, method_used="filtered_empty")

        selected_bool = np.zeros((h, w), dtype=bool)
        neighbor_bool = np.zeros((h, w), dtype=bool)

        pos_touched = [inst for inst in instances if inst.touched_positive]
        if pos_touched:
            for inst in instances:
                if inst.touched_positive and not inst.touched_negative:
                    selected_bool |= inst.mask > 127
                elif inst.touched_positive and inst.touched_negative:
                    # Prioridad manual: mantener la instancia si tiene clic positivo
                    selected_bool |= inst.mask > 127
                else:
                    neighbor_bool |= inst.mask > 127
        else:
            # Sin clic positivo exacto dentro de un componente: elegir el más grande
            largest = max(instances, key=lambda i: i.area)
            for inst in instances:
                if inst.instance_id == largest.instance_id:
                    selected_bool |= inst.mask > 127
                else:
                    neighbor_bool |= inst.mask > 127

        method = (
            "watershed_distance"
            if any(i.source == "watershed_distance" for i in instances)
            else "connected_components"
        )
        return SeparationResult(
            instances=instances,
            selected_mask=selected_bool.astype(np.uint8) * 255,
            neighbor_mask=neighbor_bool.astype(np.uint8) * 255,
            method_used=method,
        )

    def _watershed_with_markers(
        self,
        frame_bgr: np.ndarray,
        binary: np.ndarray,
        pos_pts: list[tuple[int, int]],
        neg_pts: list[tuple[int, int]],
    ) -> Optional[SeparationResult]:
        """Separa dos objetos en contacto cuando el usuario puso clics (+) y (-)."""
        h, w = frame_bgr.shape[:2]
        # Comprobar si algún punto negativo cae dentro (o muy cerca) de la máscara binaria
        neg_inside = []
        for nx, ny in neg_pts:
            ix = max(0, min(w - 1, int(nx)))
            iy = max(0, min(h - 1, int(ny)))
            if binary[iy, ix]:
                neg_inside.append((ix, iy))
        if not neg_inside:
            return None

        markers = np.zeros((h, w), dtype=np.int32)
        # Fondo seguro = fuera de la máscara dilatada
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        bg_sure = cv2.dilate(binary, k) == 0
        markers[bg_sure] = 1

        # Semillas del objeto seleccionado (etiqueta 2)
        brush = max(3, min(h, w) // 120)
        for px, py in pos_pts:
            ix = max(0, min(w - 1, int(px)))
            iy = max(0, min(h - 1, int(py)))
            cv2.circle(markers, (ix, iy), brush, 2, -1)

        # Semillas del objeto vecino a excluir (etiqueta 3)
        for nx, ny in neg_inside:
            cv2.circle(markers, (nx, ny), brush, 3, -1)

        if not np.any(markers == 2) or not np.any(markers == 3):
            return None

        img_ws = frame_bgr.copy()
        cv2.watershed(img_ws, markers)

        sel_bool = (markers == 2) & (binary > 0)
        nei_bool = (markers == 3) & (binary > 0)
        if int(np.count_nonzero(sel_bool)) < self.min_instance_area:
            return None

        instances = [
            _compute_instance_stats(1, sel_bool, pos_pts, neg_pts, source="watershed_markers"),
        ]
        if int(np.count_nonzero(nei_bool)) >= self.min_instance_area:
            instances.append(
                _compute_instance_stats(2, nei_bool, pos_pts, neg_pts, source="watershed_markers")
            )

        return SeparationResult(
            instances=instances,
            selected_mask=sel_bool.astype(np.uint8) * 255,
            neighbor_mask=nei_bool.astype(np.uint8) * 255,
            method_used="watershed_markers",
        )

    def _split_touching_by_distance(
        self,
        frame_bgr: np.ndarray,
        comp_bool: np.ndarray,
        pos_pts: list[tuple[int, int]],
    ) -> Optional[list[np.ndarray]]:
        """Divide un componente solo si la transformada de distancia revela >=2 núcleos claros."""
        h, w = comp_bool.shape[:2]
        comp_u8 = comp_bool.astype(np.uint8)
        dist = cv2.distanceTransform(comp_u8, cv2.DIST_L2, 5)
        max_d = float(dist.max())
        if max_d < 8.0:
            return None

        sure_fg = (dist >= max_d * max(0.45, self.watershed_dist_ratio + 0.18)).astype(np.uint8)
        num_seeds, seed_labels = cv2.connectedComponents(sure_fg, connectivity=8)
        if num_seeds <= 2:
            # Solo 1 núcleo -> no dividir un objeto único (como un torso con brazo)
            return None

        # Exigir que al menos uno de los clics positivos caiga en uno de los núcleos
        # y que los núcleos no sean ruido diminuto
        valid_seeds = []
        for sid in range(1, num_seeds):
            area = int(np.count_nonzero(seed_labels == sid))
            if area >= max(20, int(0.05 * np.count_nonzero(comp_bool))):
                valid_seeds.append(sid)
        if len(valid_seeds) < 2:
            return None

        markers = np.zeros((h, w), dtype=np.int32)
        markers[~comp_bool] = 1
        for new_id, sid in enumerate(valid_seeds, start=2):
            markers[seed_labels == sid] = new_id

        img_ws = frame_bgr.copy()
        cv2.watershed(img_ws, markers)

        parts: list[np.ndarray] = []
        for new_id in range(2, 2 + len(valid_seeds)):
            part = (markers == new_id) & comp_bool
            if np.any(part):
                parts.append(part)

        # Verificar que al menos una parte contiene el clic positivo; si no, abortar división
        if pos_pts:
            any_hit = any(
                any(part[max(0, min(h - 1, int(py))), max(0, min(w - 1, int(px)))] for px, py in pos_pts)
                for part in parts
            )
            if not any_hit:
                return None
        return parts

    def match_instances_across_frames(
        self,
        prev_instances: list[InstanceInfo],
        curr_instances: list[InstanceInfo],
        *,
        min_iou: float = 0.15,
    ) -> dict[int, int]:
        """Empareja instancias entre fotogramas consecutivos mediante IoU (id_actual -> id_previo)."""
        matches: dict[int, int] = {}
        used_prev: set[int] = set()

        for curr in curr_instances:
            c_mask = curr.mask > 127
            best_iou = min_iou
            best_prev: Optional[InstanceInfo] = None

            for prev in prev_instances:
                if prev.instance_id in used_prev:
                    continue
                p_mask = prev.mask > 127
                inter = int(np.count_nonzero(c_mask & p_mask))
                if inter == 0:
                    continue
                union = int(np.count_nonzero(c_mask | p_mask))
                iou = inter / max(union, 1)
                if iou > best_iou:
                    best_iou = iou
                    best_prev = prev

            if best_prev is not None:
                matches[curr.instance_id] = best_prev.instance_id
                curr.matched_object_id = best_prev.matched_object_id
                used_prev.add(best_prev.instance_id)

        return matches
