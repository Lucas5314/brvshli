"""Fases 2, 3, 4 y 5: Detección de frontera exterior, seguimiento geométrico, puntuación de confianza y reconstrucción."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional
import cv2
import numpy as np

from backend.engines.composition_engine import detect_lineart_barrier, is_lineart_style

SegmentStatus = Literal["confirmed", "probable", "uncertain"]


@dataclass
class BoundaryEvidence:
    """Mapas combinados de evidencia de frontera exterior para un fotograma o ROI."""

    canny: np.ndarray            # bool
    grad_mag: np.ndarray         # float32 (luminancia Sobel/Scharr)
    grad_x: np.ndarray           # float32
    grad_y: np.ndarray           # float32
    color_grad: np.ndarray       # float32 (gradiente cromático en Lab)
    combined_strength: np.ndarray  # float32 normalizado [0..1]
    lineart_mask: np.ndarray     # bool (vacío en fotos reales salvo trazos muy claros)
    edge_continuity: np.ndarray  # float32 [0..1]
    is_lineart: bool


@dataclass
class ContourSegment:
    """Mediciones geométricas y visuales de un punto/segmento del contorno."""

    index: int
    point: tuple[float, float]
    normal: tuple[float, float]
    color_diff: float
    grad_mag: float
    grad_align: float
    direction_continuity: float
    curvature: float
    inout_contrast: float
    parallel_edge_dist: float
    lineart_hit: bool
    confidence: float
    status: SegmentStatus
    snapped_point: tuple[float, float]


@dataclass
class TracedBoundary:
    """Resultado completo del seguimiento geométrico y reconstrucción del contorno exterior."""

    outer_contour: np.ndarray  # contorno reconstruido principal (N, 1, 2)
    all_outer_contours: list[np.ndarray] = field(default_factory=list)
    hole_contours: list[np.ndarray] = field(default_factory=list)
    segments: list[ContourSegment] = field(default_factory=list)
    confirmed_ratio: float = 0.0
    probable_ratio: float = 0.0
    uncertain_ratio: float = 0.0
    mean_confidence: float = 0.0
    gap_count: int = 0
    is_lineart: bool = False
    roi_bbox: Optional[tuple[int, int, int, int]] = None


def compute_boundary_evidence(
    frame_bgr: np.ndarray,
    *,
    force_lineart: Optional[bool] = None,
    min_lineart_grad: float = 34.0,
) -> BoundaryEvidence:
    """Combina Canny, Sobel/Scharr, gradiente Lab, detección de lineart y continuidad."""
    is_la = is_lineart_style(frame_bgr) if force_lineart is None else force_lineart
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)

    # Gradientes de luminosidad (Scharr para mayor precisión direccional)
    gx = cv2.Scharr(gray_f, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(gray_f, cv2.CV_32F, 0, 1) / 16.0
    grad_mag = cv2.magnitude(gx, gy)

    # Gradiente cromático en Lab (capta cambios de color con igual luminosidad)
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    cg_sq = np.zeros_like(gray_f)
    for ch in range(3):
        cx = cv2.Scharr(lab[:, :, ch], cv2.CV_32F, 1, 0) / 16.0
        cy = cv2.Scharr(lab[:, :, ch], cv2.CV_32F, 0, 1) / 16.0
        cg_sq += cx * cx + cy * cy
    color_grad = np.sqrt(cg_sq)

    # Canny adaptativo basado en la mediana del fotograma
    med = float(np.median(gray))
    low = int(max(12, 0.55 * med))
    high = int(min(240, max(low + 25, 1.35 * med)))
    canny = cv2.Canny(gray, low, high) > 0

    # Reutilizar detect_lineart_barrier existente en dibujos/animaciones
    if is_la:
        lineart_mask = detect_lineart_barrier(frame_bgr, min_lineart_grad=min_lineart_grad, close_kernel_size=3)
    else:
        lineart_mask = np.zeros_like(canny, dtype=bool)

    # Continuidad de bordes: promedio local en vecindario 5x5
    edge_union = (canny | lineart_mask | (grad_mag >= 28.0)).astype(np.float32)
    edge_continuity = cv2.boxFilter(edge_union, cv2.CV_32F, (5, 5), normalize=True)

    # Normalización robusta [0..1]
    p95_g = max(float(np.percentile(grad_mag, 95)), 1e-3)
    p95_c = max(float(np.percentile(color_grad, 95)), 1e-3)
    norm_g = np.clip(grad_mag / p95_g, 0.0, 1.0)
    norm_c = np.clip(color_grad / p95_c, 0.0, 1.0)

    if is_la:
        combined = np.clip(
            0.35 * norm_g + 0.25 * norm_c + 0.15 * canny.astype(np.float32) + 0.25 * lineart_mask.astype(np.float32),
            0.0,
            1.0,
        )
    else:
        combined = np.clip(
            0.40 * norm_g + 0.40 * norm_c + 0.20 * canny.astype(np.float32),
            0.0,
            1.0,
        )

    return BoundaryEvidence(
        canny=canny,
        grad_mag=grad_mag,
        grad_x=gx,
        grad_y=gy,
        color_grad=color_grad,
        combined_strength=combined,
        lineart_mask=lineart_mask,
        edge_continuity=edge_continuity,
        is_lineart=is_la,
    )


class BoundaryTracer:
    """Rastrea geométricamente el contorno exterior, puntúa cada segmento y reconstruye la silueta."""

    def __init__(
        self,
        *,
        search_radius: int = 8,
        sample_offset: float = 4.0,
        confirmed_threshold: float = 0.68,
        probable_threshold: float = 0.42,
        max_contour_points: int = 360,
    ) -> None:
        self.search_radius = search_radius
        self.sample_offset = sample_offset
        self.confirmed_threshold = confirmed_threshold
        self.probable_threshold = probable_threshold
        self.max_contour_points = max_contour_points

    def trace_and_reconstruct(
        self,
        frame_bgr: np.ndarray,
        coarse_mask_u8: np.ndarray,
        *,
        force_lineart: Optional[bool] = None,
        roi_pad: int = 24,
        use_roi: bool = True,
    ) -> TracedBoundary:
        """Ejecuta Fases 2–5 sobre la máscara del objeto y devuelve la frontera reconstruida."""
        h, w = frame_bgr.shape[:2]
        m = coarse_mask_u8
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        binary = (m > 127).astype(np.uint8) * 255
        if not np.any(binary):
            empty = np.zeros((0, 1, 2), dtype=np.int32)
            return TracedBoundary(outer_contour=empty)

        # Optimización por ROI (Fase 10)
        ox, oy = 0, 0
        roi_bbox = (0, 0, w, h)
        if use_roi:
            ys, xs = np.nonzero(binary)
            x0 = max(0, int(xs.min()) - roi_pad)
            y0 = max(0, int(ys.min()) - roi_pad)
            x1 = min(w, int(xs.max()) + 1 + roi_pad)
            y1 = min(h, int(ys.max()) + 1 + roi_pad)
            ox, oy = x0, y0
            roi_bbox = (x0, y0, x1 - x0, y1 - y0)
            roi_bgr = frame_bgr[y0:y1, x0:x1]
            roi_bin = binary[y0:y1, x0:x1]
        else:
            roi_bgr = frame_bgr
            roi_bin = binary

        evidence = compute_boundary_evidence(roi_bgr, force_lineart=force_lineart)
        lab_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        contours, hierarchy = cv2.findContours(roi_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if not contours or hierarchy is None:
            empty = np.zeros((0, 1, 2), dtype=np.int32)
            return TracedBoundary(outer_contour=empty, is_lineart=evidence.is_lineart, roi_bbox=roi_bbox)

        outer_entries = [
            (i, cnt) for i, cnt in enumerate(contours)
            if hierarchy[0][i][3] == -1 and cv2.contourArea(cnt) >= 16
        ]
        hole_entries = [
            (i, cnt) for i, cnt in enumerate(contours)
            if hierarchy[0][i][3] != -1 and cv2.contourArea(cnt) >= 24
        ]
        if not outer_entries:
            empty = np.zeros((0, 1, 2), dtype=np.int32)
            return TracedBoundary(outer_contour=empty, is_lineart=evidence.is_lineart, roi_bbox=roi_bbox)

        # Ordenar de mayor a menor para analizar el contorno principal
        outer_entries.sort(key=lambda item: cv2.contourArea(item[1]), reverse=True)

        all_outer: list[np.ndarray] = []
        primary_segments: list[ContourSegment] = []
        primary_reconstructed: Optional[np.ndarray] = None

        for idx_o, (_, cnt) in enumerate(outer_entries):
            recon_cnt, segs = self._trace_single_contour(cnt, evidence, lab_roi, ox=ox, oy=oy)
            all_outer.append(recon_cnt)
            if idx_o == 0:
                primary_reconstructed = recon_cnt
                primary_segments = segs

        reconstructed_holes: list[np.ndarray] = []
        for _, h_cnt in hole_entries:
            r_hole, _ = self._trace_single_contour(h_cnt, evidence, lab_roi, ox=ox, oy=oy)
            reconstructed_holes.append(r_hole)

        n_seg = len(primary_segments)
        if n_seg > 0:
            c_cnt = sum(1 for s in primary_segments if s.status == "confirmed")
            p_cnt = sum(1 for s in primary_segments if s.status == "probable")
            u_cnt = n_seg - c_cnt - p_cnt
            confirmed_ratio = c_cnt / n_seg
            probable_ratio = p_cnt / n_seg
            uncertain_ratio = u_cnt / n_seg
            mean_conf = float(np.mean([s.confidence for s in primary_segments]))
            # Contar transiciones a bloques de segmentos inciertos (huecos)
            gap_count = sum(
                1 for i in range(n_seg)
                if primary_segments[i].status == "uncertain"
                and primary_segments[i - 1].status != "uncertain"
            )
        else:
            confirmed_ratio = probable_ratio = uncertain_ratio = mean_conf = 0.0
            gap_count = 0

        return TracedBoundary(
            outer_contour=primary_reconstructed if primary_reconstructed is not None else np.zeros((0, 1, 2), dtype=np.int32),
            all_outer_contours=all_outer,
            hole_contours=reconstructed_holes,
            segments=primary_segments,
            confirmed_ratio=round(confirmed_ratio, 4),
            probable_ratio=round(probable_ratio, 4),
            uncertain_ratio=round(uncertain_ratio, 4),
            mean_confidence=round(mean_conf, 4),
            gap_count=gap_count,
            is_lineart=evidence.is_lineart,
            roi_bbox=roi_bbox,
        )

    def _trace_single_contour(
        self,
        contour: np.ndarray,
        evidence: BoundaryEvidence,
        lab_roi: np.ndarray,
        *,
        ox: int,
        oy: int,
    ) -> tuple[np.ndarray, list[ContourSegment]]:
        rh, rw = lab_roi.shape[:2]
        pts_full = contour[:, 0, :].astype(np.float32)
        n_full = len(pts_full)
        if n_full < 8:
            shifted = contour.copy()
            shifted[:, 0, 0] += ox
            shifted[:, 0, 1] += oy
            return shifted, []

        step = max(1, int(np.ceil(n_full / float(self.max_contour_points))))
        p = pts_full[::step]
        m = len(p)

        # C. Dirección y continuidad + D. Curvatura
        k_win = 2 if m >= 12 else 1
        prev_p = np.roll(p, k_win, axis=0)
        next_p = np.roll(p, -k_win, axis=0)
        v_in = p - prev_p
        v_out = next_p - p
        in_len = np.maximum(np.linalg.norm(v_in, axis=1, keepdims=True), 1e-4)
        out_len = np.maximum(np.linalg.norm(v_out, axis=1, keepdims=True), 1e-4)
        u_in = v_in / in_len
        u_out = v_out / out_len

        tang = next_p - prev_p
        t_len = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-4)
        tang_u = tang / t_len
        # Normal apuntando hacia afuera (convención findContours CCW)
        normals = np.stack([tang_u[:, 1], -tang_u[:, 0]], axis=1)

        # Continuidad direccional = coseno entre vector entrante y saliente en [0..1]
        cos_turn = np.clip(np.sum(u_in * u_out, axis=1), -1.0, 1.0)
        dir_cont = (cos_turn + 1.0) * 0.5
        # Curvatura en radianes [0..pi]
        curv = np.arccos(cos_turn)

        offsets = np.arange(-self.search_radius, self.search_radius + 1, dtype=np.float32)
        snapped = p.copy()
        segments: list[ContourSegment] = []

        for i in range(m):
            cx, cy = float(p[i, 0]), float(p[i, 1])
            nx, ny = float(normals[i, 0]), float(normals[i, 1])

            best_score = -1.0
            best_x, best_y = cx, cy
            best_d = 0.0
            hit_positions: list[float] = []

            for d in offsets:
                sx = int(round(cx + nx * float(d)))
                sy = int(round(cy + ny * float(d)))
                if sx < 0 or sx >= rw or sy < 0 or sy >= rh:
                    continue
                strength = float(evidence.combined_strength[sy, sx])
                if strength >= 0.32 or evidence.lineart_mask[sy, sx]:
                    hit_positions.append(float(d))
                # Penalizar saltos lejanos para no brincar a líneas internas ni al fondo
                score = strength / (1.0 + 0.16 * abs(float(d)))
                if evidence.is_lineart and evidence.lineart_mask[sy, sx]:
                    score *= 1.35
                if score > best_score:
                    best_score = score
                    best_x, best_y = float(sx), float(sy)
                    best_d = float(d)

            ix = max(0, min(rw - 1, int(round(best_x))))
            iy = max(0, min(rh - 1, int(round(best_y))))

            # A. Cambio de color entre ambos lados del contorno
            in_x = max(0, min(rw - 1, int(round(best_x - nx * self.sample_offset))))
            in_y = max(0, min(rh - 1, int(round(best_y - ny * self.sample_offset))))
            out_x = max(0, min(rw - 1, int(round(best_x + nx * self.sample_offset))))
            out_y = max(0, min(rh - 1, int(round(best_y + ny * self.sample_offset))))
            lab_in = lab_roi[in_y, in_x]
            lab_out = lab_roi[out_y, out_x]
            color_diff = float(np.linalg.norm(lab_in - lab_out))
            # E. Contraste interior/exterior (luminancia)
            inout_contrast = abs(float(lab_in[0] - lab_out[0]))

            # B. Gradiente y alineación con la normal
            gx = float(evidence.grad_x[iy, ix])
            gy = float(evidence.grad_y[iy, ix])
            g_mag = float(evidence.grad_mag[iy, ix])
            g_align = abs(gx * nx + gy * ny) / max(g_mag, 1e-4)

            # F. Distancia a bordes paralelos / líneas internas cercanas
            other_hits = [abs(dp - best_d) for dp in hit_positions if abs(dp - best_d) >= 3.0]
            parallel_dist = float(min(other_hits)) if other_hits else float(self.search_radius + 1)

            la_hit = bool(evidence.lineart_mask[iy, ix])
            cont_score = float(evidence.edge_continuity[iy, ix])

            # Fase 4: puntuación de confianza combinada [0..1]
            c_norm = min(1.0, color_diff / 42.0)
            g_norm = min(1.0, g_mag / 55.0)
            con_norm = min(1.0, inout_contrast / 38.0)
            d_norm = float(dir_cont[i])
            dist_penalty = 0.0 if parallel_dist >= 5.0 else 0.08
            la_bonus = 0.14 if (evidence.is_lineart and la_hit) else 0.0

            confidence = float(
                np.clip(
                    0.26 * c_norm
                    + 0.22 * g_norm
                    + 0.14 * g_align
                    + 0.12 * con_norm
                    + 0.12 * d_norm
                    + 0.14 * cont_score
                    + la_bonus
                    - dist_penalty,
                    0.0,
                    1.0,
                )
            )

            if confidence >= self.confirmed_threshold:
                status: SegmentStatus = "confirmed"
                snapped[i] = (best_x, best_y)
            elif confidence >= self.probable_threshold:
                status = "probable"
                # Ajuste suave para no saltar a ruido
                snapped[i] = (0.65 * best_x + 0.35 * cx, 0.65 * best_y + 0.35 * cy)
            else:
                status = "uncertain"
                # No inventar bordes con baja evidencia: mantener posición original pendiente de interpolación
                snapped[i] = (cx, cy)

            segments.append(
                ContourSegment(
                    index=i,
                    point=(cx + ox, cy + oy),
                    normal=(nx, ny),
                    color_diff=round(color_diff, 2),
                    grad_mag=round(g_mag, 2),
                    grad_align=round(g_align, 3),
                    direction_continuity=round(d_norm, 3),
                    curvature=round(float(curv[i]), 3),
                    inout_contrast=round(inout_contrast, 2),
                    parallel_edge_dist=round(parallel_dist, 2),
                    lineart_hit=la_hit,
                    confidence=round(confidence, 3),
                    status=status,
                    snapped_point=(float(snapped[i, 0] + ox), float(snapped[i, 1] + oy)),
                )
            )

        # Fase 5: interpolación geométrica de huecos cortos inciertos + suavizado que preserva esquinas
        snapped = self._interpolate_short_gaps(snapped, segments, max_gap=6)
        snapped = self._corner_preserving_smooth(snapped, curv)

        snapped[:, 0] += ox
        snapped[:, 1] += oy
        recon = np.round(snapped).astype(np.int32).reshape(-1, 1, 2)
        return recon, segments

    def _interpolate_short_gaps(
        self,
        pts: np.ndarray,
        segments: list[ContourSegment],
        *,
        max_gap: int = 6,
    ) -> np.ndarray:
        """Interpola linealmente únicamente huecos cortos de segmentos inciertos entre dos anclajes válidos."""
        m = len(pts)
        if m < 6:
            return pts
        out = pts.copy()
        valid = [s.status != "uncertain" for s in segments]
        if all(valid) or not any(valid):
            return out

        visited = [False] * m
        for i in range(m):
            if valid[i] or visited[i]:
                continue
            # Expandir el bloque incierto circularmente
            start = i
            length = 0
            while length < m and not valid[(start + length) % m]:
                visited[(start + length) % m] = True
                length += 1
            if 0 < length <= max_gap:
                prev_idx = (start - 1) % m
                next_idx = (start + length) % m
                if valid[prev_idx] and valid[next_idx]:
                    p0 = out[prev_idx]
                    p1 = out[next_idx]
                    for k in range(1, length + 1):
                        t = k / float(length + 1)
                        out[(start + k - 1) % m] = (1.0 - t) * p0 + t * p1
        return out

    def _corner_preserving_smooth(self, pts: np.ndarray, curv: np.ndarray) -> np.ndarray:
        """Suavizado circular adaptativo que respeta esquinas y partes delgadas."""
        m = len(pts)
        if m < 6:
            return pts
        out = pts.copy()
        prev_p = np.roll(pts, 1, axis=0)
        next_p = np.roll(pts, -1, axis=0)
        for i in range(m):
            # Esquinas reales (curvatura > ~35°) casi no se suavizan
            alpha = 0.05 if curv[i] > 0.62 else 0.22
            out[i] = (1.0 - 2.0 * alpha) * pts[i] + alpha * prev_p[i] + alpha * next_p[i]
        return out
