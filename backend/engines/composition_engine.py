"""Motor de composición: aplica máscaras Alpha conservando colores, prioridad manual y limpieza por barrera de lineart."""
from pathlib import Path
import cv2
import numpy as np

from backend.utils.frame_utils import save_rgba_frame
from backend.utils.mask_utils import combine_masks


def _estimate_nearest_band_color(bgr: np.ndarray, mask_bool: np.ndarray, radius: int = 9) -> np.ndarray:
    """Estima el color local más cercano en una región mediante blur normalizado."""
    ksize = (radius * 2 + 1, radius * 2 + 1)
    w = mask_bool.astype(np.float32)
    f = bgr.astype(np.float32)
    num = cv2.boxFilter(f * w[:, :, None], cv2.CV_32F, ksize, normalize=False)
    den = cv2.boxFilter(w, cv2.CV_32F, ksize, normalize=False)
    safe_den = np.maximum(den[:, :, None], 1e-4)
    return num / safe_den


def detect_lineart_barrier(
    original_bgr: np.ndarray,
    *,
    min_lineart_grad: float = 36.0,
    close_kernel_size: int = 3,
) -> np.ndarray:
    """Detecta trazos de lineart (bordes oscuros/gradiente alto) como barrera binaria."""
    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)

    gx = cv2.Scharr(gray_f, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(gray_f, cv2.CV_32F, 0, 1) / 16.0
    grad_mag = cv2.magnitude(gx, gy)

    # Trazos oscuros locales (lineart típico de ilustración/animación)
    local_dark = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        8,
    ) > 0
    # El lineart real es oscuro en TODOS los canales (no un residuo rojo/azul brillante)
    max_ch = original_bgr.max(axis=2)
    is_dark = (gray < 145) & (max_ch < 165)
    stroke = (local_dark & is_dark) | (is_dark & (grad_mag >= min_lineart_grad))

    # Cerrar huequitos mínimos de 1–2 px en el trazo para que no se cuele la inundación
    if close_kernel_size >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
        stroke = cv2.morphologyEx(stroke.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    return stroke


def detect_structural_edges(
    original_bgr: np.ndarray,
    *,
    min_lineart_grad: float = 36.0,
    close_kernel_size: int = 3,
    include_colored_lineart: bool = True,
) -> np.ndarray:
    """Escáner dual: combina tinta oscura (detect_lineart_barrier) + bordes de color/contraste."""
    barrier = detect_lineart_barrier(
        original_bgr,
        min_lineart_grad=min_lineart_grad,
        close_kernel_size=close_kernel_size,
    )
    if not include_colored_lineart:
        return barrier

    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    canny_gray = cv2.Canny(blur, 55, 160) > 0

    # Soporta colored lineart (marrón claro, azul pastel, trazos saturados)
    hsv = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2HSV)
    sat_blur = cv2.GaussianBlur(hsv[:, :, 1], (3, 3), 0)
    canny_sat = cv2.Canny(sat_blur, 60, 170) > 0

    combined = barrier | canny_gray | canny_sat
    if close_kernel_size >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
        combined = cv2.morphologyEx(combined.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    return combined


def _frame_border_mask(h: int, w: int, thickness: int = 2) -> np.ndarray:
    """Devuelve una máscara booleana anclada al marco exterior del fotograma."""
    t = max(1, min(thickness, min(h, w) // 2 if min(h, w) >= 2 else 1))
    border = np.zeros((h, w), dtype=bool)
    border[:t, :] = True
    border[-t:, :] = True
    border[:, :t] = True
    border[:, -t:] = True
    return border


def clean_lineart_and_decontaminate(
    original_bgr: np.ndarray,
    alpha_u8: np.ndarray,
    *,
    band_radius: int = 6,
    edge_bg_margin: float = 1.08,
    min_lineart_grad: float = 36.0,
    use_barrier_flood: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Limpia residuos/halos fuera del lineart fotograma a fotograma sin comerse el trazo.

    1. Detecta la barrera real de lineart en el fotograma actual.
    2. Inunda desde el fondo exterior transparente: todo residuo alcanzable dentro de
       la banda de borde sin cruzar el lineart (de cualquier color u opacidad) pasa a alpha = 0.
    3. Elimina píxeles semitransparentes exteriores que coinciden con el color del fondo.
    4. Descontamina el color RGB de los bordes semitransparentes restantes hacia el objeto.
    """
    h, w = original_bgr.shape[:2]
    cleaned_bgr = original_bgr.copy()
    cleaned_alpha = alpha_u8.copy()

    solid_fg = cleaned_alpha >= 245
    pure_bg = cleaned_alpha <= 10
    if not np.any(solid_fg) or not np.any(pure_bg):
        cleaned_bgr[cleaned_alpha == 0] = 0
        return cleaned_bgr, cleaned_alpha

    # Banda estrecha de transición alrededor del contorno (nunca toca el interior sólido profundo)
    k_band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_radius * 2 + 1, band_radius * 2 + 1))
    dilated_fg = cv2.dilate(solid_fg.astype(np.uint8), k_band) > 0
    eroded_fg = cv2.erode(solid_fg.astype(np.uint8), k_band) > 0
    border_band = (dilated_fg & ~eroded_fg) | ((cleaned_alpha > 10) & (cleaned_alpha < 245))
    if not np.any(border_band):
        cleaned_bgr[cleaned_alpha == 0] = 0
        return cleaned_bgr, cleaned_alpha

    # Barrera de lineart del fotograma actual (incluye apoyo para colored lineart)
    lineart_barrier = detect_structural_edges(
        original_bgr,
        min_lineart_grad=min_lineart_grad,
        close_kernel_size=3,
        include_colored_lineart=True,
    )

    # 1. Inundación desde el fondo exterior frenada por el lineart y el interior protegido
    if use_barrier_flood:
        # El interior profundo nunca puede ser inundado aunque falte trazo en algún lado
        barrier = lineart_barrier | eroded_fg
        floodable = (~barrier).astype(np.uint8)
        num_cc, labels = cv2.connectedComponents(floodable, connectivity=4)
        if num_cc > 1:
            # Semillas ancladas al marco exterior + fondo garantizado fuera de la banda
            frame_bg = _frame_border_mask(h, w, thickness=2) & pure_bg
            outer_seeds = frame_bg | (pure_bg & (~dilated_fg))
            if np.any(outer_seeds):
                ext_labels = np.unique(labels[outer_seeds])
                ext_labels = ext_labels[ext_labels > 0]
                if ext_labels.size > 0:
                    ext_reachable = np.isin(labels, ext_labels)
                    # Todo píxel de la banda exterior alcanzable sin cruzar el lineart -> alpha = 0
                    outside_residue = ext_reachable & border_band & (~lineart_barrier)
                    cleaned_alpha[outside_residue] = 0

    # 2. Estimación local de color para limpiar halos residuales pegados al trazo
    fg_est = _estimate_nearest_band_color(original_bgr, solid_fg, radius=max(5, band_radius + 2))
    bg_est = _estimate_nearest_band_color(original_bgr, pure_bg, radius=max(5, band_radius + 2))

    px = original_bgr.astype(np.float32)
    dist_fg = np.linalg.norm(px - fg_est, axis=2)
    dist_bg = np.linalg.norm(px - bg_est, axis=2)

    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_gray = 0.114 * bg_est[:, :, 0] + 0.587 * bg_est[:, :, 1] + 0.299 * bg_est[:, :, 2]
    is_dark_stroke = (gray < bg_gray - 28.0) & (gray < 145.0)
    is_lineart = lineart_barrier | is_dark_stroke

    semi_or_outer = border_band & (cleaned_alpha > 0) & (cleaned_alpha < 235)
    looks_like_bg = (dist_bg * edge_bg_margin) < dist_fg
    drop_bg_specks = semi_or_outer & looks_like_bg & (~is_lineart)
    cleaned_alpha[drop_bg_specks] = 0

    # 3. Eliminar islas/residuos desconectados muy pequeños fuera del objeto principal
    if np.any(cleaned_alpha > 0):
        non_zero = (cleaned_alpha > 0).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(non_zero, connectivity=8)
        if num_labels > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_area = int(areas.max()) if areas.size else 0
            min_keep = max(12, int(0.0005 * h * w))
            if max_area >= min_keep:
                for label_idx in range(1, num_labels):
                    if int(stats[label_idx, cv2.CC_STAT_AREA]) < min_keep:
                        cleaned_alpha[labels == label_idx] = 0

    # 4. Descontaminación de color en píxeles de borde que sobreviven con alfa parcial
    surviving_edge = border_band & (cleaned_alpha > 0) & (cleaned_alpha < 245) & (~is_dark_stroke)
    if np.any(surviving_edge):
        a = (cleaned_alpha[surviving_edge].astype(np.float32) / 255.0)[:, None]
        blend = np.clip(1.0 - a, 0.0, 0.85)
        decontam = px[surviving_edge] * (1.0 - blend) + fg_est[surviving_edge] * blend
        cleaned_bgr[surviving_edge] = np.clip(decontam, 0, 255).astype(np.uint8)

    # 5. Limpiar completamente RGB donde alpha == 0
    cleaned_bgr[cleaned_alpha == 0] = 0
    return cleaned_bgr, cleaned_alpha


def _snap_single_contour(
    contour: np.ndarray,
    barrier: np.ndarray,
    grad_mag: np.ndarray,
    *,
    search_radius: int = 12,
) -> np.ndarray:
    """Ajusta cada punto del contorno a lo largo de su normal hacia el lineart más cercano."""
    pts = contour[:, 0, :].astype(np.float32)
    n = len(pts)
    if n < 8:
        return contour

    h, w = barrier.shape[:2]
    step = 2 if n > 240 else 1
    p = pts[::step]
    m = len(p)

    prev_p = np.roll(p, 2, axis=0)
    next_p = np.roll(p, -2, axis=0)
    tang = next_p - prev_p
    t_len = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-4)
    tang = tang / t_len
    normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

    snapped = p.copy()
    offsets = np.arange(-search_radius, search_radius + 1, dtype=np.float32)

    for i in range(m):
        cx, cy = p[i]
        nx, ny = normal[i]
        best_score = -1.0
        best_pt = (cx, cy)

        for d in offsets:
            sx = int(round(cx + nx * d))
            sy = int(round(cy + ny * d))
            if sx < 0 or sx >= w or sy < 0 or sy >= h:
                continue
            if not barrier[sy, sx]:
                continue
            score = (grad_mag[sy, sx] + 20.0) / (1.0 + 0.35 * abs(float(d)))
            if score > best_score:
                best_score = score
                best_pt = (float(sx), float(sy))

        if best_score > 0:
            snapped[i] = best_pt

    # Suavizado circular ligero para evitar picos si un punto no encontró trazo
    snapped = (
        0.2 * np.roll(snapped, -1, axis=0)
        + 0.6 * snapped
        + 0.2 * np.roll(snapped, 1, axis=0)
    )
    return np.round(snapped).astype(np.int32).reshape(-1, 1, 2)


def snap_contour_to_lineart(
    original_bgr: np.ndarray,
    mask_u8: np.ndarray,
    *,
    search_radius: int = 12,
    min_lineart_grad: float = 34.0,
    fill_interior: bool = False,
) -> np.ndarray:
    """Ajusta el contorno exterior (y huecos internos) al lineart real más cercano,
    ignorando todos los linearts que están fuera del objeto seleccionado.
    """
    h, w = original_bgr.shape[:2]
    m = mask_u8
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    binary = (m > 127).astype(np.uint8) * 255
    if not np.any(binary):
        return binary

    gray_f = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Scharr(gray_f, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(gray_f, cv2.CV_32F, 0, 1) / 16.0
    grad_mag = cv2.magnitude(gx, gy)

    barrier = detect_structural_edges(
        original_bgr,
        min_lineart_grad=min_lineart_grad,
        close_kernel_size=3,
        include_colored_lineart=True,
    )
    if not np.any(barrier):
        return binary

    mode = cv2.RETR_EXTERNAL if fill_interior else cv2.RETR_CCOMP
    contours, hierarchy = cv2.findContours(binary, mode, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return binary

    out = np.zeros((h, w), dtype=np.uint8)
    for i, cnt in enumerate(contours):
        if hierarchy[0][i][3] != -1 or cv2.contourArea(cnt) < 16:
            continue
        sc = _snap_single_contour(cnt, barrier, grad_mag, search_radius=search_radius)
        cv2.drawContours(out, [sc], -1, 255, thickness=cv2.FILLED)

    if not fill_interior:
        for i, cnt in enumerate(contours):
            if hierarchy[0][i][3] == -1 or cv2.contourArea(cnt) < 16:
                continue
            sc = _snap_single_contour(cnt, barrier, grad_mag, search_radius=search_radius)
            cv2.drawContours(out, [sc], -1, 0, thickness=cv2.FILLED)

    return out


def is_lineart_style(original_bgr: np.ndarray) -> bool:
    """Pre-escáner rápido: True si el fotograma es dibujo/anime con lineart real,
    False si es un video o foto de cámara real.
    """
    h, w = original_bgr.shape[:2]
    scale = min(1.0, 256.0 / max(h, w, 1))
    small = (
        cv2.resize(
            original_bgr,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else original_bgr
    )

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    flat_ratio = float(np.mean(grad < 18.0))
    quant = (small // 16).astype(np.int32)
    packed = (quant[:, :, 0] << 8) + (quant[:, :, 1] << 4) + quant[:, :, 2]
    color_diversity = int(np.unique(packed).size) / float(max(packed.size, 1))

    return (flat_ratio >= 0.72) and (color_diversity <= 0.045)


def resolve_style_mode(original_bgr: np.ndarray, mode: str = "auto") -> str:
    """Resuelve 'auto' a 'lineart' o 'photo' sin alterar modos explícitos."""
    normalized = (mode or "auto").strip().lower()
    if normalized in ("lineart", "photo"):
        return normalized
    return "lineart" if is_lineart_style(original_bgr) else "photo"


def snap_mask_to_lineart(
    original_bgr: np.ndarray,
    mask_u8: np.ndarray,
    *,
    positive_points: list[tuple[int, int]] | None = None,
    band_radius: int = 14,
    min_lineart_grad: float = 32.0,
    close_kernel_size: int = 5,
    max_trim_ratio: float = 0.92,
    mode: str = "auto",
    include_colored_lineart: bool = True,
) -> np.ndarray:
    """Ajusta una máscara binaria (0..255) al límite exacto del lineart en este fotograma."""
    h, w = original_bgr.shape[:2]
    m = mask_u8
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    out = (m > 127).astype(np.uint8) * 255
    fg_count = int(np.count_nonzero(out))
    if fg_count == 0 or fg_count == h * w:
        return out

    # En videos reales no forzar corte de lineart (evita agujeros en ropa oscura/sombras)
    if resolve_style_mode(original_bgr, mode) != "lineart":
        return out

    pure_bg = out == 0
    frame_border = _frame_border_mask(h, w, thickness=2)
    outer_anchor_bg = pure_bg & frame_border
    seed_bg = outer_anchor_bg if np.any(outer_anchor_bg) else pure_bg
    last_barrier = None

    # Reintenta con un cierre apenas mayor si un micro-corte en el trazo deja pasar al clic
    for ksize in (close_kernel_size, max(close_kernel_size + 2, 7)):
        lineart_barrier = detect_structural_edges(
            original_bgr,
            min_lineart_grad=min_lineart_grad,
            close_kernel_size=ksize,
            include_colored_lineart=include_colored_lineart,
        )
        last_barrier = lineart_barrier
        floodable = (~lineart_barrier).astype(np.uint8)
        num_cc, labels = cv2.connectedComponents(floodable, connectivity=4)

        if num_cc > 1:
            ext_labels = np.unique(labels[seed_bg])
            ext_labels = ext_labels[ext_labels > 0]
            if ext_labels.size > 0:
                leaked_to_click = False
                if positive_points:
                    for px, py in positive_points:
                        ix = max(0, min(w - 1, int(px)))
                        iy = max(0, min(h - 1, int(py)))
                        lbl = int(labels[iy, ix])
                        if lbl > 0 and lbl in ext_labels:
                            leaked_to_click = True
                            break

                ext_reachable = np.isin(labels, ext_labels)
                candidate_trim = ext_reachable & (out > 0) & (~lineart_barrier)
                trim_ratio = int(np.count_nonzero(candidate_trim)) / max(fg_count, 1)

                if not leaked_to_click and trim_ratio <= max_trim_ratio:
                    out[candidate_trim] = 0
                    return snap_contour_to_lineart(original_bgr, out, search_radius=12)

    # Fallback seguro si el lineart tiene un hueco abierto o un trazo no cerrado
    solid_fg = out >= 245
    k_band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_radius * 2 + 1, band_radius * 2 + 1))
    dilated_fg = cv2.dilate(solid_fg.astype(np.uint8), k_band) > 0
    eroded_fg = cv2.erode(solid_fg.astype(np.uint8), k_band) > 0
    border_band = dilated_fg & ~eroded_fg
    if not np.any(border_band):
        return snap_contour_to_lineart(original_bgr, out, search_radius=12)

    lineart_barrier = last_barrier if last_barrier is not None else detect_structural_edges(
        original_bgr,
        min_lineart_grad=min_lineart_grad,
        close_kernel_size=close_kernel_size,
        include_colored_lineart=include_colored_lineart,
    )
    barrier = lineart_barrier | eroded_fg
    floodable = (~barrier).astype(np.uint8)
    num_cc, labels = cv2.connectedComponents(floodable, connectivity=4)
    if num_cc > 1:
        outer_seeds = frame_border | (pure_bg & (~dilated_fg))
        if np.any(outer_seeds):
            ext_labels = np.unique(labels[outer_seeds])
            ext_labels = ext_labels[ext_labels > 0]
            if ext_labels.size > 0:
                ext_reachable = np.isin(labels, ext_labels)
                outside = ext_reachable & border_band & (~lineart_barrier)
                out[outside] = 0
    return snap_contour_to_lineart(original_bgr, out, search_radius=12)


class CompositionEngine:
    """Fórmula conceptual: Imagen de salida = Imagen original x Máscara Alpha."""

    def compose_frame(
        self,
        original_bgr: np.ndarray,
        alpha_mask: np.ndarray,
        *,
        depth_map: np.ndarray | None = None,
        depth_threshold: float | None = None,
        manual_priority_mask: np.ndarray | None = None,
        lineart_clean: bool = True,
        style_mode: str = "auto",
        prev_alpha: np.ndarray | None = None,
        temporal_blend: float = 0.35,
        scene_cut: bool = False,
    ) -> np.ndarray:
        """Devuelve una imagen BGRA (con transparencia real) sin alterar colores del objeto."""
        h, w = original_bgr.shape[:2]
        alpha = alpha_mask.astype(np.float32)
        if alpha.shape[:2] != (h, w):
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha = np.clip(alpha / 255.0, 0.0, 1.0)

        # Profundidad como apoyo secundario (nunca elimina selección manual)
        if depth_map is not None and depth_threshold is not None:
            d = depth_map.astype(np.float32)
            if d.shape[:2] != (h, w):
                d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
            depth_keep = (d <= float(depth_threshold)).astype(np.float32)
            alpha = alpha * np.maximum(0.25, depth_keep)

        if manual_priority_mask is not None:
            m = manual_priority_mask.astype(np.float32)
            if m.shape[:2] != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            alpha = np.maximum(alpha, np.clip(m / 255.0, 0.0, 1.0))

        alpha_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        out_bgr = original_bgr

        resolved_mode = resolve_style_mode(original_bgr, style_mode)
        if lineart_clean and resolved_mode == "lineart":
            out_bgr, alpha_u8 = clean_lineart_and_decontaminate(original_bgr, alpha_u8)
            # Re-aplicar prioridad manual absoluta si existe
            if manual_priority_mask is not None:
                m = manual_priority_mask.astype(np.uint8)
                if m.shape[:2] != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                keep = m > 127
                alpha_u8[keep] = np.maximum(alpha_u8[keep], m[keep])
                out_bgr[keep] = original_bgr[keep]

        # Estabilización temporal opcional para video (evita boiling en bordes)
        if prev_alpha is not None and not scene_cut and temporal_blend > 0.0:
            prev_u8 = prev_alpha
            if prev_u8.shape[:2] != (h, w):
                prev_u8 = cv2.resize(prev_u8, (w, h), interpolation=cv2.INTER_LINEAR)
            blend = float(np.clip(temporal_blend, 0.0, 0.85))
            alpha_u8 = np.clip(
                alpha_u8.astype(np.float32) * (1.0 - blend)
                + prev_u8.astype(np.float32) * blend,
                0,
                255,
            ).astype(np.uint8)

        bgra = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = alpha_u8
        bgra[alpha_u8 == 0, :3] = 0
        return bgra

    def compose_and_save(
        self,
        original_bgr: np.ndarray,
        object_masks: list[np.ndarray],
        output_path: Path,
        *,
        manual_priority_masks: list[np.ndarray] | None = None,
        lineart_clean: bool = True,
        style_mode: str = "auto",
        prev_alpha: np.ndarray | None = None,
        temporal_blend: float = 0.35,
        scene_cut: bool = False,
    ) -> Path:
        h, w = original_bgr.shape[:2]
        combined = combine_masks(object_masks, (h, w))
        priority = combine_masks(manual_priority_masks or [], (h, w)) if manual_priority_masks else None
        composed = self.compose_frame(
            original_bgr,
            combined,
            manual_priority_mask=priority,
            lineart_clean=lineart_clean,
            style_mode=style_mode,
            prev_alpha=prev_alpha,
            temporal_blend=temporal_blend,
            scene_cut=scene_cut,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), composed)
        return output_path
