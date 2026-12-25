from __future__ import annotations

import time
import unittest
import cv2
import numpy as np

from backend.engines.boundary_tracer import (
    BoundaryTracer,
    compute_boundary_evidence,
    is_lineart_style,
)
from backend.engines.contour_cache import ContourCache, compute_roi_bbox
from backend.engines.contour_refinement_engine import ContourRefinementEngine
from backend.engines.instance_separator import InstanceSeparator
from backend.engines.selection_engine import GrabCutSelectionEngine
from backend.engines.spatial_barrier import AllowedRegion, SpatialBarrierBuilder


def _metrics(pred_u8: np.ndarray, gt_u8: np.ndarray) -> dict[str, float]:
    pred = pred_u8 > 127
    gt = gt_u8 > 127
    inter = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    iou = inter / union if union > 0 else 1.0
    overflow = int(np.logical_and(pred, ~gt).sum())
    false_neg = int(np.logical_and(~pred, gt).sum())
    return {
        "iou": iou,
        "overflow_px": overflow,
        "false_neg_px": false_neg,
    }


def _dilate_with_leak(gt_u8: np.ndarray, k: int = 5, leak_rect: tuple[int, int, int, int] | None = None) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    coarse = cv2.dilate(gt_u8, kernel, iterations=1)
    if leak_rect is not None:
        x1, y1, x2, y2 = leak_rect
        coarse[y1:y2, x1:x2] = 255
    return coarse


def _add_noise(img: np.ndarray, sigma: float = 8.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


class TestContourPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.h, self.w = 240, 320
        self.engine = ContourRefinementEngine()
        self.results_table: list[dict] = []

    def _record(
        self,
        name: str,
        coarse: np.ndarray,
        refined: np.ndarray,
        gt: np.ndarray,
        elapsed_ms: float,
        extra: str = "",
    ) -> tuple[dict[str, float], dict[str, float]]:
        base = _metrics(coarse, gt)
        ref = _metrics(refined, gt)
        print(
            f"[METRIC] {name:30s} | base IoU={base['iou']:.3f} ovf={base['overflow_px']:4d} fn={base['false_neg_px']:4d} "
            f"-> ref IoU={ref['iou']:.3f} ovf={ref['overflow_px']:4d} fn={ref['false_neg_px']:4d} "
            f"| {elapsed_ms:6.1f} ms {extra}"
        )
        return base, ref

    # 1. Black lineart drawing with interior detail lines
    def test_01_black_lineart_with_interior_lines(self) -> None:
        frame = np.full((self.h, self.w, 3), (245, 245, 245), dtype=np.uint8)
        gt = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.ellipse(gt, (160, 120), (55, 70), 0, 0, 360, 255, -1)
        # Flat fill + dark outer lineart
        frame[gt > 0] = (90, 180, 240)
        cv2.ellipse(frame, (160, 120), (55, 70), 0, 0, 360, (15, 15, 15), 3)
        # Interior decorative lines (must NOT become outer barrier)
        cv2.line(frame, (125, 110), (195, 110), (15, 15, 15), 2)
        cv2.circle(frame, (145, 95), 6, (15, 15, 15), 2)
        cv2.circle(frame, (175, 95), 6, (15, 15, 15), 2)
        cv2.ellipse(frame, (160, 138), (20, 12), 0, 10, 170, (15, 15, 15), 2)

        self.assertTrue(is_lineart_style(frame), "Expected flat cartoon frame to be classified as lineart")

        coarse = _dilate_with_leak(gt, k=9)
        t0 = time.perf_counter()
        res = self.engine.refine(frame, coarse, positive_points=[(160, 120)])
        dt = (time.perf_counter() - t0) * 1000.0

        base, ref = self._record("01_black_lineart", coarse, res.mask, gt, dt, f"conf={res.boundary.mean_confidence:.2f}")
        self.assertTrue(res.is_lineart)
        self.assertGreaterEqual(ref["iou"], 0.85)
        self.assertLessEqual(ref["overflow_px"], base["overflow_px"])
        self.assertGreater(res.boundary.mean_confidence, 0.3)

    # 2. Colored lineart drawing
    def test_02_colored_lineart(self) -> None:
        frame = np.full((self.h, self.w, 3), (238, 245, 250), dtype=np.uint8)
        gt = np.zeros((self.h, self.w), dtype=np.uint8)
        pts = np.array([[120, 60], [200, 60], [220, 170], [160, 200], [100, 170]], np.int32)
        cv2.fillPoly(gt, [pts], 255)
        frame[gt > 0] = (180, 120, 235)
        # Colored purple/indigo lineart border
        cv2.polylines(frame, [pts], True, (110, 35, 140), 3)
        cv2.line(frame, (125, 125), (195, 125), (110, 35, 140), 2)

        coarse = _dilate_with_leak(gt, k=7)
        t0 = time.perf_counter()
        res = self.engine.refine(frame, coarse, positive_points=[(160, 130)])
        dt = (time.perf_counter() - t0) * 1000.0

        base, ref = self._record("02_colored_lineart", coarse, res.mask, gt, dt, f"conf={res.boundary.mean_confidence:.2f}")
        self.assertGreaterEqual(ref["iou"], 0.85)
        self.assertLessEqual(ref["overflow_px"], base["overflow_px"])

    # 3. Photo-like person (textured noisy background + smooth shaded subject)
    def test_03_photo_person(self) -> None:
        frame = np.full((self.h, self.w, 3), (85, 115, 70), dtype=np.uint8)
        # Textured park-like stripes + noise
        for x in range(0, self.w, 16):
            cv2.rectangle(frame, (x, 0), (x + 8, self.h), (70, 100, 60), -1)
        frame = _add_noise(frame, sigma=16.0, seed=101)

        gt = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.circle(gt, (160, 68), 22, 255, -1)  # head
        cv2.rectangle(gt, (132, 92), (188, 175), 255, -1)  # torso
        cv2.rectangle(gt, (136, 175), (154, 222), 255, -1)  # left leg
        cv2.rectangle(gt, (166, 175), (184, 222), 255, -1)  # right leg

        person_layer = np.zeros_like(frame)
        cv2.circle(person_layer, (160, 68), 22, (165, 190, 225), -1)
        cv2.rectangle(person_layer, (132, 92), (188, 175), (190, 60, 55), -1)
        cv2.rectangle(person_layer, (136, 175), (154, 222), (45, 55, 80), -1)
        cv2.rectangle(person_layer, (166, 175), (184, 222), (45, 55, 80), -1)
        person_layer = _add_noise(person_layer, sigma=5.0, seed=102)
        frame[gt > 0] = person_layer[gt > 0]

        self.assertFalse(is_lineart_style(frame), "Noisy photo frame must NOT be flagged as lineart")

        coarse = _dilate_with_leak(gt, k=7)
        t0 = time.perf_counter()
        res = self.engine.refine(frame, coarse, positive_points=[(160, 120)])
        dt = (time.perf_counter() - t0) * 1000.0

        base, ref = self._record("03_photo_person", coarse, res.mask, gt, dt, f"lineart={res.is_lineart}")
        self.assertFalse(res.is_lineart)
        self.assertGreaterEqual(ref["iou"], 0.80)

    # 4. Person next to nearby object (neighbor protection)
    def test_04_person_next_to_object(self) -> None:
        frame = np.full((self.h, self.w, 3), (220, 225, 230), dtype=np.uint8)
        gt = np.zeros((self.h, self.w), dtype=np.uint8)
        neighbor = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.rectangle(gt, (80, 60), (145, 190), 255, -1)
        cv2.rectangle(neighbor, (165, 90), (230, 190), 255, -1)

        frame[gt > 0] = (50, 120, 210)
        frame[neighbor > 0] = (60, 180, 80)

        # Coarse mask mistakenly includes the neighbor object too
        coarse = cv2.bitwise_or(gt, neighbor)
        t0 = time.perf_counter()
        res = self.engine.refine(frame, coarse, positive_points=[(110, 120)])
        dt = (time.perf_counter() - t0) * 1000.0

        overflow_neighbor = int(np.logical_and(res.mask > 127, neighbor > 127).sum())
        self._record("04_person_plus_neighbor", coarse, res.mask, gt, dt, f"nbr_ovf={overflow_neighbor}")
        self.assertEqual(overflow_neighbor, 0, "Selected person must NOT overflow into nearby neighbor object")
        self.assertGreaterEqual(_metrics(res.mask, gt)["iou"], 0.88)

    # 5. Two touching objects separated via Watershed / distance transform
    def test_05_two_touching_objects_watershed(self) -> None:
        frame = np.full((self.h, self.w, 3), (235, 235, 235), dtype=np.uint8)
        gt_a = np.zeros((self.h, self.w), dtype=np.uint8)
        gt_b = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.circle(gt_a, (120, 120), 48, 255, -1)
        cv2.circle(gt_b, (206, 120), 48, 255, -1)  # slight contact/overlap
        frame[gt_a > 0] = (40, 80, 215)
        frame[gt_b > 0] = (210, 110, 40)

        coarse = cv2.bitwise_or(gt_a, gt_b)
        sep = InstanceSeparator().separate(
            frame,
            coarse,
            positive_points=[(105, 120)],
            negative_points=[(220, 120)],
            use_watershed_for_touching=True,
        )
        self.assertGreaterEqual(len(sep.instances), 2, "Touching objects should split into >= 2 instances")
        self.assertIsNotNone(sep.selected_mask)

        t0 = time.perf_counter()
        res = self.engine.refine(
            frame,
            coarse,
            positive_points=[(105, 120)],
            negative_points=[(220, 120)],
        )
        dt = (time.perf_counter() - t0) * 1000.0
        nbr_ovf = int(np.logical_and(res.mask > 127, np.logical_and(gt_b > 127, gt_a == 0)).sum())
        self._record("05_touching_watershed", coarse, res.mask, gt_a, dt, f"method={sep.method_used} nbr_ovf={nbr_ovf}")
        self.assertGreaterEqual(_metrics(res.mask, gt_a)["iou"], 0.78)
        self.assertLess(nbr_ovf, 150)

    # 6. Similar foreground / background color
    def test_06_similar_fg_bg_color(self) -> None:
        frame = np.full((self.h, self.w, 3), (128, 132, 130), dtype=np.uint8)
        gt = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.ellipse(gt, (160, 120), (50, 62), 0, 0, 360, 255, -1)
        # Subtle difference (+14 luminance)
        frame[gt > 0] = (140, 146, 144)

        coarse = _dilate_with_leak(gt, k=7)
        t0 = time.perf_counter()
        res = self.engine.refine(frame, coarse, positive_points=[(160, 120)])
        dt = (time.perf_counter() - t0) * 1000.0

        base, ref = self._record("06_similar_fg_bg_color", coarse, res.mask, gt, dt, f"conf={res.boundary.mean_confidence:.2f}")
        self.assertGreaterEqual(ref["iou"], 0.80)
        self.assertLessEqual(ref["overflow_px"], base["overflow_px"])

    # 7. Hair / clothes / thin limbs
    def test_07_thin_limbs_and_hair_spikes(self) -> None:
        frame = np.full((self.h, self.w, 3), (240, 240, 240), dtype=np.uint8)
        gt = np.zeros((self.h, self.w), dtype=np.uint8)
        # Body + thin outstretched arms + thin hair spikes
        cv2.ellipse(gt, (160, 130), (34, 52), 0, 0, 360, 255, -1)
        cv2.line(gt, (126, 115), (78, 95), 255, 8)   # left arm
        cv2.line(gt, (194, 115), (242, 95), 255, 8)  # right arm
        cv2.line(gt, (160, 78), (150, 46), 255, 5)   # hair spike 1
        cv2.line(gt, (166, 78), (178, 48), 255, 5)   # hair spike 2
        frame[gt > 0] = (45, 70, 160)

        coarse = _dilate_with_leak(gt, k=5)
        t0 = time.perf_counter()
        res = self.engine.refine(frame, coarse, positive_points=[(160, 130)])
        dt = (time.perf_counter() - t0) * 1000.0

        _, ref = self._record("07_thin_limbs_hair", coarse, res.mask, gt, dt)
        # Ensure thin limbs aren't aggressively erased
        self.assertGreaterEqual(ref["iou"], 0.72)
        self.assertLess(ref["false_neg_px"], int((gt > 0).sum() * 0.25))

    # 8. Object with cast shadow
    def test_08_object_with_shadow(self) -> None:
        frame = np.full((self.h, self.w, 3), (210, 210, 210), dtype=np.uint8)
        gt = np.zeros((self.h, self.w), dtype=np.uint8)
        shadow = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.ellipse(shadow, (185, 175), (65, 22), 0, 0, 360, 255, -1)
        frame[shadow > 0] = (155, 155, 155)
        cv2.rectangle(gt, (118, 68), (192, 174), 255, -1)
        frame[gt > 0] = (40, 140, 225)

        coarse = _dilate_with_leak(gt, k=7)
        t0 = time.perf_counter()
        res = self.engine.refine(frame, coarse, positive_points=[(155, 120)])
        dt = (time.perf_counter() - t0) * 1000.0

        base, ref = self._record("08_object_with_shadow", coarse, res.mask, gt, dt)
        self.assertGreaterEqual(ref["iou"], 0.85)
        self.assertLessEqual(ref["overflow_px"], base["overflow_px"])

    # 9. Fast motion video sequence + temporal matching
    def test_09_fast_motion_temporal_stability(self) -> None:
        sep = InstanceSeparator()
        prev_insts = []
        ious: list[float] = []
        matches = 0
        t0 = time.perf_counter()
        for f_idx in range(5):
            cx = 75 + f_idx * 42  # rapid horizontal jump
            cy = 120 + (f_idx % 2) * 8
            frame = np.full((self.h, self.w, 3), (225, 230, 235), dtype=np.uint8)
            gt = np.zeros((self.h, self.w), dtype=np.uint8)
            cv2.circle(gt, (cx, cy), 34, 255, -1)
            frame[gt > 0] = (35, 95, 200)
            coarse = _dilate_with_leak(gt, k=5)

            res = self.engine.refine(
                frame,
                coarse,
                positive_points=[(cx, cy)],
                cache_key="fast_motion_test",
                frame_index=f_idx,
                object_id="ball",
            )
            ious.append(_metrics(res.mask, gt)["iou"])
            if prev_insts:
                # For matching across small displacement check
                mapping = sep.match_instances_across_frames(prev_insts, res.separation.instances, min_iou=0.05)
                if mapping:
                    matches += 1
            prev_insts = res.separation.instances
        dt = (time.perf_counter() - t0) * 1000.0
        std_iou = float(np.std(ious))
        print(
            f"[METRIC] {'09_fast_motion_5frames':30s} | mean IoU={np.mean(ious):.3f} std={std_iou:.4f} "
            f"temporal_matches={matches}/4 | {dt:6.1f} ms"
        )
        self.assertGreaterEqual(float(np.mean(ious)), 0.85)
        self.assertLess(std_iou, 0.05)

    # 10. Occlusion & shape change across frames
    def test_10_occlusion_and_shape_change(self) -> None:
        frame1 = np.full((self.h, self.w, 3), (235, 235, 235), dtype=np.uint8)
        gt1 = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.ellipse(gt1, (160, 120), (45, 65), 0, 0, 360, 255, -1)
        frame1[gt1 > 0] = (70, 130, 220)

        # Frame 2: occluded by vertical bar + deformed shape
        frame2 = np.full((self.h, self.w, 3), (235, 235, 235), dtype=np.uint8)
        gt2 = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.ellipse(gt2, (160, 120), (62, 48), 15, 0, 360, 255, -1)
        occluder = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.rectangle(occluder, (148, 30), (174, 210), 255, -1)
        gt2_vis = cv2.bitwise_and(gt2, cv2.bitwise_not(occluder))
        frame2[gt2_vis > 0] = (70, 130, 220)
        frame2[occluder > 0] = (45, 45, 50)

        t0 = time.perf_counter()
        r1 = self.engine.refine(frame1, _dilate_with_leak(gt1, 5), positive_points=[(160, 120)])
        # Single click on an occluded split object isolates the clicked visible half;
        # clicking both visible halves recovers the full deformed object without including the occluder.
        r2_half = self.engine.refine(frame2, _dilate_with_leak(gt2_vis, 5), positive_points=[(125, 120)])
        r2 = self.engine.refine(frame2, _dilate_with_leak(gt2_vis, 5), positive_points=[(125, 120), (195, 120)])
        dt = (time.perf_counter() - t0) * 1000.0

        iou1 = _metrics(r1.mask, gt1)["iou"]
        iou2_half = _metrics(r2_half.mask, gt2_vis)["iou"]
        iou2 = _metrics(r2.mask, gt2_vis)["iou"]
        print(f"[METRIC] {'10_occlusion_shape_change':30s} | f1 IoU={iou1:.3f} f2(1pt)={iou2_half:.3f} f2(2pts)={iou2:.3f} | {dt:6.1f} ms")
        self.assertGreaterEqual(iou1, 0.85)
        self.assertGreaterEqual(iou2, 0.80)

    # Extra unit tests: AllowedRegion strict barrier, manual priority, GrabCut integration, ContourCache
    def test_11_allowed_region_strict_barrier_and_manual_priority(self) -> None:
        h, w = 120, 160
        frame = np.full((h, w, 3), (230, 230, 230), dtype=np.uint8)
        gt = np.zeros((h, w), dtype=np.uint8)
        neighbor = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(gt, (30, 30), (80, 90), 255, -1)
        cv2.rectangle(neighbor, (95, 30), (140, 90), 255, -1)
        frame[gt > 0] = (30, 90, 220)
        frame[neighbor > 0] = (30, 190, 80)

        boundary = BoundaryTracer().trace_and_reconstruct(frame, gt)
        manual_keep = np.zeros((h, w), dtype=np.uint8)
        manual_keep[10:15, 10:15] = 255  # user-forced keep outside boundary

        region = SpatialBarrierBuilder().build_from_boundary(
            (h, w),
            boundary,
            neighbor_mask_u8=neighbor,
            manual_keep_mask_u8=manual_keep,
        )
        # Attempt to flood the entire image
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        clamped = region.clamp_mask(full_mask, manual_keep_mask=manual_keep)
        # Zero leakage into protected neighbor
        self.assertEqual(int(np.logical_and(clamped > 0, neighbor > 0).sum()), 0)
        # Manual priority strictly preserved
        self.assertEqual(int((clamped[10:15, 10:15] > 0).sum()), 25)
        # AllowedRegion is distinct from final Alpha
        self.assertIsNot(region.allowed_mask, clamped)

    def test_12_grabcut_restricted_by_allowed_region(self) -> None:
        h, w = 160, 220
        frame = np.full((h, w, 3), (235, 235, 235), dtype=np.uint8)
        gt = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(gt, (90, 80), (40, 48), 0, 0, 360, 255, -1)
        frame[gt > 0] = (40, 85, 215)
        # Same-color distractor outside allowed region
        cv2.ellipse(frame, (175, 80), (28, 35), 0, 0, 360, (40, 85, 215), -1)

        boundary = BoundaryTracer().trace_and_reconstruct(frame, gt)
        region = SpatialBarrierBuilder().build_from_boundary((h, w), boundary, margin_px=2)

        gc = GrabCutSelectionEngine()
        # With allowed_region -> 0 pixels on distractor
        restricted = gc.segment_from_points(frame, [(90, 80)], [], allowed_region=region)
        distractor_leak = int((restricted[:, 145:] > 127).sum())
        self.assertEqual(distractor_leak, 0, "Restricted GrabCut must NOT leak outside AllowedRegion")
        self.assertGreater(int((restricted > 127).sum()), 1000)

        # Backwards compatibility: without allowed_region still works
        unrestricted = gc.segment_from_points(frame, [(90, 80)], [])
        self.assertEqual(unrestricted.shape, (h, w))

    def test_13_contour_cache_and_roi(self) -> None:
        frame = np.full((self.h, self.w, 3), (240, 240, 240), dtype=np.uint8)
        gt = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.circle(gt, (160, 120), 40, 255, -1)
        frame[gt > 0] = (50, 110, 200)

        cache = ContourCache(max_entries=2)
        eng = ContourRefinementEngine(cache=cache)
        r1 = eng.refine(frame, gt, cache_key="vid1", frame_index=0, object_id="obj1")
        r2 = eng.refine(frame, gt, cache_key="vid1", frame_index=0, object_id="obj1")
        self.assertFalse(r1.used_cache)
        self.assertTrue(r2.used_cache)

        rx, ry, rw, rh = compute_roi_bbox(gt, (self.h, self.w), pad=10)
        self.assertLessEqual(rx, 120)
        self.assertGreaterEqual(rx + rw, 200)

        # Check LRU eviction
        self.assertIsNotNone(cache.get("vid1", 0, "obj1"))
        cache.put("vid2", 1, r1.boundary, r1.allowed_region, "obj2")
        cache.put("vid3", 2, r1.boundary, r1.allowed_region, "obj3")
        self.assertIsNone(cache.get("vid1", 0, "obj1"))


if __name__ == "__main__":
    unittest.main()
