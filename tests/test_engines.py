import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np

from backend.engines.composition_engine import CompositionEngine
from backend.engines.depth_engine import DepthAnythingV2Engine, VideoDepthAnythingEngine
from backend.engines.export_engine import ExportEngine
from backend.engines.frame_extraction_engine import FrameExtractionEngine
from backend.engines.matting_engine import AlphaMattingEngine
from backend.engines.selection_engine import GrabCutSelectionEngine, SAM2SelectionEngine
from backend.engines.temporal_engine import (
    FarnebackTemporalEngine,
    RAFTOpticalFlowEngine,
    compute_mask_iou,
    stabilize_masks_batch,
    warp_mask_with_flow,
)
from backend.engines.tracking_engine import SAM2TrackingEngine, analyze_tracking_health
from backend.models.matting_model import build_trimap
from backend.models.sam2_model import ModelNotAvailableError
from backend.utils.mask_utils import save_mask
from backend.utils.video_utils import is_ffmpeg_available


class TestEngines(unittest.TestCase):
    def test_grabcut_engine_generates_binary_mask(self):
        img = np.zeros((120, 120, 3), dtype=np.uint8)
        img[30:90, 30:90] = (0, 220, 120)
        engine = GrabCutSelectionEngine()
        mask = engine.segment_from_points(img, positive_points=[(60, 60)], negative_points=[(5, 5)])
        self.assertEqual(mask.shape, (120, 120))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask.max(), 255)

    def test_optical_flow_warp_and_stabilization(self):
        f1 = np.zeros((64, 64, 3), dtype=np.uint8)
        f2 = np.zeros((64, 64, 3), dtype=np.uint8)
        f1[20:40, 20:40] = 255
        f2[20:40, 24:44] = 255
        flow = FarnebackTemporalEngine().compute_optical_flow(f1, f2)
        self.assertEqual(flow.shape, (64, 64, 2))

        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[20:40, 20:40] = 255
        warped = warp_mask_with_flow(mask, flow)
        self.assertEqual(warped.shape, (64, 64))
        self.assertGreater(compute_mask_iou(mask, mask), 0.99)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            frames_dir, masks_dir, out_dir = t / "frames", t / "masks", t / "out"
            frames_dir.mkdir()
            masks_dir.mkdir()
            cv2.imwrite(str(frames_dir / "frame_000001.png"), f1)
            cv2.imwrite(str(frames_dir / "frame_000002.png"), f2)
            save_mask(masks_dir / "frame_000001.png", mask)
            m2 = np.zeros((64, 64), dtype=np.uint8)
            m2[20:40, 24:44] = 255
            save_mask(masks_dir / "frame_000002.png", m2)

            res = stabilize_masks_batch(
                frames_dir, masks_dir, out_dir, manual_keyframes={1}
            )
            self.assertEqual(res["engine"], "optical_flow_farneback")
            self.assertTrue((out_dir / "frame_000001.png").exists())
            self.assertTrue((out_dir / "frame_000002.png").exists())

    def test_tracking_health_detects_disappearance_and_reappearance(self):
        with tempfile.TemporaryDirectory() as tmp:
            masks_dir = Path(tmp)
            full = np.full((32, 32), 255, dtype=np.uint8)
            empty = np.zeros((32, 32), dtype=np.uint8)
            save_mask(masks_dir / "frame_000001.png", full)
            save_mask(masks_dir / "frame_000002.png", empty)
            save_mask(masks_dir / "frame_000003.png", full)

            report = analyze_tracking_health(masks_dir, total_frames=3)
            types = [e["type"] for e in report["events"]]
            self.assertIn("disappearance_or_occlusion", types)
            self.assertIn("reappearance", types)
            self.assertTrue(report["needs_review"])

    def test_trimap_and_guided_filter_matting(self):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        frame[20:60, 20:60] = 220
        coarse = np.zeros((80, 80), dtype=np.uint8)
        coarse[20:60, 20:60] = 255
        trimap = build_trimap(coarse, erode_size=3, dilate_size=3)
        self.assertIn(0, trimap)
        self.assertIn(128, trimap)
        self.assertIn(255, trimap)

        refined = AlphaMattingEngine().guided_filter_refine(frame, coarse, radius=4)
        self.assertEqual(refined.shape, (80, 80))
        self.assertEqual(refined.dtype, np.uint8)

    def test_composition_preserves_manual_priority_and_rgba(self):
        orig = np.full((64, 64, 3), 180, dtype=np.uint8)
        alpha = np.zeros((64, 64), dtype=np.uint8)
        manual_keep = np.zeros((64, 64), dtype=np.uint8)
        manual_keep[10:20, 10:20] = 255
        depth = np.full((64, 64), 250, dtype=np.uint8)

        rgba = CompositionEngine().compose_frame(
            orig, alpha, depth_map=depth, depth_threshold=100, manual_priority_mask=manual_keep
        )
        self.assertEqual(rgba.shape, (64, 64, 4))
        self.assertEqual(rgba[15, 15, 3], 255)
        self.assertEqual(rgba[0, 0, 3], 0)

    def test_uninstalled_ai_adapters_raise_explicitly(self):
        dummy = np.zeros((32, 32, 3), dtype=np.uint8)
        dummy_mask = np.zeros((32, 32), dtype=np.uint8)

        with self.assertRaises(ModelNotAvailableError):
            SAM2SelectionEngine().segment_from_points(dummy, [(10, 10)], [])

        with self.assertRaises(ModelNotAvailableError):
            SAM2TrackingEngine().propagate_masks(Path("."), 1, "obj_1", Path("."), seed_mask=dummy_mask)

        with self.assertRaises(ModelNotAvailableError):
            DepthAnythingV2Engine().estimate_depth(dummy)

        with self.assertRaises(ModelNotAvailableError):
            VideoDepthAnythingEngine().estimate_depth(dummy)

        with self.assertRaises(ModelNotAvailableError):
            AlphaMattingEngine().refine_alpha(dummy, dummy_mask)

        with self.assertRaises(ModelNotAvailableError):
            RAFTOpticalFlowEngine().compute_optical_flow(dummy, dummy)

    @unittest.skipUnless(is_ffmpeg_available(), "FFmpeg no disponible")
    def test_end_to_end_extraction_and_webm_alpha_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_video = root / "sample.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(src_video), fourcc, 10.0, (96, 64))
            for i in range(6):
                frame = np.zeros((64, 96, 3), dtype=np.uint8)
                cv2.rectangle(frame, (10 + i * 4, 10), (50 + i * 4, 50), (0, 220, 120), -1)
                writer.write(frame)
            writer.release()

            ext = FrameExtractionEngine()
            manifest = ext.extract_all(src_video, root / "processing", "vid_test", batch_size=2)
            self.assertEqual(manifest["frame_count"], 6)
            self.assertTrue(manifest["completed"])
            self.assertTrue((root / "processing" / "vid_test" / "frames" / "frame_000001.png").exists())

            # Crear máscaras para el objeto
            masks_base = root / "masks"
            obj_dir = masks_base / "obj_1"
            obj_dir.mkdir(parents=True)
            for idx in range(1, 7):
                m = np.zeros((64, 96), dtype=np.uint8)
                m[10:50, 10:50] = 255
                save_mask(obj_dir / f"frame_{idx:06d}.png", m)

            exporter = ExportEngine()
            rgba_dir = root / "rgba"
            exp_res = exporter.export_rgba_sequence(
                root / "processing" / "vid_test" / "frames",
                masks_base,
                ["obj_1"],
                rgba_dir,
            )
            self.assertEqual(exp_res["exported_frames"], 6)

            webm_out = root / "out_alpha.webm"
            exporter.rebuild_video_with_alpha(
                rgba_dir,
                webm_out,
                fps=10.0,
                source_video_path=src_video,
                export_format="webm_vp9",
                preserve_audio=True,
            )
            self.assertTrue(webm_out.exists())
            self.assertGreater(webm_out.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
