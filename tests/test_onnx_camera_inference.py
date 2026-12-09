"""
Unit & Validation Tests for SpotMicro CSI Camera YOLO ONNX Inference
=====================================================================
Validates:
- Real `best.onnx` metadata inspection (embedded class names, [1, 3, 640, 640] input, [1, 10, 8400] output)
- BGR->RGB NCHW letterbox preprocessing
- YOLO11n [1, 10, 8400] output decoding, confidence thresholding, NMS, and coordinate unscaling
- Real ONNX Runtime CPUExecutionProvider inference smoke check
- Mocked Picamera2CameraCapture integration + bounding box drawing
- Complete independence from RobotAgent, servo control, and Ultralytics
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.camera_pipeline import Picamera2CameraCapture
from app.onnx_camera_test import (
    DEFAULT_ONNX_MODEL_PATH,
    OnnxYoloDetector,
    decode_yolo_onnx_output,
    draw_onnx_detections,
    preprocess_frame_for_yolo,
    run_csi_onnx_test,
)


class TestOnnxCameraInference(unittest.TestCase):
    """Tests YOLO ONNX preprocessing, output decoding, drawing, and independence."""

    def test_preprocess_letterbox_shape_and_range(self):
        frame_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        frame_bgr[:, :, 2] = 255  # Pure red in BGR -> channel 0 in RGB

        nchw, scale, pad_left, pad_top = preprocess_frame_for_yolo(frame_bgr, (640, 640))
        self.assertEqual(nchw.shape, (1, 3, 640, 640))
        self.assertEqual(nchw.dtype, np.float32)
        self.assertAlmostEqual(scale, 1.0, places=5)
        self.assertEqual(pad_left, 0.0)
        self.assertEqual(pad_top, 80.0)

        # Center crop (y in [80, 560)) should have R=1.0, G=0.0, B=0.0
        self.assertAlmostEqual(float(nchw[0, 0, 320, 320]), 1.0, places=4)
        self.assertAlmostEqual(float(nchw[0, 1, 320, 320]), 0.0, places=4)
        self.assertAlmostEqual(float(nchw[0, 2, 320, 320]), 0.0, places=4)

    def test_decode_yolo_onnx_output_mapping_nms_and_thresholding(self):
        class_names = {0: "person", 1: "obstacle", 2: "chair", 3: "stairs", 4: "door", 5: "robot"}
        # Build synthetic [1, 10, 8400] output tensor
        output = np.zeros((1, 10, 8400), dtype=np.float32)

        # Anchor 10: person box at center (320, 320) size (100, 200) on 640x640 letterbox (pad_top=80, scale=1.0)
        # In original 640x480 image -> x1=270, y1=140, x2=370, y2=340
        output[0, 0:4, 10] = [320.0, 320.0, 100.0, 200.0]
        output[0, 4 + 0, 10] = 0.91

        # Anchor 11: overlapping lower-confidence duplicate person box -> suppressed by NMS
        output[0, 0:4, 11] = [322.0, 321.0, 98.0, 198.0]
        output[0, 4 + 0, 11] = 0.62

        # Anchor 50: separate chair box -> kept
        output[0, 0:4, 50] = [100.0, 180.0, 60.0, 80.0]
        output[0, 4 + 2, 50] = 0.78

        # Anchor 99: below threshold -> filtered out
        output[0, 0:4, 99] = [500.0, 300.0, 40.0, 40.0]
        output[0, 4 + 4, 99] = 0.20

        dets = decode_yolo_onnx_output(
            output,
            class_names=class_names,
            orig_shape=(480, 640),
            scale=1.0,
            pad_left=0.0,
            pad_top=80.0,
            conf_threshold=0.35,
            iou_threshold=0.45,
        )

        self.assertEqual(len(dets), 2)
        self.assertEqual(dets[0].class_id, 0)
        self.assertEqual(dets[0].class_name, "person")
        self.assertAlmostEqual(dets[0].confidence, 0.91, places=2)
        self.assertEqual(dets[0].bbox_xyxy, (270, 140, 370, 340))

        self.assertEqual(dets[1].class_id, 2)
        self.assertEqual(dets[1].class_name, "chair")
        self.assertAlmostEqual(dets[1].confidence, 0.78, places=2)
        self.assertEqual(dets[1].bbox_xyxy, (70, 60, 130, 140))

    def test_real_best_onnx_metadata_and_cpu_inference(self):
        if not DEFAULT_ONNX_MODEL_PATH.exists():
            self.skipTest(f"Model not present at {DEFAULT_ONNX_MODEL_PATH}")

        detector = OnnxYoloDetector(DEFAULT_ONNX_MODEL_PATH)
        self.assertIn("CPUExecutionProvider", detector.session.get_providers())
        self.assertEqual(detector.input_shape, [1, 3, 640, 640])
        self.assertEqual(
            detector.class_names,
            {0: "person", 1: "obstacle", 2: "chair", 3: "stairs", 4: "door", 5: "robot"},
        )

        dummy_bgr = np.full((480, 640, 3), 114, dtype=np.uint8)
        dets, latency_ms = detector.infer(dummy_bgr, conf_threshold=0.35)
        self.assertIsInstance(dets, list)
        self.assertGreater(latency_ms, 0.0)

        annotated = draw_onnx_detections(dummy_bgr, dets, latency_ms, 1000.0 / max(latency_ms, 0.1))
        self.assertEqual(annotated.shape, dummy_bgr.shape)
        self.assertFalse(np.array_equal(annotated, dummy_bgr))

    def test_csi_runner_with_mocked_picamera2_independent_of_robot_agent_and_servos(self):
        if not DEFAULT_ONNX_MODEL_PATH.exists():
            self.skipTest(f"Model not present at {DEFAULT_ONNX_MODEL_PATH}")

        mock_cam = MagicMock(spec=Picamera2CameraCapture)
        mock_cam.start.return_value = True
        mock_cam.read_frame.return_value = (
            True,
            np.full((480, 640, 3), 80, dtype=np.uint8),
            time.time(),
            None,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_img = Path(tmpdir) / "onnx_test_frame.jpg"
            rc = run_csi_onnx_test(
                model_path=DEFAULT_ONNX_MODEL_PATH,
                max_frames=2,
                display=False,
                save_frame_path=out_img,
                capture_device=mock_cam,
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_img.exists())
            self.assertGreater(out_img.stat().st_size, 0)
            mock_cam.stop.assert_called_once()

        # Verify zero RobotAgent, servo hardware, or Ultralytics coupling
        for forbidden in ("adafruit_pca9685", "board", "busio", "RPi.GPIO", "ultralytics"):
            self.assertNotIn(forbidden, sys.modules)


if __name__ == "__main__":
    unittest.main()

