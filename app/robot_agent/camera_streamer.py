"""
SpotMicro Robot Agent - Throttled CSI Camera & ONNX Vision Streamer
===================================================================
Captures frames from Raspberry Pi 5 CSI (Picamera2) or OpenCV in a dedicated
background thread, optionally runs ONNX Runtime YOLO11n inference (reusing
`app/onnx_camera_test.py` with `CPUExecutionProvider`, never Ultralytics) without
blocking the RobotAgent heartbeat, and emits binary JPEG frames over Socket.IO.

SAFETY CONSTRAINTS:
- Disabled by default (SPOTMICRO_CAMERA_ENABLED=false).
- Strictly decoupled from servo hardware, PCA9685, and motor actuation.
- Every frame carries explicit `simulated` metadata; synthetic frames are
  NEVER labeled as real camera video.
- Bounded single-slot frame capture eliminates queue buildup.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

try:
    from app.camera_pipeline import (
        CameraPipelineConfig,
        create_camera_capture,
        encode_frame_jpeg_bytes,
    )
    from app.navigation import (
        BoundingBox,
        Detection,
        NavigationDecisionEngine,
        NavigationInput,
        UltrasonicSensors,
        YOLOPerceptionAdapter,
    )
    from app.onnx_camera_test import DEFAULT_ONNX_MODEL_PATH, OnnxYoloDetector
except ImportError:
    from camera_pipeline import (  # type: ignore
        CameraPipelineConfig,
        create_camera_capture,
        encode_frame_jpeg_bytes,
    )
    from navigation import (  # type: ignore
        BoundingBox,
        Detection,
        NavigationDecisionEngine,
        NavigationInput,
        UltrasonicSensors,
        YOLOPerceptionAdapter,
    )
    from onnx_camera_test import DEFAULT_ONNX_MODEL_PATH, OnnxYoloDetector  # type: ignore

logger = logging.getLogger("SpotMicroRobotAgent.CameraStreamer")


class RobotAgentCameraStreamer:
    """Dedicated non-blocking background streamer for live CSI frames and ONNX perception."""

    def __init__(
        self,
        emit_fn: Callable[[str, Dict[str, Any]], None],
        is_connected_fn: Callable[[], bool],
        enabled: bool = False,
        max_fps: float = 5.0,
        jpeg_quality: int = 65,
        max_width: int = 640,
        capture_height: int = 480,
        yolo_enabled: bool = False,
        weights_path: Optional[Path] = None,
        capture_device: Optional[Any] = None,
        onnx_detector: Optional[Any] = None,
        yolo_model: Optional[Any] = None,
        camera_backend: str = "auto",
    ):
        self._emit_fn = emit_fn
        self._is_connected_fn = is_connected_fn
        self._enabled = bool(enabled)
        self.max_fps = max(0.5, min(30.0, float(max_fps)))
        self.jpeg_quality = max(20, min(95, int(jpeg_quality)))
        self.max_width = int(max_width)
        self.capture_height = int(capture_height)
        self.yolo_enabled = bool(yolo_enabled)
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_ONNX_MODEL_PATH
        self.camera_backend = camera_backend

        self._capture_device = capture_device
        self._onnx_detector = onnx_detector
        self._yolo_model = yolo_model
        self._model_loaded = (onnx_detector is not None) or (yolo_model is not None)
        self._nav_engine = NavigationDecisionEngine() if self.yolo_enabled else None

        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._camera_online = False
        self._frames_sent = 0
        self._last_error: Optional[str] = None
        self._last_frame_ts = 0.0
        self._frame_times: Deque[float] = collections.deque(maxlen=10)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def camera_online(self) -> bool:
        with self._lock:
            return self._camera_online

    def _ensure_capture_device(self) -> Any:
        if self._capture_device is None:
            cfg = CameraPipelineConfig(
                camera_source=0,
                camera_backend=self.camera_backend,
                camera_width=self.max_width,
                camera_height=self.capture_height,
                test_mode=False,
            )
            self._capture_device = create_camera_capture(cfg)
        return self._capture_device

    def _maybe_load_detector(self) -> None:
        if not self.yolo_enabled or self._onnx_detector is not None or self._yolo_model is not None:
            return
        if not self.weights_path.exists():
            logger.warning(f"ONNX model not found at {self.weights_path}; streaming raw camera frames only.")
            self._model_loaded = False
            return
        try:
            self._onnx_detector = OnnxYoloDetector(model_path=self.weights_path)
            self._model_loaded = True
            logger.info(f"CameraStreamer loaded ONNX detector from {self.weights_path}")
        except Exception as e:
            logger.warning(f"Failed to load ONNX detector ({e}); streaming raw camera frames only.")
            self._model_loaded = False

    def _compute_measured_fps(self, now_mono: float) -> float:
        self._frame_times.append(now_mono)
        if len(self._frame_times) < 2:
            return round(self.max_fps, 1)
        span = self._frame_times[-1] - self._frame_times[0]
        if span <= 0:
            return round(self.max_fps, 1)
        return round((len(self._frame_times) - 1) / span, 1)

    def _run_detection(self, frame: Any, ts: float) -> tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], float]:
        """Runs ONNX (preferred) or legacy injected detection inside the camera worker thread."""
        detections_list: List[Dict[str, Any]] = []
        decision_dict: Optional[Dict[str, Any]] = None
        latency_ms = 0.0

        if not (self.yolo_enabled and self._nav_engine is not None):
            return detections_list, decision_dict, latency_ms

        t0 = time.perf_counter()
        try:
            frame_h, frame_w = frame.shape[:2]
            nav_dets: List[Detection] = []

            if self._onnx_detector is not None:
                onnx_dets, latency_ms = self._onnx_detector.infer(frame, conf_threshold=0.35, iou_threshold=0.45)
                for d in onnx_dets:
                    x1 = max(0.0, min(1.0, d.bbox_xyxy[0] / float(max(frame_w, 1))))
                    y1 = max(0.0, min(1.0, d.bbox_xyxy[1] / float(max(frame_h, 1))))
                    x2 = max(0.0, min(1.0, d.bbox_xyxy[2] / float(max(frame_w, 1))))
                    y2 = max(0.0, min(1.0, d.bbox_xyxy[3] / float(max(frame_h, 1))))
                    if x2 > x1 and y2 > y1:
                        nav_dets.append(
                            Detection(
                                class_name=d.class_name,
                                confidence=float(d.confidence),
                                bbox=BoundingBox(x_min=x1, y_min=y1, x_max=x2, y_max=y2),
                            )
                        )
            elif self._yolo_model is not None:
                results = self._yolo_model(frame, imgsz=320, conf=0.35, verbose=False)
                nav_dets = YOLOPerceptionAdapter.from_ultralytics_results(results, image_shape=(frame_h, frame_w))
                latency_ms = (time.perf_counter() - t0) * 1000.0
            else:
                return detections_list, decision_dict, 0.0

            nav_in = NavigationInput(
                detections=nav_dets,
                ultrasonic=UltrasonicSensors(),
                imu=None,
                timestamp=ts,
            )
            decision = self._nav_engine.decide(nav_in)
            detections_list = [
                {
                    "class": d.class_name,
                    "confidence": round(float(d.confidence), 3),
                    "bbox": [
                        round(float(d.bbox.x_min), 4),
                        round(float(d.bbox.y_min), 4),
                        round(float(d.bbox.x_max), 4),
                        round(float(d.bbox.y_max), 4),
                    ],
                }
                for d in nav_dets
            ]
            decision_dict = {
                "command": decision.command.value,
                "reason": decision.reason,
                "sub_action": decision.sub_action,
                "timestamp": decision.timestamp,
            }
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning(f"YOLO ONNX inference error in camera thread: {e}")

        return detections_list, decision_dict, latency_ms

    def capture_and_build_payload(self) -> Optional[Dict[str, Any]]:
        """
        Captures the newest frame, encodes binary JPEG bytes, runs optional ONNX
        detection, and attaches explicit `simulated` metadata. Returns None if unavailable.
        """
        cap = self._ensure_capture_device()
        ok, frame, ts, err = cap.read_frame()
        if not ok or frame is None:
            with self._lock:
                self._camera_online = False
                self._last_error = err or "Camera frame unavailable"
            return None

        frame_jpeg, w, h = encode_frame_jpeg_bytes(
            frame,
            quality=self.jpeg_quality,
            max_width=self.max_width,
        )
        if not frame_jpeg:
            with self._lock:
                self._camera_online = False
                self._last_error = "JPEG encoding failed"
            return None

        is_simulated = bool(getattr(cap, "is_simulated", False))
        backend_name = str(getattr(cap, "backend_name", "synthetic" if is_simulated else "camera"))

        detections_list, decision_dict, latency_ms = self._run_detection(frame, ts)
        measured_fps = self._compute_measured_fps(time.perf_counter())

        with self._lock:
            self._camera_online = True
            self._last_error = None
            self._last_frame_ts = ts or time.time()

        return {
            "robot_id": "pi5",
            "frame_jpeg": frame_jpeg,
            "mime_type": "image/jpeg",
            "width": w,
            "height": h,
            "simulated": is_simulated,
            "camera_online": True,
            "camera_backend": backend_name,
            "fps": measured_fps,
            "inference_latency_ms": round(latency_ms, 1),
            "model_loaded": bool(self._model_loaded),
            "detections": detections_list,
            "decision": decision_dict,
            "timestamp": ts or time.time(),
        }

    def _stream_loop(self):
        interval = 1.0 / self.max_fps
        self._maybe_load_detector()

        while self.is_running:
            loop_start = time.perf_counter()
            if self._is_connected_fn():
                payload = self.capture_and_build_payload()
                if payload is not None:
                    try:
                        self._emit_fn("robot_camera_frame", payload)
                        with self._lock:
                            self._frames_sent += 1
                    except Exception as e:
                        logger.debug(f"Failed to emit camera frame: {e}")
            elapsed = time.perf_counter() - loop_start
            sleep_s = max(0.01, interval - elapsed)
            time.sleep(sleep_s)

    def start(self) -> bool:
        """Starts the camera capture & throttled Socket.IO stream thread."""
        if not self._enabled:
            logger.info("CameraStreamer disabled (SPOTMICRO_CAMERA_ENABLED=false).")
            return False

        with self._lock:
            if self._running:
                return True

        cap = self._ensure_capture_device()
        if not cap.start():
            with self._lock:
                self._camera_online = False
                self._last_error = "Failed to start camera capture device"
            logger.error("CameraStreamer failed to start capture device.")
            return False

        with self._lock:
            self._running = True
            self._frame_times.clear()
            self._thread = threading.Thread(
                target=self._stream_loop,
                name="RobotAgentCameraStream",
                daemon=True,
            )
            self._thread.start()
        logger.info(
            f"CameraStreamer started (backend={getattr(cap, 'backend_name', 'camera')}, "
            f"max_fps={self.max_fps}, yolo_onnx={self.yolo_enabled})"
        )
        return True

    def stop(self):
        """Stops the camera streaming thread and releases the camera cleanly."""
        with self._lock:
            was_running = self._running
            self._running = False
            thread = self._thread
            self._thread = None
            self._camera_online = False

        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

        if self._capture_device is not None:
            try:
                self._capture_device.stop()
            except Exception as e:
                logger.debug(f"Error stopping camera device: {e}")

        if was_running:
            logger.info(f"CameraStreamer stopped cleanly (frames_sent={self._frames_sent}).")

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            is_sim = (
                bool(getattr(self._capture_device, "is_simulated", True))
                if self._capture_device
                else True
            )
            if not self._enabled or (self._capture_device is not None and is_sim):
                cam_status = "SIMULATED"
            elif self._camera_online:
                cam_status = "LIVE"
            elif self._running:
                cam_status = "CONNECTING"
            else:
                cam_status = "OFFLINE"
            return {
                "camera_enabled": self._enabled,
                "camera_online": self._camera_online,
                "camera_status": cam_status,
                "camera_backend": getattr(self._capture_device, "backend_name", None),
                "simulated": is_sim,
                "frames_sent": self._frames_sent,
                "model_loaded": self._model_loaded,
                "last_error": self._last_error,
                "last_frame_ts": self._last_frame_ts,
            }
