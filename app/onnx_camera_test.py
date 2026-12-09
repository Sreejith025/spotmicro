"""
SpotMicro Minimal Real-Camera YOLO11n ONNX Inference Test
=========================================================
Captures live frames from the Raspberry Pi 5 CSI camera using the existing
Picamera2CameraCapture integration, runs ONNX Runtime inference with
CPUExecutionProvider against `runs/detect/spotmicro_yolo11n_v1/weights/best.onnx`,
decodes bounding boxes/classes/confidences using the model's embedded class names,
and displays detection results + inference latency.

INDEPENDENCE & SAFETY:
- Completely independent of RobotAgent, Socket.IO, and servo/PCA9685 control.
- Uses ONNX Runtime (no Ultralytics dependency required on Raspberry Pi).
"""

from __future__ import annotations

import argparse
import ast
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.camera_pipeline import Picamera2CameraCapture

DEFAULT_ONNX_MODEL_PATH = (
    PROJECT_ROOT / "runs" / "detect" / "spotmicro_yolo11n_v1" / "weights" / "best.onnx"
)

logger = logging.getLogger("SpotMicroOnnxCameraTest")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass(frozen=True)
class OnnxDetection:
    """Single decoded YOLO ONNX detection in original image pixel coordinates."""
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]


def load_embedded_class_names(session: ort.InferenceSession) -> Dict[int, str]:
    """
    Extracts embedded `names` metadata directly from the ONNX model.
    Never invents or hardcodes class mappings.
    """
    meta = session.get_modelmeta()
    raw_names = (meta.custom_metadata_map or {}).get("names")
    if not raw_names:
        raise ValueError("ONNX model metadata does not contain embedded 'names' class mapping.")

    parsed = ast.literal_eval(raw_names)
    if isinstance(parsed, dict):
        return {int(k): str(v) for k, v in parsed.items()}
    if isinstance(parsed, (list, tuple)):
        return {idx: str(name) for idx, name in enumerate(parsed)}
    raise ValueError(f"Unsupported embedded 'names' metadata format: {type(parsed)}")


def preprocess_frame_for_yolo(
    frame_bgr: np.ndarray,
    input_size: Tuple[int, int] = (640, 640),
) -> Tuple[np.ndarray, float, float, float]:
    """
    Letterboxes a BGR image to `input_size` (height, width), converts to RGB,
    normalizes to [0.0, 1.0], and returns NCHW float32 tensor plus letterbox parameters:
    `(tensor_nchw, scale, pad_left, pad_top)`.
    """
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
        raise ValueError("Input frame must be a 3-channel BGR numpy array.")

    orig_h, orig_w = frame_bgr.shape[:2]
    target_h, target_w = int(input_size[0]), int(input_size[1])

    scale = min(target_h / float(orig_h), target_w / float(orig_w))
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw = (target_w - new_w) / 2.0
    dh = (target_h - new_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    if padded.shape[:2] != (target_h, target_w):
        padded = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    nchw = np.ascontiguousarray(np.expand_dims(chw, axis=0))
    return nchw, float(scale), float(left), float(top)


def decode_yolo_onnx_output(
    output_tensor: np.ndarray,
    class_names: Dict[int, str],
    orig_shape: Tuple[int, int],
    scale: float,
    pad_left: float,
    pad_top: float,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
) -> List[OnnxDetection]:
    """
    Decodes YOLO11 ONNX output tensor of shape `[1, 4 + num_classes, N]` (e.g. `[1, 10, 8400]`)
    into NMS-filtered detections mapped back to original BGR pixel coordinates.
    """
    arr = np.asarray(output_tensor, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got shape {arr.shape}")
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D/3D YOLO output tensor, got shape {arr.shape}")

    expected_channels = 4 + len(class_names)
    if arr.shape[0] == expected_channels:
        preds = arr.T  # (8400, 4 + num_classes)
    elif arr.shape[1] == expected_channels:
        preds = arr
    else:
        raise ValueError(
            f"Model output channel count mismatch for shape {arr.shape}; expected {expected_channels} channels"
        )

    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(preds.shape[0]), class_ids]

    keep_mask = confidences >= float(conf_threshold)
    if not np.any(keep_mask):
        return []

    filtered_boxes = preds[keep_mask, :4]
    filtered_confs = confidences[keep_mask]
    filtered_cids = class_ids[keep_mask]

    orig_h, orig_w = int(orig_shape[0]), int(orig_shape[1])
    nms_boxes_xywh: List[List[float]] = []
    nms_scores: List[float] = []
    candidate_records: List[Tuple[int, float, Tuple[int, int, int, int]]] = []

    for box, conf, cid in zip(filtered_boxes, filtered_confs, filtered_cids):
        cx, cy, w, h = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        x1 = (cx - (w / 2.0) - pad_left) / scale
        y1 = (cy - (h / 2.0) - pad_top) / scale
        x2 = (cx + (w / 2.0) - pad_left) / scale
        y2 = (cy + (h / 2.0) - pad_top) / scale

        x1_i = max(0, min(orig_w - 1, int(round(x1))))
        y1_i = max(0, min(orig_h - 1, int(round(y1))))
        x2_i = max(0, min(orig_w, int(round(x2))))
        y2_i = max(0, min(orig_h, int(round(y2))))

        bw = x2_i - x1_i
        bh = y2_i - y1_i
        if bw <= 0 or bh <= 0:
            continue

        nms_boxes_xywh.append([float(x1_i), float(y1_i), float(bw), float(bh)])
        nms_scores.append(float(conf))
        candidate_records.append((int(cid), float(conf), (x1_i, y1_i, x2_i, y2_i)))

    if not nms_boxes_xywh:
        return []

    raw_indices = cv2.dnn.NMSBoxes(
        nms_boxes_xywh,
        nms_scores,
        float(conf_threshold),
        float(iou_threshold),
    )
    if raw_indices is None or len(raw_indices) == 0:
        return []

    kept_indices = [int(i) for i in np.asarray(raw_indices).reshape(-1)]
    detections = [
        OnnxDetection(
            class_id=candidate_records[idx][0],
            class_name=class_names.get(candidate_records[idx][0], f"class_{candidate_records[idx][0]}"),
            confidence=candidate_records[idx][1],
            bbox_xyxy=candidate_records[idx][2],
        )
        for idx in kept_indices
    ]
    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


def draw_onnx_detections(
    frame_bgr: np.ndarray,
    detections: Sequence[OnnxDetection],
    inference_ms: float,
    fps: float,
) -> np.ndarray:
    """Draws bounding boxes, embedded class labels, and inference timing on a copy of `frame_bgr`."""
    annotated = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        color = (0, 0, 255) if det.class_name in ("person", "stairs") else (0, 180, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} ({det.class_id}) {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_top = max(0, y1 - th - 6)
        cv2.rectangle(annotated, (x1, label_top), (x1 + tw + 6, label_top + th + 6), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 3, label_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    hud = f"ONNX CPU | {inference_ms:.1f} ms ({fps:.1f} FPS) | Detections: {len(detections)}"
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(annotated, hud, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return annotated


class OnnxYoloDetector:
    """Self-contained ONNX Runtime YOLO11n inference wrapper using CPUExecutionProvider."""

    def __init__(self, model_path: Path = DEFAULT_ONNX_MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at: {self.model_path}")

        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        input_meta = self.session.get_inputs()[0]
        output_meta = self.session.get_outputs()[0]
        self.input_name: str = input_meta.name
        self.output_name: str = output_meta.name
        self.input_shape = input_meta.shape
        self.input_size: Tuple[int, int] = (int(input_meta.shape[2]), int(input_meta.shape[3]))
        self.class_names: Dict[int, str] = load_embedded_class_names(self.session)

        logger.info(
            f"Loaded ONNX model: {self.model_path} | input={self.input_shape} | "
            f"output={output_meta.shape} | providers={self.session.get_providers()} | "
            f"classes={self.class_names}"
        )

    def infer(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> Tuple[List[OnnxDetection], float]:
        nchw, scale, pad_left, pad_top = preprocess_frame_for_yolo(frame_bgr, self.input_size)
        t0 = time.perf_counter()
        outputs = self.session.run([self.output_name], {self.input_name: nchw})
        inference_ms = (time.perf_counter() - t0) * 1000.0

        detections = decode_yolo_onnx_output(
            outputs[0],
            class_names=self.class_names,
            orig_shape=frame_bgr.shape[:2],
            scale=scale,
            pad_left=pad_left,
            pad_top=pad_top,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
        return detections, inference_ms


def run_csi_onnx_test(
    model_path: Path = DEFAULT_ONNX_MODEL_PATH,
    camera_num: int = 0,
    width: int = 640,
    height: int = 480,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    max_frames: int = 30,
    display: bool = False,
    save_frame_path: Optional[Path] = None,
    capture_device: Optional[Any] = None,
) -> int:
    """Runs minimal CSI camera capture + ONNX Runtime inference loop."""
    detector = OnnxYoloDetector(model_path=model_path)
    cam = capture_device or Picamera2CameraCapture(width=width, height=height, camera_num=camera_num)

    if not cam.start():
        logger.error("Failed to start CSI Picamera2 capture device.")
        return 1

    last_annotated: Optional[np.ndarray] = None
    processed = 0
    try:
        while max_frames <= 0 or processed < max_frames:
            ok, frame, _ts, err = cam.read_frame()
            if not ok or frame is None:
                logger.warning(f"Waiting for CSI frame: {err}")
                time.sleep(0.05)
                continue

            detections, inference_ms = detector.infer(
                frame,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )
            fps = 1000.0 / max(inference_ms, 0.1)
            last_annotated = draw_onnx_detections(frame, detections, inference_ms, fps)
            processed += 1

            det_summary = (
                ", ".join(
                    f"{d.class_name}({d.class_id}):{d.confidence:.2f}@{list(d.bbox_xyxy)}"
                    for d in detections
                )
                or "none"
            )
            logger.info(
                f"Frame {processed}: {inference_ms:.1f} ms ({fps:.1f} FPS) | Detections: {det_summary}"
            )

            if display:
                try:
                    cv2.imshow("SpotMicro CSI YOLO ONNX Test", last_annotated)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
                except cv2.error as e:
                    logger.warning(f"Display unavailable ({e}); continuing headless.")
                    display = False
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        cam.stop()
        if display:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    if save_frame_path is not None and last_annotated is not None:
        save_path = Path(save_frame_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), last_annotated)
        logger.info(f"Saved annotated frame to {save_path}")

    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpotMicro CSI Camera YOLO ONNX Runtime Test")
    parser.add_argument("--model", default=str(DEFAULT_ONNX_MODEL_PATH), help="Path to ONNX model")
    parser.add_argument("--camera", type=int, default=0, help="CSI camera index (default: 0)")
    parser.add_argument("--width", type=int, default=640, help="Capture width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Capture height (default: 480)")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (default: 0.35)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--max-frames", type=int, default=30, help="Frames to run (0 = continuous)")
    parser.add_argument("--display", action="store_true", help="Show OpenCV preview window")
    parser.add_argument("--save-frame", default=None, help="Optional output JPEG path for annotated frame")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    return run_csi_onnx_test(
        model_path=Path(args.model),
        camera_num=args.camera,
        width=args.width,
        height=args.height,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        max_frames=args.max_frames,
        display=args.display,
        save_frame_path=Path(args.save_frame) if args.save_frame else None,
    )


if __name__ == "__main__":
    sys.exit(main())

