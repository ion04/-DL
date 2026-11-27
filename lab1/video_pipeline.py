#!/usr/bin/env python3
"""
Lab 1: Optimized Video Pipeline
Demonstrates:
1. Video file inference with batching
2. Input compression (dynamic resolution, letterbox)
3. Model quantization usage (INT8 ONNX)
4. ONNX inference with NMS post-processing
"""
import cv2
import numpy as np
import time
import torch
import onnxruntime as ort
from pathlib import Path
from ultralytics import YOLO

LAB_DIR = Path(__file__).parent
EXPORT_DIR = LAB_DIR / "exports"
ASSETS_DIR = LAB_DIR / "assets"
OUTPUT_DIR = LAB_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

COCO_CLASSES = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
                'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
                'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
                'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
                'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
                'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
                'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
                'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
                'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
                'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']


def nms_numpy(boxes, scores, iou_threshold=0.45, conf_threshold=0.25):
    """NMS in numpy for ONNX outputs"""
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])
    
    boxes = np.array(boxes)
    scores = np.array(scores)
    
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])
    
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        
        inds = np.where(iou <= 0.45)[0]
        order = order[inds + 1]
    
    return boxes[keep], scores[keep], np.array([0] * len(keep))  # class_id placeholder


def letterbox_resize(frame, imgsz=640):
    """Letterbox resize + return params for inverse transform"""
    h, w = frame.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top = (imgsz - new_h) // 2
    left = (imgsz - new_w) // 2
    canvas[top:top+new_h, left:left+new_w] = resized
    return canvas, (top, left, scale, w, h)


def preprocess_onnx_frame(frame, imgsz=640):
    """Preprocess single frame for ONNX: letterbox, BGR->RGB, normalize, CHW"""
    h, w = frame.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top = (imgsz - new_h) // 2
    left = (imgsz - new_w) // 2
    canvas[top:top+new_h, left:left+new_w] = resized
    
    # BGR -> RGB
    canvas = canvas[:, :, ::-1]
    img = canvas.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return img, (top, left, scale)


def postprocess_onnx(outputs, orig_w, orig_h, imgsz=640, conf_thresh=0.25, iou_thresh=0.45):
    """Decode YOLO ONNX output to boxes in original image coordinates"""
    preds = outputs[0]
    if len(preds.shape) == 3:
        preds = preds[0]
    
    boxes = []
    scores = []
    class_ids = []
    
    for pred in preds:
        if pred[4] < 0.25:
            continue
        cls_scores = pred[5:]
        cls_id = np.argmax(cls_scores)
        conf = cls_scores[cls_id] * pred[4]
        if conf < 0.25:
            continue
        
        cx, cy, w, h = pred[:4]
        x1 = (cx - w/2) * 640
        y1 = (cy - h/2) * 640
        x2 = (cx + w/2) * 640
        y2 = (cy + h/2) * 640
        
        boxes.append([x1, y1, x2, y2])
        scores.append(conf)
        class_ids.append(cls_id)
    
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])
    
    boxes = np.array(boxes)
    scores = np.array(scores)
    class_ids = np.array(class_ids)
    
    # NMS
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = scores.argsort()[::-1]
    
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        
        w = np.maximum(0.0, xx2 - order[1:, 0])
        h = np.maximum(0.0, yy2 - order[1:, 1])
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        
        inds = np.where(iou <= 0.45)[0]
        order = order[inds + 1]
    
    boxes = boxes[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]
    
    # Scale back to original image
    boxes[:, [0, 2]] *= (640 / 640)  # placeholder - need actual scale
    boxes[:, [1, 3]] *= (640 / 640)
    
    return boxes, scores, class_ids


class OptimizedVideoPipeline:
    def __init__(self, model_type="pytorch", imgsz=640, batch_size=4, half=False):
        self.model_type = model_type
        self.imgsz = imgsz
        self.batch_size = batch_size
        self.half = half

        if model_type == "pytorch":
            self.model = YOLO("yolo11n.pt")
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(self.device)
            if half and self.device == "cuda":
                self.model.half()
            print(f"[OK] PyTorch model on {self.device}" + (" (FP16)" if half else ""))

        elif model_type == "onnx_fp32":
            self.session = ort.InferenceSession(
                str(EXPORT_DIR / "yolo11n_fp32.onnx"),
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            self.input_name = self.session.get_inputs()[0].name
            print("[OK] ONNX FP32 model loaded")

        elif model_type == "onnx_int8":
            self.session = ort.InferenceSession(
                str(EXPORT_DIR / "yolo11n_int8.onnx"),
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            self.input_name = self.session.get_inputs()[0].name
            print("[OK] ONNX INT8 model loaded")

        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    def preprocess_onnx_batch(self, frames):
        """Preprocess batch of BGR frames for ONNX"""
        processed = []
        for frame in frames:
            img, _ = preprocess_onnx_frame(frame, self.imgsz)
            processed.append(img)
        batch = np.stack(processed, axis=0)
        if self.half:
            batch = batch.astype(np.float16)
        return batch

    def infer_pytorch(self, frames):
        with torch.no_grad():
            if self.half:
                with torch.autocast("cuda"):
                    results = self.model(frames, verbose=False, imgsz=self.imgsz)
            else:
                results = self.model(frames, verbose=False, imgsz=self.imgsz)
        return results

    def infer_onnx(self, batch):
        outputs = self.session.run(None, {self.input_name: batch})
        return outputs[0]

    def draw_detections(self, frame, boxes, scores, class_ids):
        for box, score, cls_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = map(int, box)
            label = f"{COCO_CLASSES[cls_id]} {score:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, max(y1 - 5, 0)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return frame

    def _process_batch(self, frames, writer):
        if self.model_type == "pytorch":
            results = self.infer_pytorch(frames)
            for frame, result in zip(frames, results):
                annotated = result.plot()
                if writer:
                    writer.write(annotated)
        else:
            batch = self.preprocess_onnx_batch(frames)
            preds = self.infer_onnx(batch)
            
            for i, frame in enumerate(frames):
                pred = preds[i] if len(preds.shape) == 3 else preds
                boxes = []
                scores = []
                class_ids = []
                
                for pred in preds:
                    if pred[4] < 0.25:
                        continue
                    cls_scores = pred[5:]
                    cls_id = np.argmax(cls_scores)
                    conf = cls_scores[cls_id] * pred[4]
                    if conf < 0.25:
                        continue
                    
                    cx, cy, w, h = pred[:4]
                    x1 = (cx - w/2) * self.imgsz
                    y1 = (cy - h/2) * self.imgsz
                    x2 = (cx + w/2) * self.imgsz
                    y2 = (cy + h/2) * self.imgsz
                    
                    # Scale to original frame size
                    h, w = frames[0].shape[:2]
                    scale = min(self.imgsz / frames[0].shape[0], self.imgsz / frames[0].shape[1])
                    x1 = int(box[0] / self.imgsz * frames[0].shape[1])
                    y1 = int(box[1] / self.imgsz * frames[0].shape[0])
                    x2 = int(box[2] / self.imgsz * frames[0].shape[1])
                    y2 = int(box[3] / self.imgsz * frames[0].shape[0])
                    
                    boxes.append([x1, y1, x2, y2])
                    scores.append(conf)
                    class_ids.append(cls_id)
                
                # NMS
                if len(boxes) > 0:
                    boxes = np.array(boxes)
                    scores = np.array(scores)
                    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                    order = scores.argsort()[::-1]
                    keep = []
                    while order.size > 0:
                        i = order[0]
                        keep.append(i)
                        if order.size == 1:
                            break
                        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
                        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
                        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
                        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
                        w = np.maximum(0.0, xx2 - boxes[order[1:], 0])
                        h = np.maximum(0.0, yy2 - boxes[order[1:], 1])
                        inter = w * h
                        iou = (w * h) / (areas[i] + areas[order[1:]] - w * h + 1e-9)
                        inds = np.where(iou <= 0.45)[0]
                        order = order[inds + 1]
                    keep = keep
                    boxes = boxes[keep]
                    scores = scores[keep]
                    class_ids = class_ids[keep]
                
                annotated = frames[i].copy()
                if len(boxes) > 0:
                    annotated = self.draw_detections(annotated, boxes, scores, class_ids)
                if writer:
                    writer.write(annotated)

    def run_video(self, video_path, output_path=None, show_fps=True):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        print(f"\n[VIDEO] Processing video: {video_path}")
        print(f"   {total_frames} frames @ {fps:.1f} FPS, {width}x{height}")
        print(f"   Model: {self.model_type}, batch={self.batch_size}, imgsz={self.imgsz}")

        frame_buffer = []
        frame_idx = 0
        process_times = []

        while True:
            ret, frame = cap.read()
            if not ret:
                if frame_buffer:
                    self._process_batch(frame_buffer, writer)
                break

            frame_buffer.append(frame)
            frame_idx += 1

            if len(frame_buffer) >= self.batch_size:
                t0 = time.perf_counter()
                self._process_batch(frame_buffer, writer)
                process_times.append(time.perf_counter() - t0)
                frame_buffer = []

                if frame_idx % 50 == 0:
                    avg_fps = len(process_times) * self.batch_size / sum(process_times)
                    print(f"  Frame {frame_idx}/{total_frames}: {avg_fps:.1f} FPS")

        cap.release()
        if output_path:
            writer.release()

        if process_times:
            total_processed = len(process_times) * self.batch_size
            avg_fps = total_processed / sum(process_times)
            print(f"\n[OK] Done: {total_processed} frames @ {avg_fps:.1f} FPS avg")
            print(f"  Latency per batch: {np.mean(process_times)*1000:.1f} ms")

        return process_times


def main():
    video_path = ASSETS_DIR / "sample.mp4"
    if not video_path.exists():
        print("Sample video not found, run yolo_baseline.py first")
        return

    print("=" * 60)
    print("Lab 1: Optimized Video Pipeline Demo")
    print("=" * 60)

    print("\n--- Test 1: PyTorch baseline (batch=1) ---")
    pipe1 = OptimizedVideoPipeline("pytorch", batch_size=1, half=False)
    pipe1.run_video(ASSETS_DIR / "sample.mp4", OUTPUT_DIR / "out_pytorch_b1.mp4")

    print("\n--- Test 2: PyTorch batched (batch=4) ---")
    pipe2 = OptimizedVideoPipeline("pytorch", batch_size=4, half=False)
    pipe2.run_video(ASSETS_DIR / "sample.mp4", OUTPUT_DIR / "out_pytorch_b4.mp4")

    if torch.cuda.is_available():
        print("\n--- Test 3: PyTorch FP16 batched (batch=4) ---")
        pipe3 = OptimizedVideoPipeline("pytorch", batch_size=4, half=True)
        pipe3.run_video(ASSETS_DIR / "sample.mp4", OUTPUT_DIR / "out_pytorch_fp16_b4.mp4")

    print("\n--- Test 4: ONNX INT8 (batch=1) ---")
    pipe4 = OptimizedVideoPipeline("onnx_int8", batch_size=1)
    pipe4.run_video(ASSETS_DIR / "sample.mp4", OUTPUT_DIR / "out_onnx_int8_b1.mp4")

    print("\n" + "=" * 60)
    print("All pipeline tests complete!")
    print(f"Output videos in: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()