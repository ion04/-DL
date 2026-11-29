#!/usr/bin/env python3
"""
Lab 1: Benchmark YOLO models across formats
- PyTorch (.pt)
- ONNX FP32
- ONNX FP16 (if valid)
- ONNX INT8
Measures: FPS, latency, model size
"""
import os
import time
import json
import cv2
import numpy as np
import torch
import onnxruntime as ort
from pathlib import Path
from ultralytics import YOLO

LAB_DIR = Path(__file__).parent
EXPORT_DIR = LAB_DIR / "exports"
ASSETS_DIR = LAB_DIR / "assets"
RESULTS_DIR = LAB_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

WARMUP_RUNS = 10
BENCHMARK_RUNS = 100
IMG_SIZE = 640

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """Letterbox resize with padding, preserves aspect ratio."""
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nh, nw = round(h * r), round(w * r)
    if (h, w) != (nh, nw):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (new_shape[0] - nh) // 2, (new_shape[1] - nw) // 2
    img = cv2.copyMakeBorder(img, top, new_shape[0] - nh - top, left, new_shape[1] - nw - left,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def load_image():
    """Load original image as BGR (no preprocessing)."""
    img_path = ASSETS_DIR / "bus.jpg"
    img = cv2.imread(str(img_path))
    return img  # BGR, original size


def preprocess_onnx_image(img, imgsz=IMG_SIZE):
    """Letterbox preprocess for ONNX: BGR -> RGB, normalize, CHW, batch."""
    img_rgb, _, _ = letterbox(img, (imgsz, imgsz))
    img_rgb = img_rgb[:, :, ::-1]  # BGR -> RGB
    img_rgb = img_rgb.astype(np.float32) / 255.0
    return np.transpose(img_rgb, (2, 0, 1))[None]

def benchmark_pytorch(model_path, img, runs=BENCHMARK_RUNS):
    print(f"\n[BENCH] Benchmarking PyTorch: {model_path}")
    model = YOLO(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    # Warmup - let YOLO do its own preprocessing with imgsz
    for _ in range(10):
        _ = model(img, imgsz=IMG_SIZE, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # Benchmark
    times = []
    for _ in range(BENCHMARK_RUNS):
        start = time.perf_counter()
        _ = model(img, imgsz=IMG_SIZE, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

    avg_ms = np.mean(times[10:]) * 1000
    fps = 1000 / avg_ms
    print(f"  Avg latency: {avg_ms:.2f} ms | FPS: {fps:.1f}")
    return {"latency_ms": avg_ms, "fps": fps}

def nms_numpy(boxes, scores, class_ids, iou_threshold=0.45):
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])
    boxes = np.array(boxes)
    scores = np.array(scores)
    class_ids = np.array(class_ids)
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
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return boxes[keep], scores[keep], class_ids[keep]

def decode_onnx_output(output, img_size=640, conf_thresh=0.25, iou_thresh=0.45):
    """Decode YOLOv8/v11 ONNX output: (batch, 84, 8400) -> boxes, scores, class_ids"""
    preds = output[0]
    if len(preds.shape) == 3:
        preds = preds[0]
    
    # (84, 8400) -> (8400, 84)
    preds = preds.T
    
    # Vectorized decode
    cls_scores = preds[:, 4:]              # (8400, 80)
    cls_ids = cls_scores.argmax(axis=1)    # (8400,)
    confs = cls_scores[np.arange(len(cls_scores)), cls_ids]  # (8400,)
    
    mask = confs >= conf_thresh
    if not mask.any():
        return np.array([]), np.array([]), np.array([])
    
    preds = preds[mask]
    cls_ids = cls_ids[mask]
    confs = confs[mask]
    
    # Box decode: cx,cy,w,h (normalized) -> x1,y1,x2,y2 (pixels)
    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([
        (cx - w/2) * img_size,
        (cy - h/2) * img_size,
        (cx + w/2) * img_size,
        (cy + h/2) * img_size
    ], axis=1)
    
    # NMS
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = confs.argsort()[::-1]
    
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
        
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    
    return boxes[keep], confs[keep], cls_ids[keep]

def benchmark_onnx(onnx_path, img, runs=100):
    print(f"\n[BENCH] Benchmarking ONNX: {onnx_path}")
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    try:
        session = ort.InferenceSession(onnx_path, providers=providers)
    except:
        session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    
    input_name = session.get_inputs()[0].name
    input_type = session.get_inputs()[0].type
    
    # Letterbox preprocessing for ONNX
    input_img = preprocess_onnx_image(img, IMG_SIZE)
    
    # Use correct dtype for FP16 models
    if 'float16' in input_type.lower() or 'tensor(float16)' in input_type.lower():
        input_img = input_img.astype(np.float16)
        print(f"  Using FP16 input for FP16 model")
    
    # Warmup
    for _ in range(10):
        _ = session.run(None, {input_name: input_img})
    
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        outputs = session.run(None, {input_name: input_img})
        boxes, scores, class_ids = decode_onnx_output(outputs)
        times.append(time.perf_counter() - start)
    
    avg_ms = np.mean(times[10:]) * 1000
    fps = 1000 / avg_ms
    print(f"  Avg latency: {avg_ms:.2f} ms | FPS: {fps:.1f}")
    return {"latency_ms": avg_ms, "fps": fps}

def get_model_size(model_path):
    return Path(model_path).stat().st_size / (1024 * 1024)

def main():
    print("=" * 60)
    print("Lab 1: Model Benchmark")
    print("=" * 60)

    img = load_image()
    print(f"Input image: {img.shape} (BGR, 0-255)")

    results = {}

    pt_path = "yolo11n.pt"
    if Path(pt_path).exists():
        results["PyTorch FP32"] = benchmark_pytorch(pt_path, img)
        results["PyTorch FP32"]["size_mb"] = get_model_size(pt_path)

    fp32_path = EXPORT_DIR / "yolo11n_fp32.onnx"
    if fp32_path.exists():
        results["ONNX FP32"] = benchmark_onnx(str(fp32_path), img)
        results["ONNX FP32"]["size_mb"] = get_model_size(fp32_path)

    fp16_path = EXPORT_DIR / "yolo11n_fp16.onnx"
    if fp16_path.exists():
        try:
            results["ONNX FP16"] = benchmark_onnx(str(fp16_path), img)
            results["ONNX FP16"]["size_mb"] = get_model_size(fp16_path)
        except Exception as e:
            print(f"  [WARN] FP16 benchmark failed: {e}")

    int8_path = EXPORT_DIR / "yolo11n_int8.onnx"
    if int8_path.exists():
        results["ONNX INT8"] = benchmark_onnx(str(int8_path), img)
        results["ONNX INT8"]["size_mb"] = get_model_size(int8_path)

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Model':<15} {'Size (MB)':>10} {'Latency (ms)':>14} {'FPS':>8}")
    print("-" * 60)
    for name, r in results.items():
        print(f"{name:<15} {r['size_mb']:>10.1f} {r['latency_ms']:>14.2f} {r['fps']:>8.1f}")

    out_path = RESULTS_DIR / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[OK] Results saved: {out_path}")

    print("\n" + "=" * 60)
    print("ANALYSIS")
    print("=" * 60)
    if "PyTorch FP32" in results and "ONNX FP32" in results:
        pt_fps = results["PyTorch FP32"]["fps"]
        onnx_fps = results["ONNX FP32"]["fps"]
        print(f"ONNX FP32 vs PyTorch: {onnx_fps/pt_fps:.2f}x speedup")
    if "PyTorch FP32" in results and "ONNX INT8" in results:
        pt_fps = results["PyTorch FP32"]["fps"]
        int8_fps = results["ONNX INT8"]["fps"]
        print(f"ONNX INT8 vs PyTorch: {int8_fps/pt_fps:.2f}x speedup")
        size_reduction = results["PyTorch FP32"]["size_mb"] / results["ONNX INT8"]["size_mb"]
        print(f"Model size reduction: {size_reduction:.1f}x smaller")

if __name__ == "__main__":
    main()