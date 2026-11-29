#!/usr/bin/env python3
"""
Lab 1: Benchmark INT8 Quantization Variants
- CPU latency (ONNX Runtime)
- mAP on COCO128 (if available)
- Agreement with FP32 on video frames
"""
import time
import json
import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path
from ultralytics import YOLO

LAB_DIR = Path(__file__).parent
EXPORT_DIR = LAB_DIR / "exports"
ASSETS_DIR = LAB_DIR / "assets"
RESULTS_DIR = LAB_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

IMGSZ = 640
CONF = 0.25
IOU = 0.45
BENCHMARK_FRAMES = 50
WARMUP_RUNS = 10

# COCO class names (subset for yolo11n)
COCO_NAMES = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
              'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
              'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
              'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
              'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
              'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
              'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
              'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
              'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
              'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nh, nw = round(h * r), round(w * r)
    if (h, w) != (nh, nw):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (new_shape[0] - nh) // 2, (new_shape[1] - nw) // 2
    img = cv2.copyMakeBorder(img, top, new_shape[0] - nh - top, left, new_shape[1] - nw - left,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def preprocess_frame(frame, imgsz=IMGSZ):
    img, r, pad = letterbox(frame, (imgsz, imgsz))
    blob = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)
    return blob, r, pad


def postprocess_onnx(output, conf=CONF, iou=IOU, r=1.0, pad=(0, 0), orig_shape=None, max_det=300):
    out = np.asarray(output, dtype=np.float32)[0]
    if out.shape[-1] == 6:
        out = out[out[:, 4] > conf]
        boxes, scores, classes = out[:, :4].copy(), out[:, 4], out[:, 5].astype(int)
    else:
        pred = out.T
        classes = pred[:, 4:].argmax(1)
        scores = pred[np.arange(len(pred)), 4 + classes]
        keep = scores > conf
        pred, classes, scores = pred[keep], classes[keep], scores[keep]
        boxes = np.concatenate([pred[:, :2] - pred[:, 2:4] / 2, pred[:, :2] + pred[:, 2:4] / 2], 1)
        if len(boxes):
            off = boxes + classes[:, None] * 7680.0
            xywh = np.concatenate([off[:, :2], off[:, 2:] - off[:, :2]], 1)
            idx = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf, iou, top_k=max_det), int).reshape(-1)
            boxes, scores, classes = boxes[idx], scores[idx], classes[idx]
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / r
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / r
    if orig_shape is not None:
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_shape[1])
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_shape[0])
    return boxes, scores, classes


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod((rb - lt).clip(0), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], 1)
    area_b = np.prod(b[:, 2:] - b[:, :2], 1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def count_matches(ref, test, iou_thr=0.5):
    (rb, _, rc), (tb, _, tc) = ref, test
    if len(rb) == 0 or len(tb) == 0:
        return 0
    ious = box_iou(rb, tb) * (rc[:, None] == tc[None, :])
    used, matched = set(), 0
    for i in np.argsort(-ious.max(1)):
        j = int(ious[i].argmax())
        if ious[i, j] >= iou_thr and j not in used:
            used.add(j)
            matched += 1
    return matched


def agreement(ref_dets, dets):
    n_ref = sum(len(d[0]) for d in ref_dets)
    if n_ref == 0:
        return 100.0
    return 100 * sum(count_matches(r, d) for r, d in zip(ref_dets, dets)) / n_ref


def load_video_frames(video_path, max_frames=BENCHMARK_FRAMES):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(total // max_frames, 1)
    frames = []
    idx = 0
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        if idx % stride == 0:
            frames.append(f)
        idx += 1
    cap.release()
    return frames


def make_ort_session(model_path):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), so, providers=['CPUExecutionProvider'])


def benchmark_latency(session, frames, input_name):
    """Measure inference latency on CPU."""
    # Warmup
    for i in range(min(WARMUP_RUNS, len(frames))):
        blob, _, _ = preprocess_frame(frames[i])
        session.run(None, {input_name: blob})

    times = []
    for frame in frames:
        blob, _, _ = preprocess_frame(frame)
        start = time.perf_counter()
        session.run(None, {input_name: blob})
        times.append((time.perf_counter() - start) * 1000)

    return np.mean(times), np.std(times)


def run_detections(session, frames, input_name):
    """Run inference and return detections for all frames."""
    dets = []
    for frame in frames:
        blob, r, pad = preprocess_frame(frame)
        out = session.run(None, {input_name: blob})[0]
        boxes, scores, classes = postprocess_onnx(out, r=r, pad=pad, orig_shape=frame.shape[:2])
        dets.append((boxes, scores, classes))
    return dets


def evaluate_map(model_path):
    """Evaluate mAP on COCO128 using Ultralytics."""
    try:
        model = YOLO(str(model_path), task="detect")
        results = model.val(data="coco128.yaml", imgsz=IMGSZ, batch=1, device="cpu",
                            plots=False, verbose=False)
        return results.box.map50, results.box.map
    except Exception as e:
        print(f"  [WARN] mAP evaluation failed: {e}")
        return None, None


def main():
    print("=" * 60)
    print("Lab 1: INT8 Quantization Benchmark")
    print("=" * 60)

    # Models to benchmark
    models = {
        "FP32 (dynamic)": EXPORT_DIR / "yolo11n_fp32.onnx",
        "FP32 (fixed)": EXPORT_DIR / "yolo11n_fp32_fixed.onnx",
        "FP16": EXPORT_DIR / "yolo11n_fp16.onnx",
        "INT8 head-float": EXPORT_DIR / "yolo11n_int8_head-float.onnx",
        "INT8 convs only": EXPORT_DIR / "yolo11n_int8_convs.onnx",
        "INT8 whole graph": EXPORT_DIR / "yolo11n_int8_whole.onnx",
        "INT8 dynamic": EXPORT_DIR / "yolo11n_int8_dynamic.onnx",
    }

    # Load video frames
    video_path = ASSETS_DIR / "sample.mp4"
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        return

    print(f"\nLoading {BENCHMARK_FRAMES} frames from {video_path.name}...")
    frames = load_video_frames(video_path, BENCHMARK_FRAMES)
    print(f"Loaded {len(frames)} frames")

    results = {}

    # Get FP32 reference detections
    print("\n[1/3] Getting FP32 reference detections...")
    fp32_session = make_ort_session(models["FP32 (dynamic)"])
    fp32_input = fp32_session.get_inputs()[0].name
    ref_dets = run_detections(fp32_session, frames, fp32_input)
    print(f"  FP32 reference: {sum(len(d[0]) for d in ref_dets)} total detections")

    # Benchmark each model
    print("\n[2/3] Benchmarking latency & agreement...")
    for name, path in models.items():
        if not path.exists():
            print(f"  [SKIP] {name}: not found")
            continue

        print(f"  {name}...", end=" ", flush=True)
        try:
            session = make_ort_session(path)
            input_name = session.get_inputs()[0].name

            # Latency
            mean_ms, std_ms = benchmark_latency(session, frames, input_name)

            # Agreement with FP32
            dets = run_detections(session, frames, input_name)
            agr = agreement(ref_dets, dets)

            # Model size
            size_mb = path.stat().st_size / 1e6

            results[name] = {
                "size_mb": round(size_mb, 1),
                "latency_ms": round(mean_ms, 1),
                "latency_std_ms": round(std_ms, 1),
                "fps": round(1000 / mean_ms, 1),
                "agreement_pct": round(agr, 1),
                "total_detections": sum(len(d[0]) for d in dets),
            }
            print(f"{mean_ms:.1f}ms, {agr:.1f}% agreement")

        except Exception as e:
            print(f"FAILED: {e}")
            results[name] = {"error": str(e)}

    # mAP evaluation
    print("\n[3/3] Evaluating mAP on COCO128...")
    for name, path in models.items():
        if name in results and "error" not in results[name]:
            print(f"  {name}...", end=" ", flush=True)
            map50, map50_95 = evaluate_map(path)
            if map50 is not None:
                results[name]["map50"] = round(map50, 3)
                results[name]["map50_95"] = round(map50_95, 3)
                print(f"mAP50={map50:.3f} mAP50-95={map50_95:.3f}")
            else:
                print("skipped")

    # Print summary table
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(f"{'Model':<20} {'Size':>6} {'Latency':>10} {'FPS':>6} {'Agree%':>7} {'mAP50':>7} {'mAP50-95':>8}")
    print("-" * 80)
    for name, r in results.items():
        if "error" in r:
            print(f"{name:<20} ERROR: {r['error']}")
        else:
            print(f"{name:<20} {r['size_mb']:>5.1f}MB {r['latency_ms']:>8.1f}ms {r['fps']:>5.1f} "
                  f"{r['agreement_pct']:>6.1f}% {r.get('map50', '-'):>7} {r.get('map50_95', '-'):>8}")

    # Save results
    out_path = RESULTS_DIR / "int8_benchmark.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[OK] Results saved: {out_path}")

    # Analysis vs FP32
    if "FP32 (dynamic)" in results and "INT8 head-float" in results:
        fp32 = results["FP32 (dynamic)"]
        int8 = results["INT8 head-float"]
        if "error" not in fp32 and "error" not in int8:
            speedup = fp32["latency_ms"] / int8["latency_ms"]
            size_red = fp32["size_mb"] / int8["size_mb"]
            map_drop = (fp32.get("map50_95", 0) - int8.get("map50_95", 0)) if "map50_95" in fp32 else 0
            print(f"\n--- Analysis (INT8 head-float vs FP32) ---")
            print(f"Speedup: {speedup:.2f}x faster")
            print(f"Size reduction: {size_red:.1f}x smaller")
            print(f"mAP50-95 drop: {map_drop:.3f}")
            print(f"Agreement: {int8['agreement_pct']:.1f}%")


if __name__ == "__main__":
    main()