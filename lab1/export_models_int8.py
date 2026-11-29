#!/usr/bin/env python3
"""
Lab 1: Proper INT8 Quantization (ONNX Runtime QDQ)
- FP32/FP16 export via Ultralytics
- Static INT8 PTQ via onnxruntime.quantization (QDQ format)
  * head-float (default): exclude Detect head decoder
  * convs: only quantize weighted ops
  * whole: quantize entire graph
  * dynamic: weights-only INT8
- Calibration on target video frames
- Metadata preservation
"""
import os
import re
import shutil
import tempfile
import platform
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO

LAB_DIR = Path(__file__).parent
EXPORT_DIR = LAB_DIR / "exports"
EXPORT_DIR.mkdir(exist_ok=True)

WEIGHTS = "yolo11n.pt"
IMGSZ = 640
CALIB_FRAMES = 64
CALIB_METHOD = "minmax"  # minmax, entropy, percentile
VAL_DATA = "coco128.yaml"


# ===================== Calibration =====================
class FrameCalibrationReader(CalibrationDataReader):
    """Feeds preprocessed video frames to ORT quantizer for activation statistics."""
    def __init__(self, blobs, input_name="images"):
        self.blobs = blobs
        self.input_name = input_name
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.blobs):
            return None
        self.idx += 1
        return {self.input_name: self.blobs[self.idx - 1]}

    def rewind(self):
        self.idx = 0


# ===================== Metadata =====================
def copy_metadata(src_path: Path, dst_path: Path):
    """Ultralytics metadata (names, stride, imgsz) lost during quantization — copy back."""
    m_src = onnx.load(str(src_path))
    m_dst = onnx.load(str(dst_path))
    have = {p.key for p in m_dst.metadata_props}
    for p in m_src.metadata_props:
        if p.key not in have:
            m_dst.metadata_props.add(key=p.key, value=p.value)
    onnx.save(m_dst, str(dst_path))


# ===================== Node filtering =====================
def nodes_to_keep_float(model: onnx.ModelProto, scope: str):
    """
    Return node names to EXCLUDE from quantization (keep in float).
    scope:
      - "whole": quantize everything (empty exclude list)
      - "convs": only quantize weighted ops (Conv, Gemm, MatMul...)
      - "head-float": quantize backbone+neck, keep Detect head (decoder) in float
    """
    if scope == "whole":
        return []

    weighted_ops = {"Conv", "ConvTranspose", "Gemm", "MatMul"}

    # Find Detect head module index (last /model.N/)
    idx_matches = [int(m.group(1)) for n in model.graph.node
                   if (m := re.match(r"/model\.(\d+)/", n.name))]
    if not idx_matches:
        return [n.name for n in model.graph.node if n.op_type not in weighted_ops]

    head_idx = max(idx_matches)
    head_prefix = f"/model.{head_idx}/"

    if scope == "convs":
        return [n.name for n in model.graph.node if n.op_type not in weighted_ops]

    # head-float: exclude entire head EXCEPT its internal conv branches (cv2, cv3)
    exclude = []
    for n in model.graph.node:
        if n.name.startswith(head_prefix) and not n.name.startswith(head_prefix + "cv"):
            exclude.append(n.name)
    return exclude


# ===================== Quantization =====================
def int8_static(fp32_path: Path, out_path: Path, calib_blobs, scope="head-float"):
    """Static INT8 PTQ: QDQ format, per-channel weights, U8S8 activations."""
    prep_path = out_path.with_name(out_path.stem + "_prep.onnx")

    # Pre-process: shape inference + graph optimization
    quant_pre_process(str(fp32_path), str(prep_path))

    # Nodes to keep in float
    model = onnx.load(str(prep_path))
    exclude = nodes_to_keep_float(model, scope)

    # Calibration method
    method_map = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }
    calib_method = method_map.get(CALIB_METHOD, CalibrationMethod.MinMax)

    # Static quantization
    quantize_static(
        model_input=str(prep_path),
        model_output=str(out_path),
        calibration_data_reader=FrameCalibrationReader(calib_blobs),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=calib_method,
        nodes_to_exclude=exclude,
        extra_options={'QuantizeBias': False},  # Disable bias quantization (causes DequantizeLinear axis error)
    )

    # Cleanup
    prep_path.unlink(missing_ok=True)
    copy_metadata(fp32_path, out_path)
    return out_path


def int8_dynamic(fp32_path: Path, out_path: Path):
    """Dynamic INT8: weights-only quantization (ConvInteger on CPU needs uint8 weights)."""
    prep_path = out_path.with_name(out_path.stem + "_prep.onnx")
    quant_pre_process(str(fp32_path), str(prep_path))
    quantize_dynamic(
        model_input=str(prep_path),
        model_output=str(out_path),
        weight_type=QuantType.QUInt8,
    )
    prep_path.unlink(missing_ok=True)
    copy_metadata(fp32_path, out_path)
    return out_path


# ===================== Ultralytics Export =====================
def export_ultralytics(fmt: str, dst: Path, **kwargs):
    """Export via Ultralytics, using temp copy to avoid overwriting."""
    dst = Path(dst)
    if dst.exists():
        print(f"  [SKIP] Exists: {dst.name}")
        return dst

    with tempfile.TemporaryDirectory(dir=EXPORT_DIR) as tmp:
        w = Path(tmp) / Path(WEIGHTS).name
        shutil.copy(WEIGHTS, w)
        out = Path(YOLO(str(w)).export(format=fmt, verbose=False, **kwargs))
        shutil.move(str(out), str(dst))
    print(f"  [OK] {fmt.upper()}: {dst.name}")
    return dst


def export_fp32_fixed(dst: Path):
    """Export FP32 with fixed input shape (required for static INT8 quantization)."""
    # opset 13+ required for DequantizeLinear axis attribute (per-channel quantization)
    return export_ultralytics("onnx", dst, opset=13, simplify=True, dynamic=False, half=False, device="cpu")


# ===================== Preprocessing =====================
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
    blob = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)  # [1,3,H,W] RGB float32
    return blob, r, pad


# ===================== Main =====================
def main():
    print("=" * 60)
    print("Lab 1: Export + Proper INT8 Quantization (ORT QDQ)")
    print("=" * 60)

    # 1. FP32 export (dynamic batch for regular use)
    print("\n[1/5] Exporting FP32 ONNX (dynamic)...")
    fp32_dyn_path = export_ultralytics("onnx", EXPORT_DIR / "yolo11n_fp32.onnx",
                                        opset=13, simplify=True, dynamic=True, half=False, device="cpu")

    # 1b. FP32 export (fixed shape for quantization)
    print("\n[1b/5] Exporting FP32 ONNX (fixed shape for quantization)...")
    fp32_path = export_fp32_fixed(EXPORT_DIR / "yolo11n_fp32_fixed.onnx")

    # 2. FP16 export (weights FP16, I/O FP32)
    print("\n[2/5] Exporting FP16 ONNX...")
    fp16_path = export_ultralytics("onnx", EXPORT_DIR / "yolo11n_fp16.onnx",
                                    opset=13, simplify=True, dynamic=True, half=True, device="cpu")

    # 3. Calibration data from video
    print("\n[3/5] Preparing calibration data...")
    video_path = LAB_DIR / "assets" / "sample.mp4"
    if not video_path.exists():
        # Try to find any video
        for ext in ("*.mp4", "*.avi", "*.mov"):
            vids = list(LAB_DIR.rglob(ext))
            if vids:
                video_path = vids[0]
                break

    if not video_path.exists():
        raise FileNotFoundError(f"No calibration video found. Place video at {LAB_DIR}/assets/sample.mp4")

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(total_frames // CALIB_FRAMES, 1)
    calib_blobs = []
    frame_idx = 0

    while len(calib_blobs) < CALIB_FRAMES:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        if frame_idx % stride == 0:
            blob, _, _ = preprocess_frame(frame)
            calib_blobs.append(blob)
        frame_idx += 1
    cap.release()
    print(f"  Collected {len(calib_blobs)} calibration frames from {video_path.name}")

    # 4. INT8 variants
    print("\n[4/5] Quantizing INT8 variants...")
    variants = [
        ("INT8 static: head-float (main)", "head-float"),
        ("INT8 static: convs only", "convs"),
        ("INT8 static: whole graph", "whole"),
        ("INT8 dynamic: weights only", "dynamic"),
    ]

    quant_paths = {}
    for name, scope in variants:
        out_name = f"yolo11n_int8_{scope}.onnx"
        out_path = EXPORT_DIR / out_name
        print(f"  {name}...")
        if scope == "dynamic":
            int8_dynamic(fp32_path, out_path)
        else:
            int8_static(fp32_path, out_path, calib_blobs, scope)
        quant_paths[name] = out_path
        print(f"    -> {out_name} ({file_mb(out_path):.1f} MB)")

    # 5. Verify all models
    print("\n[5/5] Verifying all exports...")
    all_models = [
        ("FP32 (dynamic)", fp32_dyn_path),
        ("FP32 (fixed)", fp32_path),
        ("FP16", fp16_path),
    ] + [(name, path) for name, path in quant_paths.items()]

    for name, path in all_models:
        try:
            verify_model(path)
            print(f"  [OK] {name}: {path.name}")
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")

    print("\n" + "=" * 60)
    print("Export complete! Models in:", EXPORT_DIR)
    for f in sorted(EXPORT_DIR.glob("*.onnx")):
        print(f"  {f.name}: {file_mb(f):.1f} MB")
    print("=" * 60)


def verify_model(onnx_path: Path):
    """Load in ORT, run dummy forward."""
    session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    input_type = session.get_inputs()[0].type

    if 'float16' in input_type.lower():
        dummy = np.random.randn(1, 3, IMGSZ, IMGSZ).astype(np.float16)
    else:
        dummy = np.random.randn(1, 3, IMGSZ, IMGSZ).astype(np.float32)

    outputs = session.run(None, {input_name: dummy})
    return outputs


def file_mb(path: Path):
    return path.stat().st_size / 1e6


if __name__ == "__main__":
    main()