#!/usr/bin/env python3
"""
Lab 1: Model Export & Quantization
- Export to ONNX (FP32, FP16)
- Export to INT8 (PTQ with calibration)
- Verify exports load correctly
"""
import os
import shutil
import torch
import onnx
import onnxruntime as ort
import numpy as np
from pathlib import Path
from ultralytics import YOLO

LAB_DIR = Path(__file__).parent
EXPORT_DIR = LAB_DIR / "exports"
EXPORT_DIR.mkdir(exist_ok=True)

def safe_move(src, dst):
    """Safely move file, handling Windows cross-device rename issues"""
    src = Path(src)
    dst = Path(dst)
    if src.exists():
        if dst.exists():
            dst.unlink()
        shutil.move(str(src), str(dst))

def export_onnx_fp32():
    print("\n[EXPORT] Exporting to ONNX FP32...")
    model = YOLO("yolo11n.pt")
    path = model.export(
        format="onnx",
        opset=12,
        simplify=True,
        dynamic=True,  # dynamic batch axis
        half=False,
        device="cpu"
    )
    safe_move(path, EXPORT_DIR / "yolo11n_fp32.onnx")
    dst = EXPORT_DIR / "yolo11n_fp32.onnx"
    print(f"[OK] ONNX FP32: {dst}")
    return str(dst)

def export_onnx_fp16():
    print("\n[EXPORT] Exporting to ONNX FP16...")
    model = YOLO("yolo11n.pt")
    path = model.export(
        format="onnx",
        opset=12,
        simplify=True,
        dynamic=True,  # dynamic batch axis
        half=True,
        device="cpu"
    )
    safe_move(path, EXPORT_DIR / "yolo11n_fp16.onnx")
    dst = EXPORT_DIR / "yolo11n_fp16.onnx"
    print(f"[OK] ONNX FP16: {dst}")
    return str(dst)

def export_onnx_int8():
    print("\n[EXPORT] Exporting to ONNX INT8 (PTQ)...")
    print("  Note: Requires calibration dataset (using COCO128 subset)")
    print("  Note: INT8 static PTQ requires fixed input shape (dynamic=False)")
    model = YOLO("yolo11n.pt")
    path = model.export(
        format="onnx",
        opset=12,
        simplify=True,
        dynamic=False,  # INT8 static PTQ requires fixed input shape
        half=False,
        int8=True,
        device="cpu",
        data="coco128.yaml"
    )
    safe_move(path, EXPORT_DIR / "yolo11n_int8.onnx")
    dst = EXPORT_DIR / "yolo11n_int8.onnx"
    print(f"[OK] ONNX INT8: {dst}")
    return str(dst)

def verify_onnx_model(onnx_path: str):
    import onnxruntime as ort
    import numpy as np

    print(f"\n[VERIFY] Verifying: {onnx_path}")
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print(f"  [OK] ONNX structure valid")

    session = ort.InferenceSession(onnx_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    input_type = session.get_inputs()[0].type
    print(f"  [OK] ONNX Runtime loaded (providers: {session.get_providers()})")
    print(f"  Input: {input_name} {input_shape} {input_type}")

    # Determine input dtype from model (FP16 models need float16 input)
    if 'float16' in input_type.lower() or 'tensor(float16)' in input_type.lower():
        dummy = np.random.randn(1, 3, 640, 640).astype(np.float16)
        print(f"  Using FP16 input for FP16 model")
    else:
        dummy = np.random.randn(1, 3, 640, 640).astype(np.float32)
    
    outputs = session.run(None, {input_name: dummy})
    print(f"  [OK] Forward pass OK, output shapes: {[o.shape for o in outputs]}")
    return True

def main():
    print("=" * 50)
    print("Lab 1: Model Export & Quantization")
    print("=" * 50)

    fp32_path = export_onnx_fp32()
    fp16_path = export_onnx_fp16()
    int8_path = export_onnx_int8()

    print("\n" + "=" * 50)
    print("Verifying exports...")
    for path in [fp32_path, fp16_path, int8_path]:
        try:
            verify_onnx_model(path)
        except Exception as e:
            print(f"  [ERROR] Verification failed: {e}")

    print("\n" + "=" * 50)
    print("Export complete! Models in:", EXPORT_DIR)
    for f in EXPORT_DIR.glob("*.onnx"):
        size_mb = f.stat().st_size / (1024*1024)
        print(f"  {f.name}: {size_mb:.1f} MB")
    print("=" * 50)

if __name__ == "__main__":
    main()