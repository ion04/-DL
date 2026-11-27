#!/usr/bin/env python3
"""
Lab 1: YOLO Baseline Inference
- Load YOLO11n (nano) model
- Run on sample image
- Run on sample video (downloaded)
"""
import cv2
import requests
import os
from pathlib import Path
from ultralytics import YOLO

ASSETS_DIR = Path(__file__).parent / "assets"
ASSETS_DIR.mkdir(exist_ok=True)

SAMPLE_IMAGE_URL = "https://ultralytics.com/assets/bus.jpg"
SAMPLE_VIDEO_URL = "https://ultralytics.com/assets/small.mp4"  

def download_file(url: str, dest: Path) -> Path:
    if dest.exists():
        print(f"[OK] Already exists: {dest.name}")
        return dest
    print(f"[DOWNLOAD] Downloading {dest.name}...")
    resp = requests.get(url, timeout=30, stream=True)
    resp.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"[OK] Saved: {dest}")
    return dest

def main():
    print("=" * 50)
    print("Lab 1: YOLO11n Baseline Inference")
    print("=" * 50)

    # 1. Load model (auto-downloads yolo11n.pt on first run)
    print("\n[MODEL] Loading YOLO11n model...")
    model = YOLO("yolo11n.pt")
    print(f"[OK] Model loaded: {model.model.yaml.get('nc', '?')} classes")

    # 2. Download sample image
    img_path = download_file(SAMPLE_IMAGE_URL, ASSETS_DIR / "bus.jpg")

    # 3. Inference on image
    print("\n[IMAGE] Running inference on image...")
    results = model(str(img_path), verbose=False)
    r = results[0]
    print(f"  Detected {len(r.boxes)} objects")
    for box in r.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        name = model.names[cls_id]
        print(f"    {name}: {conf:.2f}")

    # Save annotated image
    out_img = ASSETS_DIR / "bus_detected.jpg"
    r.save(filename=str(out_img))
    print(f"[OK] Annotated image saved: {out_img}")

    # 4. Try to download sample video
    video_path = ASSETS_DIR / "sample.mp4"
    try:
        download_file(SAMPLE_VIDEO_URL, video_path)
    except Exception as e:
        print(f"[WARN] Could not download sample video: {e}")
        print("  Creating synthetic test video from image...")
        # Create a 5-second video from the bus image
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(video_path), fourcc, 10, (w, h))
        for _ in range(50):  # 5 seconds at 10 FPS
            writer.write(img)
        writer.release()
        print(f"[OK] Created synthetic video: {video_path}")

    # 5. Inference on video 
    print("\n[VIDEO] Running inference on video (streaming)...")
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"  Video: {total_frames} frames @ {fps:.1f} FPS")

    frame_count = 0
    total_detections = 0

    for result in model(str(video_path), stream=True, verbose=False):
        frame_count += 1
        total_detections += len(result.boxes)
        if frame_count % 10 == 0:
            print(f"  Frame {frame_count}/{total_frames}: {len(result.boxes)} detections")

    cap.release()
    print(f"\n[OK] Video processing complete:")
    print(f"  Frames processed: {frame_count}")
    print(f"  Total detections: {total_detections}")
    print(f"  Avg detections/frame: {total_detections/frame_count:.1f}")

    print("\n" + "=" * 50)
    print("Baseline inference DONE")
    print("=" * 50)

if __name__ == "__main__":
    main()