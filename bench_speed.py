# Usage: python bench_speed.py --weights parking_v3_last.pt --source demo_8844.mp4 --zones zones_8844_spots_fixed.json
import argparse, time, statistics as st
import cv2
from ultralytics import YOLO
from vehicle_detection_api import load_zones, compute_zone_crop_box

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="parking_v3_last.pt")
ap.add_argument("--source", default="demo_8844.mp4")
ap.add_argument("--zones", default="zones_8844_spots_fixed.json")
ap.add_argument("--conf", type=float, default=0.15)
ap.add_argument("--updates", type=int, default=120)
ap.add_argument("--warmup", type=int, default=10)
a = ap.parse_args()

model = YOLO(a.weights)
zones = load_zones(a.zones)
cap = cv2.VideoCapture(a.source)
if not cap.isOpened():
    raise SystemExit(f"Could not open video: {a.source}")
crop_ms, upd_ms = [], []
n = 0
while n < a.updates + a.warmup:
    t_upd = time.perf_counter()
    ok, frame = cap.read()
    if not ok:                      # loop the video if it is short
        if n == 0 and cap.get(cv2.CAP_PROP_POS_FRAMES) == 0:
            raise SystemExit(f"No frames could be read from {a.source}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue
    for z in zones:
        x1, y1, x2, y2 = compute_zone_crop_box(z, frame.shape)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        t0 = time.perf_counter()
        model.predict(crop, conf=a.conf, imgsz=640, verbose=False)
        if n >= a.warmup:
            crop_ms.append((time.perf_counter() - t0) * 1000)
    if n >= a.warmup:
        upd_ms.append((time.perf_counter() - t_upd) * 1000)
    n += 1
if not upd_ms or not crop_ms:
    raise SystemExit("No timings collected: check that the zones overlap the video frame.")
print(f"RESULT {a.weights}: zones={len(zones)} updates={len(upd_ms)}")
print(f"RESULT one zone image: mean {st.mean(crop_ms):.1f} ms, sd {st.pstdev(crop_ms):.1f} ms")
print(f"RESULT one update (all zones, incl. decoding): mean {st.mean(upd_ms):.0f} ms, sd {st.pstdev(upd_ms):.0f} ms")
print(f"RESULT updates per second: {1000/st.mean(upd_ms):.2f}")
