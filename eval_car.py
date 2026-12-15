# Usage: python eval_car.py holdout_final\holdout.yaml parking_yolo26n.pt parking_v2_last.pt parking_v3_last.pt
from ultralytics import YOLO
import sys
if len(sys.argv) < 3:
    sys.exit("Usage: python eval_car.py DATA.yaml WEIGHTS.pt [MORE.pt ...]")
data = sys.argv[1]
for w in sys.argv[2:]:
    m = YOLO(w)
    r = m.val(data=data, conf=0.001, verbose=False, plots=False)
    b = r.box
    # look up the 'car' class by name instead of assuming it is index 0
    car_id = next((i for i, n in r.names.items() if n == "car"), None)
    if car_id is None or car_id not in list(b.ap_class_index):
        print(f"RESULT {w}: no 'car' class found in validation results")
        continue
    k = list(b.ap_class_index).index(car_id)
    print(f"RESULT {w}: car P={b.p[k]:.3f} R={b.r[k]:.3f} mAP50={b.ap50[k]:.3f} mAP50-95={b.ap[k]:.3f}")
