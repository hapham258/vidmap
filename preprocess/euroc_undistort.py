import argparse
from pathlib import Path
import cv2
import yaml
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", type=Path, required=True)
parser.add_argument("--seq", type=str, required=True)
parser.add_argument("--out_dir", type=Path, required=True)
args = parser.parse_args()

cam_dir = args.data_dir / args.seq / "mav0" / "cam0"
input_dir = cam_dir / "data"
args.out_dir.mkdir(parents=True, exist_ok=True)

with open(cam_dir / "sensor.yaml") as f:
    calib = yaml.safe_load(f)
w, h = calib["resolution"]
fu, fv, cu, cv = calib["intrinsics"]
D = np.array(calib["distortion_coefficients"], dtype=np.float64)
K = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1]], dtype=np.float64)
assert calib["camera_model"] == "pinhole"
assert calib["distortion_model"] == "radial-tangential"
assert len(D) == 4
K_new, roi = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha=0)

print("Original intrinsics:")
print(f"fx={fu:.9f}, fy={fv:.9f}, cx={cu:.9f}, cy={cv:.9f}")
print("Distortion coefficients:")
print(f"k1={D[0]:.9f}, k2={D[1]:.9f}, p1={D[2]:.9f}, p2={D[3]:.9f}")
print("New intrinsics:")
print(f"fx={K_new[0,0]:.9f}, fy={K_new[1,1]:.9f}, cx={K_new[0,2]:.9f}, cy={K_new[1,2]:.9f}")
print("K_new:")
print(K_new)
print(f"Resolution: {w} x {h}")
print(f"ROI: {roi}")

print("-------------------------------------------------------------------")
images = sorted(input_dir.glob("*.png"))
for i, path in enumerate(images):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    undistorted = cv2.undistort(img, K, D, None, K_new)
    cv2.imwrite(str(args.out_dir / path.name), undistorted)
    if i % 100 == 0:
        print(f"{i}/{len(images)}")

print(f"Done: {len(images)} images")
