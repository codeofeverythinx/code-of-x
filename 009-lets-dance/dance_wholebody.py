# whole-body joints (RTMW, 133 points: body, feet, face, hands) in the same boxes
# needs cikti/dance_vitpose.npz (boxes). usage: python dance_wholebody.py <clip> t0 t1
import sys, subprocess
from pathlib import Path
import numpy as np
from rtmlib import RTMPose

ROOT = Path(__file__).parent
clip, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
d = np.load(ROOT / "cikti/dance_vitpose.npz")
box = d["box"]                                   # x, y, w, h
W, H = int(d["W"]), int(d["H"])
raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-to", str(t1), "-i", clip,
                      "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"
       "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip")
model = RTMPose(URL, model_input_size=(288, 384), backend="onnxruntime", device="cpu")
kp = np.full((len(frames), 133, 3), np.nan)
for i, fr in enumerate(frames):
    x, y, w, h = box[i]
    k, s = model(np.ascontiguousarray(fr), bboxes=[[x, y, x + w, y + h]])
    kp[i] = np.c_[k[0], s[0]]
    if i % 200 == 0:
        print(i, "/", len(frames), flush=True)
np.savez(ROOT / "cikti/dance_wholebody.npz", kp=kp, fps=30.0, t0=t0)
print("saved")
