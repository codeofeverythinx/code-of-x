# the dancer's 2D joints again, with ViTPose: a crop around the dancer, every frame
# needs cikti/dance_pose2d.npz (the boxes). usage: python dance_vitpose.py <clip> t0 t1
import sys, subprocess
from pathlib import Path
import numpy as np
import torch
from transformers import AutoProcessor, VitPoseForPoseEstimation

ROOT = Path(__file__).parent
clip, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
NAME = "usyd-community/vitpose-plus-huge"
d = np.load(ROOT / "cikti/dance_pose2d.npz")
box = d["box"].copy()
W, H = int(d["W"]), int(d["H"])
raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-to", str(t1), "-i", clip,
                      "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)

# fill the frames without a box from the nearest ones, then widen it: arms go overhead
ok = np.isfinite(box[:, 0])
idx = np.arange(len(box))
for k in range(4):
    box[:, k] = np.interp(idx, idx[ok], box[ok, k])
c = (box[:, :2] + box[:, 2:]) / 2
s = (box[:, 2:] - box[:, :2]) * [1.5, 1.35]
box = np.c_[c - s / 2, s]                       # x, y, w, h (COCO)

dev = "cuda"
proc = AutoProcessor.from_pretrained(NAME)
model = VitPoseForPoseEstimation.from_pretrained(NAME, torch_dtype=torch.float16).to(dev)
kp = np.full((len(frames), 17, 3), np.nan)
for i, fr in enumerate(frames):
    inp = proc(fr, boxes=[[box[i]]], return_tensors="pt").to(dev)
    inp["pixel_values"] = inp["pixel_values"].half()
    with torch.no_grad():
        out = model(**inp, dataset_index=torch.tensor([0], device=dev))
    out.heatmaps = out.heatmaps.float()
    r = proc.post_process_pose_estimation(out, boxes=[[box[i]]])[0][0]
    kp[i] = np.c_[r["keypoints"].float().cpu().numpy(), r["scores"].float().cpu().numpy()]
    if i % 200 == 0:
        print(i, "/", len(frames), flush=True)
np.savez(ROOT / "cikti/dance_vitpose.npz", kp=kp, box=box, fps=30.0, t0=t0, W=W, H=H)
print("saved")
