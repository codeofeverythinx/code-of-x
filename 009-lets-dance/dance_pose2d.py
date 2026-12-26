# the dancer's 2D joints, frame by frame (YOLO pose, COCO 17 points)
# usage: python dance_pose2d.py <clip.mp4> start_s end_s
import sys, subprocess, json
from pathlib import Path
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).parent
clip, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
st = json.loads(subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
     "stream=width,height,r_frame_rate", "-of", "json", clip],
    capture_output=True, text=True).stdout)["streams"][0]
W, H = st["width"], st["height"]
raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-to", str(t1), "-i", clip,
                      "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
model = YOLO(str(ROOT / "mocap/yolo/yolo11x-pose.pt"))

kp = np.full((len(frames), 17, 3), np.nan)
box = np.full((len(frames), 4), np.nan)
last = np.array([W / 2, H / 2])
for i, fr in enumerate(frames):
    big = np.ascontiguousarray(np.repeat(np.repeat(fr, 2, 0), 2, 1))   # the dancer is small
    r = model.predict(big, imgsz=960, conf=0.05, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        continue
    b = r.boxes.xyxy.cpu().numpy() / 2
    c = r.boxes.conf.cpu().numpy()
    mid = (b[:, :2] + b[:, 2:]) / 2
    # the dancer: confident and close to where they were a moment ago
    score = c - np.linalg.norm(mid - last, axis=1) / W
    j = int(np.argmax(score))
    k = r.keypoints.data.cpu().numpy()[j]
    kp[i] = np.c_[k[:, :2] / 2, k[:, 2]]
    box[i] = b[j]
    last = mid[j]
    if i % 150 == 0:
        print(i, "/", len(frames), flush=True)

np.savez(ROOT / "cikti/dance_pose2d.npz", kp=kp, box=box, fps=30.0, t0=t0, W=W, H=H)
print("saved", np.isfinite(kp[:, 0, 0]).sum(), "of", len(frames))
