"""
TP2 - Pedestrian detector with YOLO (Ultralytics), written in the MOT format.

It replaces the ground-truth labels by real detections: for every image of the sequence,
YOLO finds the boxes of class "person" and we save them in <seq>/det/yolo.txt,
with the same columns as gt.txt / det.txt:
    frame, -1, left, top, width, height, confidence(0-100), -1, -1, -1
Then:  python3 suivi_eval.py --seq <seq> --source yolo

It also turns a video of your own into a sequence folder (<seq>/img1/000001.jpg, ...),
so that the same tracker can be used on it (part 3 of the TP).

Usage:
    python3 detect_yolo.py --seq MOT15/train/PETS09-S2L1
    python3 detect_yolo.py --video ma_video.mp4 --seq MesVideos/croisement --width 960
"""
import argparse
import glob
import os

import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--seq", required=True, help="sequence folder (contains img1/)")
ap.add_argument("--video", default=None, help="optional: video to convert into <seq>/img1 first")
ap.add_argument("--width", type=int, default=0, help="resize the video frames to this width (0 = keep)")
ap.add_argument("--model", default="yolov8n.pt", help="YOLO weights (n = nano, fast; s, m = more accurate)")
ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold (0-1)")
a = ap.parse_args()

img_dir = os.path.join(a.seq, "img1")

# ---------------------------------------------------------------- optional: video -> images
if a.video:
    os.makedirs(img_dir, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n, w, h = 0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.width and frame.shape[1] != a.width:
            frame = cv2.resize(frame, None, fx=a.width / frame.shape[1], fy=a.width / frame.shape[1],
                               interpolation=cv2.INTER_AREA)
        n += 1
        h, w = frame.shape[:2]          # keep the size: the last read returns None
        cv2.imwrite(os.path.join(img_dir, f"{n:06d}.jpg"), frame)
    print(f"{n} frames written to {img_dir} ({fps:.1f} fps)")
    with open(os.path.join(a.seq, "seqinfo.ini"), "w") as f:
        f.write(f"[Sequence]\nname={os.path.basename(a.seq)}\nimDir=img1\nframeRate={fps:.0f}\n"
                f"seqLength={n}\nimWidth={w}\nimHeight={h}\n"
                f"imExt=.jpg\n")

# ---------------------------------------------------------------- detection
images = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
if not images:
    quit(f"No image in {img_dir}")
model = YOLO(a.model)                      # weights are downloaded the first time
os.makedirs(os.path.join(a.seq, "det"), exist_ok=True)
out_path = os.path.join(a.seq, "det", "yolo.txt")

n_boxes = 0
with open(out_path, "w") as f:
    for id_frame, path in enumerate(images, start=1):            # MOT frames start at 1
        res = model.predict(path, classes=[0], conf=a.conf, verbose=False)[0]   # class 0 = person
        for (x1, y1, x2, y2), c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
            f.write(f"{id_frame},-1,{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{100 * c:.1f},-1,-1,-1\n")
            n_boxes += 1
        if id_frame % 100 == 0:
            print(f"  {id_frame}/{len(images)} images")

print(f"{n_boxes} person boxes in {len(images)} images -> {out_path}")
