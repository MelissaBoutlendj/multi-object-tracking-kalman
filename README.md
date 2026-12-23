# Multi-object tracking with a Kalman filter

Tracking several pedestrians in a video with one **Kalman filter per person** (constant-velocity model)
and a **greedy association** between predictions and detections. Course: *Video Sequence Analysis*,
Master 2 Vision and Machine Intelligence (Université Paris Cité), TP 2.

The experiments compare three detectors feeding the same tracker:

1. the **ground-truth labels** (a perfect detector),
2. the **public detections** provided with MOT15 (`det.txt`),
3. a **YOLOv8** pedestrian detector.

## Files

| File | Role |
| --- | --- |
| `suivi_multiple.py`, `KalmanFilter.py`, `affiche_video_label.py` | Original code (L42 Project tutorial, Unix/OpenCV 4 version provided by the course) |
| `suivi_multiple_v2.py` | Original code with the NumPy 2 and frame-index fixes |
| `suivi_eval.py` | Same tracker + choice of detector, saved video, MOT output and evaluation (MOTA, IDF1, ID switches) |
| `detect_yolo.py` | YOLOv8 person detector written in the MOT format; also converts a video into a sequence |
| `MOT15/train/PETS09-S2L1/` | Annotations (`gt/gt.txt`) and detections (`det/`); images not included |
| `results/` | Tracker outputs (MOT format) and scores (`*_scores.csv`) |

## Fixes made to the original code

- **NumPy 2**: `int()` no longer accepts a one-element array, so `etat[k]` became `etat[k, 0]`.
- **Frame index**: MOT files number frames from 1, the loop counted from 0, so the labels of image *n* were used on image *n + 1*.
- **Association with ties**: when several pairs had exactly the same distance (often 0 with perfect detections), all of them were masked but only the first one was updated, so detections were lost. Fixing it raises MOTA from 66.9 % to 96.1 % with the ground truth (option `--tie-bug` reproduces the original behaviour).
- **Ghost tracks**: a track was deleted only when its prediction left the image; option `--max-age N` deletes a track unmatched for N frames.

## Results on PETS09-S2L1 (795 frames, 19 people)

| Detector and settings | MOTA | IDF1 | ID switches | FP | FN |
| --- | --- | --- | --- | --- | --- |
| Ground truth, original association | 66.9 % | 80.8 % | 0 | 122 | 1358 |
| Ground truth, fixed association | 96.1 % | 98.1 % | 0 | 174 | 0 |
| MOT15 public detections | 47.2 % | 28.6 % | 440 | 1513 | 412 |
| YOLOv8n, original settings | 77.5 % | 69.6 % | 77 | 578 | 353 |
| YOLOv8n, confidence ≥ 50 %, max-age 10, distance 2000 | 79.6 % | 84.4 % | 20 | 466 | 426 |

## Other videos (same settings: YOLOv8n, confidence ≥ 50 %, max-age 10, distance 2000)

| Sequence | Frames, fps | People | MOTA | IDF1 | ID switches | Tracks created |
| --- | --- | --- | --- | --- | --- | --- |
| TUD-Stadtmitte (MOT15, labels available) | 179, 25 fps | 10 | 80.7 % | 80.5 % | 7 | 21 |
| TUD-Crossing (MOT15 test, no labels) | 201, 25 fps | 13 | – | – | – | 21 |
| My own street video (hand-held phone) | 460, 30 fps | 3–4 | – | – | – | 11 |

On my own video, small and partly hidden people are often missed by YOLO, and a person who is not detected for more than `max-age` frames comes back with a new ID. `max-age` is counted in frames, so it should be adapted to the frame rate (10 frames = 1.4 s at 7 fps, but only 0.33 s at 30 fps).

## How to run

```bash
pip install opencv-python numpy motmetrics ultralytics

# Ground truth as detector (with and without the original association bug)
python3 suivi_eval.py --source gt
python3 suivi_eval.py --source gt --tie-bug

# YOLO: detect people, then track
python3 detect_yolo.py --seq MOT15/train/PETS09-S2L1
python3 suivi_eval.py --source yolo --conf 50 --max-age 10 --dist 2000

# Own video: convert, detect, track (no ground truth, so no score)
python3 detect_yolo.py --video my_video.mp4 --seq MyVideos/crossing --width 960
python3 suivi_eval.py --seq MyVideos/crossing --source yolo --conf 50 --max-age 10 --dist 2000
```

The images of PETS09-S2L1 are part of the [MOTChallenge MOT15](https://motchallenge.net/data/MOT15/) dataset and are not stored here.

## Credits

- Tracking code: L42 Project YouTube tutorial on Kalman filters (multiple object tracking), Unix/OpenCV 4 version provided by N. Loménie.
- Dataset: L. Leal-Taixé, A. Milan, I. Reid, S. Roth, K. Schindler, *MOTChallenge 2015: Towards a Benchmark for Multi-Target Tracking*, arXiv:1504.01942, 2015.
- Evaluation: [py-motmetrics](https://github.com/cheind/py-motmetrics).
- Detector: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
