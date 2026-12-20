"""
TP2 - Multiple object tracking with a Kalman filter (L42 Project code, adapted).

The tracking logic is the professor's (suivi_multiple.py): one Kalman filter per person,
greedy association on the (squared) distance between predictions and detections,
a new track for every unmatched detection, deletion when the prediction leaves the image.

Additions:
  1. choice of the detector:  --source gt   (ground-truth labels, a "perfect detector")
                              --source det  (public detections provided with MOT15)
                              --source yolo (YOLO pedestrian detector, see detect_yolo.py)
  2. NumPy 2 fixes and the frame-index fix (MOT files number frames from 1)
  3. optional deletion of tracks unmatched for --max-age frames (0 = original behaviour)
  4. the tracking video is saved (results/<name>.mp4) and the tracks are written in the
     MOT format (results/<name>.txt)
  5. evaluation against gt.txt with py-motmetrics (MOTA, IDF1, ID switches, ...)

Usage:
    python3 suivi_eval.py --source gt
    python3 suivi_eval.py --source det --conf 0
    python3 suivi_eval.py --source yolo --max-age 10
"""
import argparse
import glob
import os

import cv2
import numpy as np

from KalmanFilter import KalmanFilter

# ------------------------------------------------------------------ arguments
ap = argparse.ArgumentParser()
ap.add_argument("--seq", default="MOT15/train/PETS09-S2L1", help="sequence folder")
ap.add_argument("--source", default="gt", choices=["gt", "det", "yolo"], help="detections used")
ap.add_argument("--conf", type=float, default=0.0, help="min confidence of a detection (det/yolo)")
ap.add_argument("--dist", type=float, default=500, help="max squared distance for a match")
ap.add_argument("--max-age", type=int, default=0, help="delete a track unmatched for N frames (0 = never)")
ap.add_argument("--tie-bug", action="store_true", help="reproduce the original association with ties")
ap.add_argument("--show", action="store_true", help="display the video while tracking")
ap.add_argument("--name", default=None, help="name of the output files")
a = ap.parse_args()

dir_images = os.path.join(a.seq, "img1")
fichier_gt = os.path.join(a.seq, "gt", "gt.txt")
fichier_det = {"gt": fichier_gt,
               "det": os.path.join(a.seq, "det", "det.txt"),
               "yolo": os.path.join(a.seq, "det", "yolo.txt")}[a.source]
name = a.name or (f"{os.path.basename(a.seq)}_{a.source}_conf{a.conf:g}_age{a.max_age}"
                  + (f"_dist{a.dist:g}" if a.dist != 500 else "") + ("_tiebug" if a.tie_bug else ""))
os.makedirs("results", exist_ok=True)

fps = 7
ini = os.path.join(a.seq, "seqinfo.ini")
if os.path.exists(ini):
    for line in open(ini):
        if line.startswith("frameRate="):
            fps = float(line.split("=")[1])

for f in [dir_images, fichier_det]:
    if not os.path.exists(f):
        quit(f"Missing: {f}")

# Detections: one line per box -> frame, id, left, top, width, height, confidence, ...
data = np.genfromtxt(fichier_det, delimiter=",", ndmin=2)
data = data[data[:, 6] >= a.conf]                 # gt: confidence 0 = boxes to ignore

# ------------------------------------------------------------------ tracker state
objets_points = []      # last predicted [x, y, w, h] of each track, shape (4, 1)
objets_id = []          # ID of each track
objets_KF = []          # Kalman filter of each track
objets_historique = []  # past positions (trajectory)
objets_age = []         # number of consecutive frames without a matched detection


def distance(point, liste_points):
    """Squared distance between one detection [x, y, w, h] and every track."""
    return [np.sum(np.power(p - np.expand_dims(point, axis=-1), 2)) for p in liste_points]


# ------------------------------------------------------------------ main loop
images = sorted(glob.glob(os.path.join(dir_images, "*.jpg")))
h0, w0 = cv2.imread(images[0]).shape[:2]
video = cv2.VideoWriter(f"results/{name}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w0, h0))
mot_lines = []          # tracker output in the MOT format, for the evaluation
id_objet = 0
nb_created = 0

for id_frame, image in enumerate(images, start=1):     # MOT frames start at 1
    frame = cv2.imread(image)

    # 1. Prediction of every track
    for i in range(len(objets_points)):
        etat = np.array(objets_KF[i].predict(), dtype=np.int32)
        objets_points[i] = np.array([etat[0], etat[1], etat[4], etat[5]])
        objets_historique[i].append([etat[0, 0], etat[1, 0]])
        objets_age[i] += 1

    # 2. Detections of this frame: centre + size
    points = []
    for d in data[data[:, 0] == id_frame]:
        xm, ym = int(d[2] + d[4] / 2), int(d[3] + d[5] / 2)
        cv2.circle(frame, (xm, ym), 2, (0, 255, 0), 2)
        points.append([xm, ym, int(d[4]), int(d[5])])

    # 3. Greedy association: smallest distance first
    nouveaux_objets = np.ones(len(points))
    matched = set()
    if len(objets_points) and len(points):
        tab = np.array([distance(p, objets_points) for p in points])
        for d in np.sort(tab, axis=None):
            if d > a.dist:
                break
            id1, id2 = np.where(tab == d)
            if not len(id1):
                continue
            if a.tie_bug:
                # Original code: when several pairs have the SAME distance (frequent: distance 0),
                # all their rows/columns are masked but only the first pair is updated.
                rows, cols = id1, id2
            else:
                # Fix: handle one pair at a time; the other tied pairs come next in the loop
                rows, cols = id1[:1], id2[:1]
            tab[rows, :] = a.dist + 1
            tab[:, cols] = a.dist + 1
            objets_KF[id2[0]].update(np.expand_dims(points[id1[0]], axis=-1))
            objets_age[id2[0]] = 0
            nouveaux_objets[rows] = 0
            matched.add(id2[0])

    # 4. New track for every unmatched detection
    for k in range(len(points)):
        if nouveaux_objets[k]:
            p = points[k]
            objets_points.append(np.array(p).reshape(4, 1))
            objets_KF.append(KalmanFilter(0.5, [p[0], p[1]], [p[2], p[3]]))
            objets_id.append(id_objet)
            objets_historique.append([])
            objets_age.append(0)
            matched.add(len(objets_KF) - 1)
            id_objet += 1
            nb_created += 1

    # Output + display of the tracks that have a detection in this frame
    for i in sorted(matched):
        e = np.asarray(objets_KF[i].E).ravel()
        x, y, w, h = e[0], e[1], e[4], e[5]
        mot_lines.append([id_frame, objets_id[i], x - w / 2, y - h / 2, w, h, 1, -1, -1, -1])
        cv2.rectangle(frame, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), (0, 0, 255), 2)
        cv2.arrowedLine(frame, (int(x), int(y)), (int(x + 3 * e[2]), int(y + 3 * e[3])), (0, 0, 255), 2, tipLength=0.2)
        cv2.putText(frame, f"ID{objets_id[i]}", (int(x - w / 2), int(y - h / 2) - 4),
                    cv2.FONT_HERSHEY_PLAIN, 1.5, (255, 0, 0), 2)

    # 5. Deletion: prediction outside the image (original rule) or too long without detection
    to_delete = []
    for i in range(len(objets_points)):
        x, y = np.ravel(objets_points[i])[:2]
        outside = x < -100 or y < -100 or x > frame.shape[1] + 100 or y > frame.shape[0] + 100
        too_old = a.max_age > 0 and objets_age[i] > a.max_age
        if outside or too_old:
            to_delete.append(i)
    for i in sorted(to_delete, reverse=True):
        for lst in (objets_points, objets_KF, objets_id, objets_historique, objets_age):
            del lst[i]

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (100, 100, 100), cv2.FILLED)
    cv2.putText(frame, f"Frame {id_frame:03d}  detections {len(points)}  filters {len(objets_points)}"
                       f"  source {a.source}", (10, 20), cv2.FONT_HERSHEY_PLAIN, 1.2, (255, 255, 255), 1)
    video.write(frame)
    if a.show:
        cv2.imshow("frame", frame)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

video.release()
cv2.destroyAllWindows()
np.savetxt(f"results/{name}.txt", np.array(mot_lines), delimiter=",",
           fmt=["%d", "%d", "%.1f", "%.1f", "%.1f", "%.1f", "%d", "%d", "%d", "%d"])
print(f"Saved results/{name}.mp4 and results/{name}.txt  ({nb_created} tracks created)")

# ------------------------------------------------------------------ evaluation
if not os.path.exists(fichier_gt):          # own videos: no annotation, so no score
    quit("No gt.txt for this sequence: qualitative evaluation only (watch the video).")
if not hasattr(np, "asfarray"):            # motmetrics 1.4 still uses np.asfarray, removed in NumPy 2
    np.asfarray = lambda x, dtype=float: np.asarray(x, dtype=dtype)
import motmetrics as mm

gt = mm.io.loadtxt(fichier_gt, fmt="mot15-2D", min_confidence=1)
ts = mm.io.loadtxt(f"results/{name}.txt", fmt="mot15-2D")
acc = mm.utils.compare_to_groundtruth(gt, ts, "iou", distth=0.5)   # match if IoU >= 0.5
mh = mm.metrics.create()
summary = mh.compute(acc, metrics=["num_frames", "mota", "idf1", "num_switches", "num_false_positives",
                                   "num_misses", "mostly_tracked", "mostly_lost", "num_fragmentations"],
                     name=name)
print(mm.io.render_summary(summary, formatters=mh.formatters, namemap={
    "num_frames": "Frames", "mota": "MOTA", "idf1": "IDF1", "num_switches": "IDsw",
    "num_false_positives": "FP", "num_misses": "FN", "mostly_tracked": "MT",
    "mostly_lost": "ML", "num_fragmentations": "Frag"}))
summary.to_csv(f"results/{name}_scores.csv")
