"""Score the runs from run_models.py against references built from agreement between models.

    python bench/score_models.py outputs/bench/runs     -> prints tables; writes scores.json next to runs/

People reference: a person counts if 2 of the 3 biggest models (YOLO11-l, YOLO11-x, YOLO26-m
at 1280 px) find them, so those three are favoured. Ball reference: all models' ball
detections joined into moving paths (vbcv.landing.link_track), checked by eye.
"""
import glob, json, os, pickle, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vbcv.landing import BallPoint, link_track  # noqa: E402

OUT = sys.argv[1]
runs = {}
for p in glob.glob(f"{OUT}/*.pkl"):
    clip, model, size = os.path.basename(p)[:-4].split("__")
    runs[(clip, model, int(size))] = pickle.load(open(p, "rb"))
clips = sorted({k[0] for k in runs})
REF_PEOPLE = [("yolo11x", 1280), ("yolo11l", 1280), ("yolo26m", 1280)]
SMALL_PX = 90      # people shorter than this (far court) are "far"
PERSON_CONF = 0.25  # the runner's default
BALL_CONF = 0.10
BALL_NEAR_PX = 20


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def greedy(a, b, thr=0.5):
    """number of matches between box sets a, b (IoU >= thr), greedy by IoU."""
    if not len(a) or not len(b):
        return [], 0
    m = iou(a, b); pairs = []
    while True:
        i, j = np.unravel_index(np.argmax(m), m.shape)
        if m[i, j] < thr:
            break
        pairs.append((i, j)); m[i, :] = -1; m[:, j] = -1
    return pairs, len(pairs)


# ------------------------------------------------------------------ reference people
ref_people = {}
for clip in clips:
    if not all((clip, m, s) in runs for m, s in REF_PEOPLE):
        continue
    n = runs[(clip, *REF_PEOPLE[0])]["n"]
    frames = []
    for f in range(n):
        sets = [runs[(clip, m, s)]["frames"][f]["person"] for m, s in REF_PEOPLE]
        sets = [x[x[:, 4] >= 0.35, :4] for x in sets]
        base, votes = list(sets[0]), [1] * len(sets[0])
        for other in sets[1:]:
            pairs, _ = greedy(np.array(base).reshape(-1, 4), other)
            matched = {j for _, j in pairs}
            for i, _ in pairs:
                votes[i] += 1
            for j in range(len(other)):
                if j not in matched:
                    base.append(other[j]); votes.append(1)
        frames.append(np.array([b for b, v in zip(base, votes) if v >= 2]).reshape(-1, 4))
    ref_people[clip] = frames

# ------------------------------------------------------------------ reference ball path
ref_ball = {}
for clip in clips:
    pts = []
    for (c, m, s), r in runs.items():
        if c != clip or m.endswith("pose"):
            continue
        for f, rec in enumerate(r["frames"]):
            for x1, y1, x2, y2, cf in rec["ball"]:
                if cf >= BALL_CONF:
                    pts.append(BallPoint(f, (x1 + x2) / 2, y2, cf))
    # many models see the same ball: keep one point per frame per 15 px cell (highest score)
    best = {}
    for p in pts:
        k = (p.frame, round(p.x / 15), round(p.bottom / 15))
        if k not in best or p.score > best[k].score:
            best[k] = p
    paths = link_track(best.values(), max_jump_px=90)
    ref = {}
    for path in paths:
        for p in path:
            ref[p.frame] = (p.x, p.bottom)
    ref_ball[clip] = ref

# ------------------------------------------------------------------ score every run
scores = []
for (clip, model, size), r in sorted(runs.items()):
    row = {"clip": clip, "model": model, "imgsz": size, "ms": round(r["ms"], 1), "fps": round(1000 / r["ms"], 1)}
    if clip in ref_people:
        tp = n_ref = n_det = 0; far_tp = far_ref = 0
        for f, rec in enumerate(r["frames"]):
            ref = ref_people[clip][f]; det = rec["person"]; det = det[det[:, 4] >= PERSON_CONF, :4]
            pairs, k = greedy(ref, det)
            tp += k; n_ref += len(ref); n_det += len(det)
            far = (ref[:, 3] - ref[:, 1]) < SMALL_PX
            far_ref += int(far.sum()); far_tp += sum(1 for i, _ in pairs if far[i])
        row.update(people_recall=round(tp / max(n_ref, 1), 3), people_extra_per_frame=round((n_det - tp) / r["n"], 2),
                   far_recall=round(far_tp / max(far_ref, 1), 3), far_share=round(far_ref / max(n_ref, 1), 3))
    if not model.endswith("pose"):
        ref = ref_ball[clip]; found = stray = total = 0
        for f, rec in enumerate(r["frames"]):
            b = rec["ball"]; b = b[b[:, 4] >= BALL_CONF]
            c = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]] if len(b) else np.zeros((0, 2))
            total += len(c)
            if f in ref and len(c):
                d = np.hypot(c[:, 0] - ref[f][0], c[:, 1] - ref[f][1])
                found += int((d <= BALL_NEAR_PX).any()); stray += int((d > BALL_NEAR_PX).sum())
            else:
                stray += len(c)
        row.update(ball_found=round(found / max(len(ref), 1), 3), ball_stray_per_frame=round(stray / r["n"], 2),
                   ref_ball_frames=len(ref))
    else:
        tot = ankles = wrists = 0
        for rec in r["frames"]:
            k = rec.get("kpts")
            if k is None:
                continue
            boxes = rec["person"]; keep = boxes[:, 4] >= PERSON_CONF
            k = k[keep]; tot += len(k)
            ankles += int((k[:, 15:17, 2] >= 0.5).all(1).sum()); wrists += int((k[:, 9:11, 2] >= 0.5).all(1).sum())
        row.update(both_ankles=round(ankles / max(tot, 1), 3), both_wrists=round(wrists / max(tot, 1), 3))
    scores.append(row)

json.dump({"scores": scores, "ref_people_per_frame": {c: round(float(np.mean([len(x) for x in v])), 1) for c, v in ref_people.items()},
           "ref_ball_frames": {c: len(v) for c, v in ref_ball.items()},
           "n_frames": {c: runs[(c, "yolo11n", 640)]["n"] for c in clips if (c, "yolo11n", 640) in runs}},
          open(f"{OUT}/../scores.json", "w"), indent=1)
pickle.dump({"ref_people": ref_people, "ref_ball": ref_ball}, open(f"{OUT}/../refs.pkl", "wb"))

for clip in clips:
    print(f"\n== {clip}: frames {runs.get((clip,'yolo11n',640),{}).get('n')}, ref people/frame "
          f"{np.mean([len(x) for x in ref_people.get(clip, [[]])]):.1f}, ref ball frames {len(ref_ball[clip])}")
    print(f"{'model':14s}{'size':>5s}{'fps':>7s} | {'people':>7s}{'far':>6s}{'extra':>6s} | {'ball':>6s}{'stray':>6s} | {'ankles':>7s}{'wrists':>7s}")
    for s in scores:
        if s["clip"] != clip:
            continue
        g = lambda k, f="{:.0%}": (f.format(s[k]) if k in s else "")
        print(f"{s['model']:14s}{s['imgsz']:5d}{s['fps']:7.1f} | {g('people_recall'):>7s}{g('far_recall'):>6s}{g('people_extra_per_frame','{:.1f}'):>6s} | "
              f"{g('ball_found'):>6s}{g('ball_stray_per_frame','{:.1f}'):>6s} | {g('both_ankles'):>7s}{g('both_wrists'):>7s}")
