"""Score detections.csv against YOLO-format labels: precision, recall, F1 per class (IoU >= 0.5)."""
import argparse
from pathlib import Path

import pandas as pd

NAMES = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_labels(label_file):
    """YOLO line: class cx cy w h (normalised) -> (class, x1, y1, x2, y2)."""
    boxes = []
    if label_file.exists():
        for line in label_file.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
            boxes.append((c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return boxes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    preds = pd.read_csv(args.pred)
    stats = {c: {"tp": 0, "fp": 0, "fn": 0} for c in NAMES}

    for img in sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
        truth = load_labels(Path(args.labels) / f"{img.stem}.txt")
        matched = set()
        img_preds = preds[preds["image"] == img.name].sort_values("confidence", ascending=False)
        for _, p in img_preds.iterrows():
            c = int(p["class_id"])
            box = (p["x1"], p["y1"], p["x2"], p["y2"])
            best, best_i = 0.0, None
            for i, t in enumerate(truth):
                if i in matched or t[0] != c:
                    continue
                score = iou(box, t[1:])
                if score > best:
                    best, best_i = score, i
            if best_i is not None and best >= args.iou:
                matched.add(best_i)
                stats[c]["tp"] += 1
            else:
                stats[c]["fp"] += 1
        for i, t in enumerate(truth):
            if i not in matched and t[0] in stats:
                stats[t[0]]["fn"] += 1

    print(f"{'class':<12}{'precision':>10}{'recall':>8}{'f1':>8}")
    for c, s in stats.items():
        p = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
        r = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        print(f"{NAMES[c]:<12}{p:>10.3f}{r:>8.3f}{f1:>8.3f}")


if __name__ == "__main__":
    main()
