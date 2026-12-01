"""Baseline: run a pretrained YOLO model on a folder of images and keep only vehicles."""
import argparse
from pathlib import Path

import pandas as pd

# COCO class ids -> this project's class ids
COCO_TO_PROJECT = {2: 0, 3: 1, 5: 2, 7: 3}
NAMES = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--out", default="results/baseline")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    from ultralytics import YOLO  # imported here so --help works without the package

    model = YOLO(args.weights)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not images:
        raise SystemExit(f"No images found in {args.images}")

    rows = []
    for path in images:
        result = model.predict(str(path), conf=args.conf, verbose=False)[0]
        h, w = result.orig_shape
        for box in result.boxes:
            coco_id = int(box.cls)
            if coco_id not in COCO_TO_PROJECT:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            rows.append({
                "image": path.name,
                "class_id": COCO_TO_PROJECT[coco_id],
                "class_name": NAMES[COCO_TO_PROJECT[coco_id]],
                "confidence": float(box.conf),
                "x1": x1 / w, "y1": y1 / h, "x2": x2 / w, "y2": y2 / h,  # normalised 0-1
            })
        result.save(filename=str(out / path.name))

    pd.DataFrame(rows).to_csv(out / "detections.csv", index=False)
    print(f"{len(images)} images, {len(rows)} vehicle detections -> {out}")


if __name__ == "__main__":
    main()
