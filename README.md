# vehicle-detection-cv

Detect cars, motorcycles, buses and trucks in images with a pretrained model, then measure it and improve it one change at a time.

## Status
Starter. The baseline script runs a pretrained YOLO model (COCO weights) and an evaluation script scores it against labelled images. **No results yet.** Measured results are added to the table below as they are produced.

## Why this approach
Good pretrained detectors already exist, so this project does not build one from scratch. The method is the same one used in my freight-rate project:

1. Measure the unmodified pretrained model on my own images (baseline).
2. Change one thing (data preparation, image quality checks, preprocessing, threshold, fine-tuning).
3. Re-measure on the same images. Keep the change only if the error drops.

Intended use: traffic monitoring. Planned extensions: drones, more classes, segmentation.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
1. Put test images in `data/images/`.
2. Run the baseline:
   ```bash
   python src/detect.py --images data/images --out results/baseline
   ```
   This saves annotated images and `results/baseline/detections.csv`.
3. Add ground-truth labels (YOLO format, one `.txt` per image) in `data/labels/`, then score:
   ```bash
   python src/evaluate.py --pred results/baseline/detections.csv --labels data/labels --images data/images
   ```

Class ids used everywhere: 0 car, 1 motorcycle, 2 bus, 3 truck.

## Results log
| Run | Change | Images | Precision | Recall | F1 |
|-----|--------|--------|-----------|--------|----|
| baseline | pretrained, no changes | TBD | TBD | TBD | TBD |

## Roadmap
- [ ] Collect and label a small test set
- [ ] Record baseline scores
- [ ] Try one improvement at a time and log each result
- [ ] Add drones as a class
- [ ] Add segmentation

## Limitations
Starter code only. Scores are measured on a small self-collected set and should not be read as general performance.
