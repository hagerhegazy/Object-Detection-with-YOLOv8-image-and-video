# Object Detection with YOLOv8

Real-time object detection on images and video using a pretrained **YOLOv8n** model from [Ultralytics](https://docs.ultralytics.com/). The notebook detects objects in a street photo, inspects the raw predictions, filters by confidence, and runs detection on a video, saving an annotated output video.

<img width="1374" height="768" alt="detected" src="https://github.com/user-attachments/assets/de95215e-d17c-49c3-8082-cd53903c5ec0" />

*A busy street scene at the default confidence threshold. Detected: 10 persons, 3 bicycles, 8 cars, 1 bus.*


<img width="1276" height="686" alt="image" src="https://github.com/user-attachments/assets/7ba6f957-244d-4815-83ab-2d725640712d" />

*A football match scened at the default confidence threshold. Detected: players.*

## What it does

| Step | Description |
|---|---|
| Load model | `YOLO("yolov8n.pt")`, pretrained on COCO (80 classes) |
| Image inference | Run detection and display or save the annotated image |
| Inspect results | Read bounding boxes (`xyxy`), confidence and class for each detection |
| Confidence filtering | Re-run with `conf=0.5` to remove low-confidence detections |
| Custom drawing | Draw boxes and labels yourself with OpenCV and Matplotlib |
| Video inference | Run detection frame by frame on a video |
| Save output | Write the annotated frames to `output.mp4` |

No training is involved. The model uses the pretrained COCO weights as they are.

## Results

On the sample image (1374x768, inference size 384x640, on a Colab GPU):

| Confidence threshold | Persons | Bicycles | Cars | Buses |
|---|---|---|---|---|
| Default (0.25) | 10 | 3 | 8 | 1 |
| `conf=0.5` | 7 | 2 | 3 | 1 |

Raising the threshold removes the weak detections (distant or partly hidden cars and people), which means fewer false positives but also some missed objects.

**Speed**: roughly 6 to 8 ms per image on a single frame, and about 7 to 21 ms per frame on the 1280x720 video, which is real-time on a GPU.

## Output video

The annotated video is saved by the last cell as `output.mp4`, with the same resolution and frame rate as the input. Add it to this repo as `assets/output.mp4`, or link it here:

<!-- Replace with your own link or embed, for example:
https://github.com/<user>/<repo>/assets/... or [Watch the demo](assets/output.mp4) -->
[Watch the demo](assets/output.mp4)

## Repository contents

```
.
├── Object_detection.ipynb   # full workflow
└── assets/
    ├── detected.jpg         # annotated sample image
    └── output.mp4           # annotated video (add your file here)
```

## Getting started

### Requirements

- Python 3.9 or newer
- A GPU is recommended but not required (YOLOv8n also runs on CPU)

```bash
pip install ultralytics opencv-python matplotlib
```

### Run the notebook

The notebook was written for Google Colab and uses `/content/test.jpg` and `/content/2025.mp4` as inputs. Upload your own image and video and update those paths. Outside Colab, replace `cv2_imshow` (from `google.colab.patches`) with `cv2.imshow` or Matplotlib.

### Quick start

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")            # weights download automatically
results = model("test.jpg", conf=0.5)
results[0].save(filename="detected.jpg")

for box in results[0].boxes:
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(model.names[int(box.cls[0])], round(box.conf[0].item(), 2), [x1, y1, x2, y2])
```

### Process a video

```python
import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("input.mp4")
w, h = int(cap.get(3)), int(cap.get(4))
out = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS), (w, h))

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    out.write(model(frame, conf=0.5)[0].plot())

cap.release()
out.release()
```

## Detectable classes

The 80 COCO classes, including person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign, bench, backpack, umbrella, bottle, cup, laptop, cell phone, cat and dog. The full list is available at runtime as `model.names`.

## Limitations

- YOLOv8n is the smallest and fastest variant, so it trades accuracy for speed. Small, distant or heavily overlapping objects are often missed or mislabeled (for example, some cars in the sample are low-confidence).
- Detection runs on each frame independently, so there is no tracking. Counts and boxes can flicker between frames.
- It only detects the 80 COCO categories. Anything else needs fine-tuning on a custom dataset.

## Possible improvements

- Use a larger model (`yolov8s`, `yolov8m` or `yolov8l`) for better accuracy.
- Add object tracking (`model.track(...)`) to give objects persistent IDs across frames.
- Fine-tune on a custom dataset for domain-specific classes.
- Add per-class counting, region-of-interest filtering or evaluation with mAP.

## Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [COCO dataset](https://cocodataset.org/)
- [OpenCV](https://opencv.org/)
