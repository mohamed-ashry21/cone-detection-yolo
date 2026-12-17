# Driverless Perception

> Formula Student cone detection with HSV colour segmentation, plus YOLOv8 object tracking and an RGB-depth overlay, in Python and OpenCV.

| Cone detection (HSV) | Object tracking (YOLOv8) |
|---|---|
| ![Cone detection](media/cone_detection.gif) | ![YOLOv8 tracking](media/yolo_tracking.gif) |

📄 **[Technical report and code review (PDF)](docs/Technical_Report.pdf)**

## What it does

- **Cone detection:** finds the yellow and blue boundary cones in onboard driverless-car video. Each frame is converted to HSV, thresholded for yellow and blue, cleaned with morphological closing and a region-of-interest mask, and turned into one box per cone from its contours.
- **Object tracking:** runs a pretrained YOLOv8n model with BoT-SORT tracking on a highway front-camera video. Each detected car or truck gets a box, a class label and a persistent track ID.
- **Depth overlay:** colours a 16-bit depth map with the JET colour map and blends it 50/50 onto the matching RGB image.

![HSV processing steps](media/hsv_pipeline.png)

## Results and review

Both scripts ran and produced their output videos and images. Near and medium-range cones are detected reliably, with no confusion between the two colours. The [report](docs/Technical_Report.pdf) also reviews the code and covers its 14 findings with fixes. The main ones:

- A wrong constructor call stops the cone script from running as committed.
- The YOLO script never closes its output video when the input ends.
- The 16-bit depth map is cut to 8 bits before it is normalised.
- Yellow cones split into two boxes, distant cones are missed, and stickers on the car's own livery are detected as cones.

## Repository structure

```
driverless-perception/
├── cone_detection/
│   ├── cone_detection.py          # HSV cone detector
│   ├── data/                      # put car.mp4 here (not stored, 70 MB)
│   └── results/
├── object_tracking/
│   ├── tracking_and_depth.py      # YOLOv8 tracking + depth overlay
│   ├── data/                      # rgb.png, depth.png, Objects.txt (+ front_feedback.mp4, not stored)
│   └── results/depth_overlay.jpg
├── media/                         # GIF previews and figures
└── docs/                          # Technical report (PDF + Markdown)
```

## Running

```bash
pip install -r requirements.txt
python cone_detection/cone_detection.py          # press q to stop
python object_tracking/tracking_and_depth.py     # press z to stop; downloads yolov8n.pt on first run
```

The input videos are too large for the repository. Put them in the `data/` folders first. The scripts are kept exactly as submitted. The cone script needs the one-line constructor fix (P1 in the report) before it runs.

## Tools

Python · OpenCV · NumPy · Ultralytics YOLOv8 · BoT-SORT

## Author

**Mohamed Ashraf Abdelgawad**, Aerospace Engineering, Cairo University
[GitHub](https://github.com/mohamed-ashry21) · [LinkedIn](https://www.linkedin.com/in/mohammed-ashraf-2868a1339)
