---
title: "Driverless Perception: Cone Detection, Object Tracking and Depth Overlay"
subtitle: "Technical report and code review"
author: "Mohamed Ashraf Abdelgawad"
date: "December 2026"
---

# 1. Summary

This repository holds two computer-vision tasks written in Python with OpenCV for a university racing team's perception work:

| Task | Script | Input | Output |
|-----|--------|----------|----------|
| **Cone detection** | `cone_detection/cone_detection.py` | Onboard video of a Formula Student driverless car on a yellow and blue cone track | Video with every yellow and blue cone boxed |
| **Object tracking and depth overlay** | `object_tracking/tracking_and_depth.py` | Highway front-camera video; an RGB image with its depth map | Video with tracked, labelled objects (YOLOv8); RGB-depth heat-map overlay |

Both scripts ran and produced the result files shown here. The review in section 4 lists issues that stop the scripts from running as committed, or that limit accuracy, with fixes for each.

# 2. Cone detection by HSV colour segmentation

## 2.1 Method

Formula Student tracks mark the left edge with blue cones and the right edge with yellow cones, so colour alone separates the two boundaries. Every frame goes through these steps:

1. **Resize** to 900 × 600 and convert from BGR to **HSV**. Hue separates colour from lighting better than RGB.
2. **Threshold** two colour ranges, written as (H, S, V) on OpenCV's 0 to 180 hue scale:
   - yellow: (15, 50, 75) to (40, 255, 255)
   - blue: (100, 80, 75) to (130, 255, 255)
3. **Morphological closing** with a 7 × 7 kernel fills the small gaps in each cone's mask.
4. **ROI mask:** only the rectangle from (50, 50) to (850, 550) is kept, which removes the frame border.
5. **Contours:** outer contours are found in each mask. Any blob larger than **250 px²** is boxed, green for yellow cones and red for blue cones.
6. Each processed frame is written to `results/proccesed.mp4` (900 × 600, 30 fps; 1,117 frames, 37 s).

![Processing steps on one frame: input, yellow mask, blue mask and detections](../media/hsv_pipeline.png)

## 2.2 Results

The near and medium-range cones on both sides of the track are detected reliably from frame to frame, and the two cone colours never get confused with each other, because their hue bands are well separated. The weaknesses all show in the frame above:

- **Far cones are missed.** A distant cone covers fewer than 250 px² at this resolution, and the top 50 px are outside the ROI.
- **Yellow cones split in two.** The black band on a yellow cone breaks its mask into two blobs, giving two boxes for one cone.
- **False positives on the car itself.** Yellow and blue stickers on the ego car's nose are detected as cones.

![Cone detector output](../media/cone_detection_frame.jpg)

# 3. Object tracking (YOLOv8) and depth overlay

## 3.1 Tracking

The front-camera video (3840 × 2160, 24 fps, 30 s) is resized to 800 × 600. Each frame goes through **YOLOv8n**, pretrained on COCO, using Ultralytics' `model.track(..., persist=True)`, which runs the default BoT-SORT tracker. Its boxes, class labels, confidence scores and track IDs are drawn on the frame and written to `results/processed_video.mp4` (714 frames).

Cars and trucks in the same and opposite carriageways are detected with confidence scores from about 0.3 to 0.85. The output shows two common errors:

- **Misclassification:** a distant truck is labelled `train` (0.48).
- **ID switches:** a vehicle gets a new ID after being briefly hidden.

![YOLOv8 tracking output](../media/yolo_tracking_frame.jpg)

## 3.2 Depth overlay

A 16-bit depth map is scaled to 0 to 255, coloured with the JET colour map, and blended 50/50 with the matching RGB image (640 × 480) using `cv2.addWeighted`. The smallest depth values show blue and the largest red.

![RGB image, depth colour map, and the overlay](../media/depth_overlay_steps.png)

# 4. Code review

| # | Severity | Script | Finding | Fix |
|--|---|-----|------------------------|---------------|
| P1 | High | `cone_detection.py` | `main()` calls `perception(input)` with one argument, but `__init__` requires two (`video_path`, `cars_image_path`), so the script stops with a `TypeError` before processing | Give the second argument a default: `def __init__(self, video_path, cars_image_path=None)` |
| P2 | Medium | `cone_detection.py` | The input is opened as `car.mp4`, but the file is `Car.mp4`. This works on Windows but fails on Linux and macOS, where file names are case-sensitive | Use the exact file name |
| P3 | Low | `cone_detection.py` | `os.makedirs("results")` is relative to the current folder, not the script's folder. Run from elsewhere, the `VideoWriter` fails silently and writes no file | `os.makedirs(results_dir, exist_ok=True)` |
| P4 | Medium | `cone_detection.py` | **Split yellow cones:** the black band gives two boxes per cone | Close with a tall kernel (e.g. 5 × 15), or merge boxes that overlap horizontally |
| P5 | Medium | `cone_detection.py` | **False positives on the ego car's livery** | Mask the car's own body with a polygon ROI at the bottom of the frame, and check each blob's aspect ratio (cones are taller than they are wide) |
| P6 | Medium | `cone_detection.py` | **Far cones missed:** a fixed 250 px² minimum area and an ROI that drops the top 50 px | Make the minimum area depend on the image row (smaller near the horizon), and widen the ROI up to the horizon |
| P7 | Low | `cone_detection.py` | Resizing 16:9 video to 900 × 600 squashes it horizontally | Resize to 960 × 540 |
| P8 | Low | `cone_detection.py` | `HSVconv.py` is empty and `Image_classifier()` is a stub. The ROI mask is shown in a debug window on every run | Remove them, or finish them as an HSV threshold-tuning tool |
| T1 | High | `tracking_and_depth.py` | When the video ends, `video.read()` returns `(False, None)`, and `cv2.resize(None)` raises an error before the loop can stop. The `except` returns `False` **without releasing the `VideoWriter`**, so the MP4 is never closed properly and can be unplayable | Check `ret` before using the frame, and release in a `finally` block |
| T2 | High | `tracking_and_depth.py` | `cv2.imwrite(output_path)` after the loop has no image argument, so it always raises an error and the function always reports failure | Delete the line; the `VideoWriter` already saves the video |
| T3 | Medium | `tracking_and_depth.py` | The output is fixed at 24 fps and 800 × 600, which squashes the 16:9 video | Read the source's `CAP_PROP_FPS`, and resize to 960 × 540 |
| T4 | Medium | `tracking_and_depth.py` | The 16-bit depth PNG is read with `IMREAD_GRAYSCALE`, which converts it to 8-bit before normalising. Only about 97 grey levels are left (values 16 to 112), so depth detail is lost | Read with `cv2.IMREAD_UNCHANGED`, then normalise the 16-bit values |
| T5 | Low | `tracking_and_depth.py` | COCO has no traffic-cone class, so YOLOv8n cannot detect cones without retraining | Fine-tune on a cone dataset such as FSOCO for a learned cone detector |
| T6 | Low | `tracking_and_depth.py` | A leftover `continue` follows a commented-out `if` | Remove it |

# 5. Next steps

- Merge the two parts: a YOLO model fine-tuned on FSOCO detects the cones, and HSV classifies each box's colour as yellow or blue. This keeps colour separation cheap while removing livery false positives and missed far cones.
- Use the depth map, or the known cone height, to place each cone in 3D, the input to a path planner.
- Measure precision and recall against a few hand-labelled frames, rather than judging the output by eye.

# 6. Files

| Path | Contents |
|---|---|
| `cone_detection/cone_detection.py` | HSV cone detector |
| `object_tracking/tracking_and_depth.py` | YOLOv8 tracking and depth overlay |
| `object_tracking/data/` | RGB image, depth map and class list |
| `object_tracking/results/depth_overlay.jpg` | Depth overlay result |
| `media/` | GIF previews, frames and figures |
