---
title: "Driverless Perception: Cone Detection, Object Tracking and Depth Overlay"
subtitle: "Technical report"
author: "Mohamed Ashraf Abdelgawad"
date: "December 2026"
---

# 1. Summary

This repository holds two computer-vision tasks written in Python with OpenCV for a university racing team's perception work:

| Task | Script | Input | Output |
|-----|--------|----------|----------|
| **Cone detection** | `cone_detection/cone_detection.py` | Onboard video of a Formula Student driverless car on a yellow and blue cone track | Video with every yellow and blue cone boxed |
| **Object tracking and depth overlay** | `object_tracking/tracking_and_depth.py` | Highway front-camera video; an RGB image with its depth map | Video with tracked, labelled objects (YOLOv8); RGB-depth heat-map overlay |

Both scripts ran and produced the result files shown here.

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

# 4. Next steps

- Merge the two parts: a YOLO model fine-tuned on FSOCO detects the cones, and HSV classifies each box's colour as yellow or blue. This keeps colour separation cheap while removing livery false positives and missed far cones.
- Use the depth map, or the known cone height, to place each cone in 3D, the input to a path planner.
- Measure precision and recall against a few hand-labelled frames, rather than judging the output by eye.

# 5. Files

| Path | Contents |
|---|---|
| `cone_detection/cone_detection.py` | HSV cone detector |
| `object_tracking/tracking_and_depth.py` | YOLOv8 tracking and depth overlay |
| `object_tracking/data/` | RGB image, depth map and class list |
| `object_tracking/results/depth_overlay.jpg` | Depth overlay result |
| `media/` | GIF previews, frames and figures |
