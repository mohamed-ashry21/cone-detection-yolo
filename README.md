# Cone Detection from Moving-Vehicle Video

> Detecting traffic cones and recovering the path from moving-vehicle video using HSV color segmentation and YOLO.

> 🚧 **Work in progress.** Code, data and results are being uploaded to this repository.

## Overview

Personal computer-vision project (2025). Video from a moving vehicle is processed frame by frame: HSV color segmentation isolates cone-colored regions, YOLO detects the cones, and the detections are used to recover the path between them.

**My role:** Sole developer.

## Highlights

- HSV color segmentation to isolate cone candidates
- YOLO object detection
- Combination of both methods for reliable detection
- Path recovery from detected cone positions

## Tools

Python · OpenCV · YOLO · NumPy

## Repository structure

```
cone-detection-yolo/
├── src/          # Detection and path-recovery code
├── notebooks/    # Experiments and visualizations
├── models/       # Model config (trained weights are not tracked)
├── data/         # Sample frames / video links (large videos are not tracked)
└── results/      # Output frames, GIFs and plots
```

## Getting started

```bash
git clone https://github.com/mohamed-ashry21/cone-detection-yolo.git
cd cone-detection-yolo
pip install -r requirements.txt
```

_Usage instructions will be added with the code._

## Results

_Output frames and GIFs will be added here._

<!-- ![Result](results/example.gif) -->

## Author

**Mohamed Ashraf Abdelgawad**, Aerospace Engineering, Cairo University
[GitHub](https://github.com/mohamed-ashry21) · [LinkedIn](https://www.linkedin.com/in/mohammed-ashraf-2868a1339)
