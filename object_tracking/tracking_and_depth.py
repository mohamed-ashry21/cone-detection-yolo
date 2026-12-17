#!/usr/bin/env python3
import sys
import os
import cv2
import numpy
from ultralytics import YOLO

class Node:
    def __init__(self, video_path, image_path, depth_path):
        """
        Initialize the Node with paths to video and image.

        Args:
            video_path (str): Path to the input video file
            image_path (str): Path to the input image file
        """
        self.video_path = video_path
        self.image_path = image_path
        self.depth_path = depth_path
        pass

    def process_video(self, output_path):


        try:
            model = YOLO("yolov8n.pt")

            #video_path = os.path.join("c:\\", "Python", "CUERT", "front_feedback.mp4")
            video = cv2.VideoCapture(self.video_path)

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, 24, (800, 600))


            Begin = True
            while Begin:
                Begin, frame = video.read()
                resized_frame = cv2.resize(frame, (800, 600))
                results = model.track(resized_frame, persist=True)
                framex = results[0].plot()

                cv2.imshow('Video', framex)
                Key = cv2.waitKey(42) & 0xFF
                out.write(framex)
                
                if Key == ord('z'):
                    break
                #if Key == ord('D'):
                    continue
                
            cv2.imwrite(output_path)
            video.release()
            cv2.destroyAllWindows()
            
            return True
        except Exception as e:
            print(f"Error processing video: {e}")
            return False

    def process_depth_photo(self, output_path):

        try:
            #rgb_path = os.path.join("c:\\", "Python", "CUERT", "rgb.png")
            #depth_path = os.path.join("c:\\", "Python", "CUERT", "depth.png")

            rgb_image = cv2.imread(self.image_path)  # Path to RGB image
            depth_map = cv2.imread(self.depth_path , cv2.IMREAD_GRAYSCALE)  # Load depth in grayscale

            depth_normalized = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
            depth_normalized = numpy.uint8(depth_normalized)

            heatmap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)

            overlay = cv2.addWeighted(rgb_image, 0.5, heatmap, 0.5, 0)
            cv2.imshow('overlay', overlay)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

            print(f"{output_path}")
            cv2.imwrite(output_path,overlay)
            

            return True
        except Exception as e:
            print(f"Error processing image: {e}")
            return False


def main():
    """
    Main function
    you shouldn't need to change anything here
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "data")
    results_dir = os.path.join(script_dir, "results")

    # input files
    input_video = os.path.join(data_dir, "front_feedback.mp4")
    input_image = os.path.join(data_dir, "rgb.png")
    input_depth = os.path.join(data_dir, "depth.png")

    # output files
    output_video = os.path.join(results_dir, "processed_video.mp4")
    output_image = os.path.join(results_dir, "depth_overlay.jpg")

    if not os.path.exists(data_dir):
        print(f"Error: Data folder '{data_dir}' not found")
        sys.exit(1)
    os.makedirs(results_dir, exist_ok=True)

    node = Node(input_video, input_image, input_depth)

    # process video
    print("Processing video...")
    video_success = node.process_video(output_video)

    # process image
    print("Processing image with depth overlay...")
    image_success = node.process_depth_photo(output_image)

    if video_success and image_success:
        print(f"Processing complete. Results saved in '{results_dir}'")
    else:
        print("Processing completed with some errors")
        sys.exit(1)


if __name__ == "__main__":
    main()