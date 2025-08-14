# Facial Landmark Detection with MediaPipe
This project implements a facial landmark detector using MediaPipe, a powerful and efficient framework developed by Google for real-time perception tasks. The model detects faces in an image and predicts the coordinates of 468 facial landmarks for each detected face, providing a dense 3D face mesh.

The implementation leverages MediaPipe’s pre-trained Face Mesh solution, which uses deep learning to deliver highly accurate and robust facial landmark detection.

## How It Works
The detection process follows a single-stage pipeline:

1. Face Mesh Detection: The script uses MediaPipe’s Face Mesh solution to detect faces and predict 468 3D facial landmarks per face directly from the input image.

    *    Model: MediaPipe Face Mesh employs a deep neural network trained to output a detailed mesh of facial landmarks, capturing fine-grained facial geometry.

    *    Landmarks: 468 landmarks include key facial features such as eyes, nose, mouth, and jawline, arranged in a consistent topology.

2. Visualization: The predicted landmarks are projected onto the original image as red dots and saved as an output image.

## Key Differences from Dlib-Based Approach
*   Dense Landmark Set: MediaPipe predicts 468 landmarks compared to Dlib’s 68, enabling more detailed facial analysis.

*   Deep Learning Model: MediaPipe uses a deep convolutional neural network optimized for real-time performance and accuracy.

*   3D Coordinates: Landmarks include depth information (x, y, z), useful for 3D face modeling and advanced applications.

*   Single-Stage Pipeline: Face detection and landmark prediction are integrated, simplifying usage.

*   Cross-Platform and Real-Time: MediaPipe supports CPU and GPU acceleration, suitable for mobile and desktop applications.

## How to Run
1. Dependencies: Install the required Python packages:

        pip install mediapipe Pillow numpy

2. Image: Place an image containing a face named sample.jpg in the working directory.

3. Execute: Run the Python script:

        python3 run_mediapipe.py

4. Output: The script will print the number of faces detected and the number of landmarks per face. It will save an output image output_mediapipe.jpg with the landmarks drawn.

### Notes
MediaPipe automatically downloads and manages pre-trained models.

The landmarks are normalized to image coordinates and scaled accordingly.

MediaPipe is actively maintained by Google and a large developer community.