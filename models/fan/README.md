# Facial Landmark Detection with FAN (Face Alignment Network)
This project implements a facial landmark detector using the FAN (Face Alignment Network) model, a state-of-the-art deep learning approach for accurate facial landmark localization. The model detects faces in an image and predicts the coordinates of 68 facial landmarks for each detected face.

The implementation uses the face_alignment Python library, which provides pre-trained FAN models for 2D facial landmark detection, leveraging deep convolutional neural networks for robust and precise results.

## How It Works
The detection process follows a streamlined pipeline:

1.Face Detection and Landmark Prediction: Unlike traditional two-stage methods, FAN directly regresses heatmaps corresponding to 68 facial landmarks on detected faces using a stacked hourglass convolutional neural network architecture.

*   Model: The FAN model consists of multiple stacked hourglass networks trained to output heatmaps for each landmark, enabling precise localization even under challenging poses and lighting.*

*   Device: The model can run efficiently on GPU (CUDA) or CPU, automatically selecting the best available device.*

2.Visualization: The predicted landmarks are overlaid on the original image as red dots and saved as an output image.

## Key Differences from Dlib-Based Approach
*    Deep Learning Backbone: FAN uses a deep convolutional neural network trained end-to-end to regress landmark heatmaps, offering superior accuracy and robustness compared to Dlib’s HOG + ensemble regression trees.*

*    End-to-End Landmark Prediction: FAN predicts landmarks directly from raw images without requiring a separate face detector step, simplifying the pipeline.*

*    GPU Acceleration: FAN supports GPU acceleration via PyTorch, enabling faster inference on compatible hardware.*

*    Robustness to Variations: FAN handles large pose variations, occlusions, and different lighting conditions better than traditional methods.*

## How to Run
1. Dependencies: Install the required Python packages:

        pip install face-alignment torch torchvision numpy Pillow matplotlib

2. Image: Place an image containing a face named sample.jpg in the working directory.

3. Execute: Run the Python script:

        python3 fan.py

4. Output: The script will print the number of faces detected and the number of landmarks per face. It will save an output image output_fan.jpg with the landmarks drawn.

### Notes
The face_alignment library automatically downloads pre-trained FAN models on first use.

Ensure your system has a compatible PyTorch installation; GPU support requires CUDA-enabled hardware and drivers.

The model predicts 68 standard facial landmarks consistent with the Multi-PIE landmark scheme.