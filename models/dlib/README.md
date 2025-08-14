# Facial Landmark Detection with Dlib
This project implements a facial landmark detector using Dlib, a robust and widely-used library for computer vision tasks. The model detects faces in an image and predicts the coordinates of 68 facial landmarks for each detected face.

The implementation is contained within a single Python script and leverages Dlib’s pre-trained models for both face detection and landmark prediction.

## How It Works
The detection process follows a two-stage pipeline:

1. Face Detection: The script uses Dlib’s classic frontal face detector to identify the bounding box of each face in the input image.

2. Landmark Prediction: For each detected face, the cropped region is processed using Dlib’s pre-trained 68-point landmark predictor to accurately locate facial landmarks.

    - **Detector**: Dlib’s frontal face detector employs a Histogram of Oriented Gradients (HOG) and a linear Support Vector Machine (SVM) to identify faces efficiently.
    - **Predictor**: The landmark predictor, based on a pre-trained ensemble of regression trees, maps face features to 68 specific points (e.g., eyes, nose, mouth).

Finally, the script visualizes the predicted landmarks on the original image and saves the result as `output.jpg`.

## Key Differences from a Default Approach
This implementation stands out from more conventional methods in several ways:

**Pre-trained Robustness**: Unlike models requiring fine-tuning (e.g., CNNs or transformers), Dlib provides a pre-trained, highly optimized predictor, eliminating the need for extensive training datasets or computational resources.

**Ensemble Regression**: The use of an ensemble of regression trees for landmark prediction differs from direct regression or heatmap-based CNN approaches, offering improved accuracy and stability across diverse face poses and lighting conditions.

**Efficiency**: Dlib’s lightweight design and pre-trained models make it suitable for real-time applications without the overhead of deep learning frameworks like PyTorch, contrasting with transformer-based methods.

## How to Run

1. **Dependencies**: Ensure you have Dlib, NumPy, and Pillow installed. Install them using:

    pip install dlib numpy Pillow
    
    sudo apt-get install build-essential cmake libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev

2. Model File: Download the pre-trained 68-point landmark predictor from http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2, extract it, and place shape_predictor_68_face_landmarks.dat in the same directory as the script.

3. Image: Place an image containing a face named sample.jpg in the same directory as the script.

4. Execute: Run the Python script.

    python3 run.py

5. Output: The script will print the number of faces found and save an output.jpg file with the detected landmarks drawn on it. Additionally, landmark coordinates can be saved to landmarks.csv if the enhanced script is used.