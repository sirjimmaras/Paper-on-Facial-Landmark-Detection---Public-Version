# Facial Landmark Detection with OpenFace
This project implements a facial landmark detector using OpenFace, a computer vision toolkit extending Dlib with enhanced face detection capabilities. The model detects faces in an image and predicts the coordinates of 68 facial landmarks for each detected face using a CNN-based approach.

The implementation combines Dlib's landmark prediction with OpenFace's improved face detection for more robust performance across challenging conditions.

## How It Works
The detection process follows a two-stage pipeline:

1. CNN Face Detection: Uses OpenFace's CNN-based face detector (mmod_human_face_detector) to identify face bounding boxes with improved accuracy over traditional methods.

2. Landmark Prediction: For each detected face, Dlib's pre-trained 68-point landmark predictor maps facial features using an ensemble of regression trees.

    * Detector: OpenFace's CNN detector provides better occlusion handling and angle tolerance compared to Dlib's HOG detector.

    * Predictor: Same 68-point scheme as Dlib but with enhanced alignment through CNN preprocessing.

## Key Differences from Default Dlib Approach
CNN Detection: Replaces Dlib's HOG detector with a more accurate convolutional neural network face detector.

Improved Robustness: Better handles partial occlusions and extreme face angles compared to vanilla Dlib.

GPU Support: Optional CUDA acceleration for CNN face detection (requires Dlib built with CUDA).

Dual Models: Requires both mmod_human_face_detector.dat and shape_predictor_68_face_landmarks.dat.

## How to Run
1. Dependencies:

        pip install dlib numpy Pillow

        sudo apt-get install build-essential cmake libopenblas-dev liblapack-dev

2. Model Files:

    *   Download CNN face detector:
    wget http://dlib.net/files/mmod_human_face_detector.dat.bz2 && bunzip2 mmod_human_face_detector.dat.bz2

    *   Download 68-point predictor:
    wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 && bunzip2 shape_predictor_68_face_landmarks.dat.bz2

3. Image: Place sample.jpg in the working directory.

4. Execute:

        python3 run_openface.py

5. Output:

    *    Prints number of faces and landmarks per face

    *    Saves output_openface.jpg with landmarks drawn

    *    Includes 68 standard facial landmarks (eyes, nose, mouth contour)

### Notes

Landmark coordinates are in image pixel space

CNN detector typically outperforms HOG on low-quality/varied-pose images

Combines benefits of Dlib's maturity with modern CNN detection