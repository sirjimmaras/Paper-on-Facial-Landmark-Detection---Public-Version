# References for FAN Code Snippets

## General Reference for Face Alignment Network (FAN)

*   Face Alignment Library: GitHub Repository

    Official repository for the face-alignment library, providing the FaceAlignment class used across all code snippets for detecting facial landmarks in 2D coordinates.

*   PyPI Page: face-alignment on PyPI

    Installation and basic usage instructions for the face-alignment library, detailing how to set up and use the FAN model for landmark detection.

## model

*   Face Alignment Library: GitHub Repository

    The model implementation uses the FaceAlignment class with LandmarksType.TWO_D to detect 68 facial landmarks, directly following the library’s example usage for processing images and extracting landmarks.

*   Kaggle Notebook: Face Landmarks using Face Alignment Network (FAN): Kaggle

    A notebook demonstrating the use of the FAN library for facial landmark detection, similar to my model implementation, including visualization of landmarks on an image.

## emotion

*   Facial Expression Recognition using Facial Landmarks and Random Forest Classifier: ResearchGate Paper

    A research paper that uses facial landmarks to compute features for emotion recognition, aligning with the feature extraction (e.g., mouth width, eye openness) and rule-based classification in my emotion recognition code.

*   Emotion Detection using Facial Landmarks and Deep Learning: Medium Article

    A tutorial explaining how to use facial landmarks for emotion detection, providing context for the feature computation and emotion classification approach.

## expression and morphing

*   Face Morph Using OpenCV — C++ / Python: LearnOpenCV Tutorial

    A tutorial detailing face morphing using facial landmarks, Delaunay triangulation, and OpenCV’s warpAffine, directly applicable to the expression transfer and face morphing.

## pose

*   Head Pose Estimation with OpenCV and Dlib: LearnOpenCV Tutorial

    A tutorial explaining head pose estimation using facial landmarks and OpenCV’s solvePnP, analogous to my approach, where FAN landmarks are used to estimate yaw, pitch, and roll.

## Notes

All references are sourced from publicly available tutorials, documentation, or research papers that align with the functionality of the provided code snippets.

The code is custom implementations inspired by these sources.

## Links

Face Alignment https://github.com/1adrianb/face-alignment

Kaggle Notebook https://www.kaggle.com/code/abdulhasibuddin/face-landmarks-using-face-alignment-network-fan

ResearchGate Paper https://www.researchgate.net/publication/325674764_Facial_Expression_Recognition_Using_Facial_Landmarks_and_Random_Forest_Classifier

Medium Article https://medium.com/@rishiswethan.c.r/emotion-detection-using-facial-landmarks-and-deep-learning-b7f54fe551bf

LearnOpenCV Tutorial https://learnopencv.com/face-morph-using-opencv-cpp-python/

LearnOpenCV Tutorial https://learnopencv.com/head-pose-estimation-using-opencv-and-dlib/