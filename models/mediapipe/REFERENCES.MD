# References for MediaPipe Code Snippets

## model.py and run.py

*   MediaPipe Documentation: Face Landmarker

    Official documentation for MediaPipe's Face Landmarker, detailing the use of FaceMesh for detecting facial landmarks in images and videos.

*   Facial landmark detection made easy with MediaPipe

    A tutorial by Samuel Pröll that provides Python code examples for using MediaPipe's FaceMesh to detect and extract facial landmarks, similar to the implementation of my model and visualization.

*   Facial Landmarks Detection Using Mediapipe Library

    A tutorial by Analytics Vidhya demonstrating how to initialize MediaPipe FaceMesh and process images to detect facial landmarks, aligning with the functionality of my model and visualization.

## emotion

*   Facial-emotion-recognition-using-mediapipe GitHub Repository

    A repository by Rattasart Sakunrat that uses MediaPipe FaceMesh to extract facial landmarks for emotion recognition, employing a multilayer perceptron. While my emotion recognition uses a rule-based approach, the landmark extraction and feature computation are similar.

*   Fast Facial Emotion Monitoring (FFEM): An Open-Source Tool for Simplified Facial Emotion Recognition

    An article by Jorge Félix Martínez Pazos introducing FFEM, which uses MediaPipe for face detection and DeepFace for emotion recognition, providing context for using MediaPipe in emotion-related tasks.

## expression and morphing

*   FaceMask — A Real-time Face Morphing Tool

    A tutorial by Fabridigua that demonstrates real-time face morphing using MediaPipe FaceMesh for landmark detection, OpenCV for Delaunay triangulation, and affine warping. This directly relates to my expression transfer and face morphing implementations.

## figure_generation.py

*   Create Snapchat/Instagram Filters Using Mediapipe

    A tutorial by LearnOpenCV that shows how to create augmented reality filters using MediaPipe FaceMesh, including applying cartoon-like effects based on facial landmarks, similar to the cartoon face generation in my figure_generation.py.

## pose

*   Real-Time Head Pose Estimation FaceMesh with MediaPipe and OpenCV: A Comprehensive Guide

    A detailed guide by Jaykumaran R on implementing real-time head pose estimation using MediaPipe FaceMesh and OpenCV’s solvePnP, matching the approach used in pose_estimation.py for estimating yaw, pitch, and roll.

## Notes

All references are sourced from publicly available tutorials, documentation, or repositories that align with the functionality of the provided code snippets.

The code is custom implementations inspired by these sources.

## Links:

MediaPipe Documentation	https://developers.google.com/mediapipe/solutions/vision/face_landmarker	

Samuel Pröll Tutorial	https://www.samproell.io/posts/yarppg/yarppg-face-detection-with-mediapipe/

Analytics Vidhya Tutorial	https://www.analyticsvidhya.com/blog/2022/03/facial-landmarks-detection-using-mediapipe-library/

GitHub Repository	https://github.com/REWTAO/Facial-emotion-recognition-using-mediapipe	Sample program for emotion recognition using MediaPipe landmarks.

Medium Article	https://medium.com/@jorgefmp.mle/fast-facial-emotion-monitoring-ffem-an-open-source-tool-for-simplified-facial-emotion-2f127a874721

Medium Article	https://readmedium.com/facemask-a-real-time-face-morphing-tool-5b343591a237	

LearnOpenCV Tutorial	https://learnopencv.com/create-snapchat-instagram-filters-using-mediapipe/

Medium Article	https://medium.com/@jaykumaran2217/real-time-head-pose-estimation-facemesh-with-mediapipe-and-opencv-a-comprehensive-guide-b63a2f40b7c6