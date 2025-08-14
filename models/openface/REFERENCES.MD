# References for Code Snippets

## openface.py and run_openface.py

These code snippets implement face detection and facial landmark extraction using the dlib library. The openface.py file defines a custom OpenFaceBackend class that uses dlib’s HOG-based face detector and 68-point landmark predictor, while run_openface.py applies this backend to process an image and visualize landmarks.

*   Dlib Library Documentation: Face Landmark Detection Example

    This example demonstrates the use of dlib.get_frontal_face_detector() for face detection and dlib.shape_predictor("shape_predictor_68_face_landmarks.dat") for landmark prediction, which forms the core functionality of openface.py.

*   PyImageSearch Tutorial: Facial Landmarks with dlib, OpenCV, and Python

    This tutorial provides a detailed guide on detecting facial landmarks using dlib and visualizing them with PIL or OpenCV, similar to the implementation in run_openface.py.

## pose

This code estimates head pose (yaw, pitch, roll) using facial landmarks from dlib and OpenCV’s solvePnP function. It defines a 3D face model and maps 2D landmarks to estimate the head’s orientation.

*   LearnOpenCV Tutorial: Head Pose Estimation using OpenCV and Dlib

    This tutorial explains head pose estimation using dlib for landmark detection and cv2.solvePnP for pose calculation, directly matching the approach in pose.py.

*   GitHub Repository: lincolnhard/head-pose-estimation

    This repository implements real-time head pose estimation with dlib and cv2, providing a similar methodology to my pose estimation.

## face

This code performs face morphing by blending two faces using facial landmarks, Delaunay triangulation, and image warping with cv2.warpAffine.

*   LearnOpenCV Tutorial: Face Morph Using OpenCV — C++ / Python

    This tutorial details face morphing using dlib for landmark detection, Delaunay triangulation for triangle correspondence, and cv2.warpAffine for warping, which aligns with the implementation in face.py.

*   GitHub Repository: a-tabaza/face-morphing

    This repository provides a Python implementation of face morphing using dlib and cv2, closely resembling the approach in face.py.

## expression

This code transfers facial expressions by warping the source face’s shape to match the target face’s landmarks, using Delaunay triangulation and cv2.warpAffine. The technique is similar to face morphing but focuses on expression transfer.

*   LearnOpenCV Tutorial: Face Morph Using OpenCV — C++ / Python

    Although focused on face morphing, this tutorial’s use of landmark-based warping and triangulation is nearly identical to the expression transfer technique in expression.py.

*   Stack Overflow Discussion: Facial Expression Transfer

    This discussion outlines expression transfer using dlib landmarks and warping, providing a conceptual match for expression.py.

## emotion

This code recognizes emotions (happy, sad, angry, neutral) using a rule-based approach based on facial landmark features like mouth width and eye openness.

*   Paul van Gent’s Tutorial: Emotion Recognition using Facial Landmarks, Python, DLib and OpenCV

    This tutorial uses facial landmarks to compute features for emotion recognition, similar to emotion.py, though it employs machine learning (SVM) instead of rule-based classification.

*   GitHub Repository: mpechoto/EmotionRecognition

    This repository, based on Paul van Gent’s tutorial, implements emotion recognition using dlib landmarks, similarly to my emotion recognition.

## Notes

All references point to publicly available tutorials, documentation, or repositories that align with the functionality of the provided code snippets.

The code is custom implementations inspired by these sources.

## Links:

Dlib Documentation	https://dlib.net/face_landmark_detection.py.html

PyImageSearch Tutorial	https://pyimagesearch.com/2017/04/03/facial-landmarks-dlib-opencv-python/

LearnOpenCV Tutorial	https://learnopencv.com/head-pose-estimation-using-opencv-and-dlib/

GitHub Repository	https://github.com/lincolnhard/head-pose-estimation

LearnOpenCV Tutorial	https://learnopencv.com/face-morph-using-opencv-cpp-python/

GitHub Repository	https://github.com/a-tabaza/face-morphing

Stack Overflow Discussion	https://stackoverflow.com/questions/49292999/facial-expression-transfer

Paul van Gent’s Tutorial	http://www.paulvangent.com/2016/08/05/emotion-recognition-using-facial-landmarks/

GitHub Repository	https://github.com/mpechoto/EmotionRecognition