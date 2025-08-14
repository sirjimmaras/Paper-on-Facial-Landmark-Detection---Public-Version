# References for 300W Implementations

## General References for 300W Dataset

*   300W Challenge Website: iBUG - 300 Faces In-the-Wild Challenge (300-W)

    Official website for the 300W challenge, detailing the dataset, its 68-point annotation format, and evaluation protocols using Normalized Mean Error (NME).

*   300W Dataset Paper: 300 Faces In-the-Wild Challenge: Database and Results

    Paper by Sagonas et al. (2016) describing the 300W dataset, its collection, and its use as a benchmark for facial landmark detection.

## Dlib

*   Dlib Documentation: Face Landmark Detection Example

    Official example demonstrating Dlib’s HOG-based face detector and 68-point landmark predictor, trained on the iBUG 300-W dataset, used in 300W and emotions.

*   PyImageSearch Tutorial: Facial Landmarks with dlib, OpenCV, and Python

    Tutorial on using Dlib for facial landmark detection, including visualization techniques similar to my code’s PIL-based output.

## FAN (Face Alignment Network)

*   FAN Paper: How Far Are We from Solving the 2D & 3D Face Alignment Problem? (and a dataset of 230,000 3D facial landmarks)

    Paper by Bulat and Tzimiropoulos (2017) introducing FAN, detailing its architecture and performance on the 300W dataset, used in 300W.

*   FAN GitHub Repository: 2D-and-3D-face-alignment

    Repository providing FAN’s implementation, including pre-trained models for 68-point landmark detection, relevant to my FANBackend.

## Mediapipe

*   Mediapipe Documentation: Face Mesh Solution

    Official documentation for Mediapipe’s Face Mesh, which detects 468 3D landmarks, with a subset mapped to 68 points in mediapipe.

*   Analytics Vidhya Tutorial: Facial Landmarks Detection Using Mediapipe Library

    Tutorial on Mediapipe’s Face Mesh for landmark detection, including code examples for processing and visualization, aligning with my implementation.

*   33rd Square Article: Facial Landmarks Detection with MediaPipe Face Mesh: A Deep Dive

    Article reporting Mediapipe’s performance on 300W (NME of 3.12), comparable to state-of-the-art models, relevant to mediapipe.py.

## FaceXFormer

*   FaceXFormer Paper: FaceXFormer: A Unified Transformer for Facial Analysis

    Paper by Narayan et al. (2024) introducing FaceXFormer, detailing its performance on 300W for landmark detection, used in facexformer_300W.py and facexformer_300W_pipeline.py.

*   FaceXFormer GitHub Repository: FaceXFormer

    Repository providing FaceXFormer’s implementation, including the pipeline for landmark detection, matching my FacexformerPipeline usage.

## OpenFace

*   OpenFace GitHub Repository: TadasBaltrusaitis/OpenFace

    Official repository for OpenFace, providing code and pre-trained models for facial landmark detection, used in 300W and emotions.

*   OpenFace Paper: OpenFace 2.0: Facial Behavior Analysis Toolkit

    Paper by Baltrušaitis et al. (2018) describing OpenFace 2.0, including its performance on 300W.

*   OpenFace 3.0 Paper: OpenFace 3.0: A Lightweight Multitask System for Comprehensive Facial Behavior Analysis

    Paper reporting OpenFace 3.0’s improved NME of 2.87 on 300W, relevant to my OpenFaceBackend.

## Emotion Recognition

*   Medium Article: Emotion Detection using Facial Landmarks and Deep Learning

    Tutorial on computing facial features from landmarks for emotion recognition, similar to the rule-based approach in emotions.py.

*   GitHub Repository: mpechoto/EmotionRecognition

    Project based on Paul van Gent’s work, using Dlib landmarks for emotion recognition, providing context for my feature extraction in emotions.

## List Generation

*   300W Dataset Paper: 300 Faces In-the-Wild Challenge: Database and Results

    Describes the 300W dataset’s XML annotation format, used in list generation for parsing bounding boxes.

*   GitHub Repository: yinguobing/facial-landmark-dataset

    Repository providing code for processing facial landmark datasets, including 300W, with examples for parsing annotations.

## Notes

These references are sourced from official documentation, research papers, and reputable tutorials, ensuring accurate attribution for my code snippets.

The code is custom implementations inspired by these sources.