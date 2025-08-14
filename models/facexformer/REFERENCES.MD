# References for FaceXFormer Code Snippets

## General References for FaceXFormer

*   Official FaceXFormer Repository: https://github.com/Kartik-3004/facexformer

    The official implementation of FaceXFormer, a unified transformer model for facial analysis, supporting tasks such as landmark detection, head pose estimation, and facial expression recognition.

*   FaceXFormer Paper: https://arxiv.org/abs/2403.12960

    The research paper by Narayan et al. (2024) introducing FaceXFormer, detailing its transformer-based encoder-decoder architecture and capabilities across nine facial analysis tasks.

*   FaceXFormer Pipeline Repository: https://github.com/karaposu/facexformer-pipeline

    A user-friendly pipeline implementation of FaceXFormer, simplifying tasks like landmark detection and head pose estimation with examples using pipeline.run_model(img).

## Landmark Detection (model, run, model_old)

*   FaceXFormer Pipeline Example: https://github.com/karaposu/facexformer-pipeline

    The pipeline repository provides examples for landmark detection using pipeline.run_model(img) and accessing results via results['landmarks'], as seen in my model implementation.

*   Dlib Documentation: http://dlib.net/face_detector.py.html

    Used in my implementations for face detection with dlib.get_frontal_face_detector(), a prerequisite for cropping images before landmark prediction.

*   PyTorch MobileNetV3 Documentation: https://pytorch.org/vision/stable/models.html#mobilenet-v3

    My implementation code uses MobileNetV3 as a backbone for feature extraction, as provided by PyTorch’s torchvision library.

## Emotion Recognition (emotion, emotion_old)

*   FaceXFormer Capabilities: https://arxiv.org/abs/2403.12960

    The FaceXFormer paper confirms support for facial expression recognition, which emotion.py leverages by extracting landmarks and applying rule-based classification.

*   Emotion Detection using Facial Landmarks: https://medium.com/@thakuravnish2313/emotion-detection-using-facial-landmarks-and-deep-learning-9a7d6d3c7371

    A tutorial explaining how to compute facial features (e.g., mouth width, eye openness) from landmarks for emotion recognition, similar to the rule-based approach used.

## Expression Transfer and Face Morphing (expression, expression_old, morphing, morphing_old)

*   Face Morphing Tutorial: https://learnopencv.com/face-morph-using-opencv-cpp-python/

    A comprehensive tutorial by LearnOpenCV on face morphing using facial landmarks, Delaunay triangulation, and OpenCV’s warpAffine, directly applicable to the techniques used.

*   GitHub Face Morphing Repository: https://github.com/a-tabaza/face-morphing

    A Python implementation of face morphing using OpenCV and Dlib, involving landmark detection, Delaunay triangulation, and image warping, aligning with the methods used.

## Pose Estimation (pose, pose_old)

*   FaceXFormer Pipeline Example: https://github.com/karaposu/facexformer-pipeline

    The pipeline repository includes examples for head pose estimation using pipeline.run_model(img) and accessing results via results['headpose'], as implemented in pose estimation.

*   Head Pose Estimation Tutorial: https://learnopencv.com/head-pose-estimation-using-opencv-and-dlib/

    A tutorial by LearnOpenCV on head pose estimation using facial landmarks and OpenCV’s solvePnP, matching the approach used.

## Notes

The code snippets are custom implementations and adaptations of FaceXFormer, leveraging its landmark detection and head pose estimation capabilities. Tasks like expression transfer and face morphing are built upon landmarks using standard computer vision techniques.

## Links

FaceXFormer Pipeline	https://github.com/karaposu/facexformer-pipeline

Dlib Documentation	http://dlib.net/face_detector.py.html	

PyTorch MobileNetV3	https://pytorch.org/vision/stable/models.html#mobilenet-v3	

FaceXFormer Pipeline	https://github.com/karaposu/facexformer-pipeline	

Dlib Documentation	http://dlib.net/face_detector.py.html	

PyTorch MobileNetV3	https://pytorch.org/vision/stable/models.html#mobilenet-v3	

FaceXFormer Paper	https://arxiv.org/abs/2403.12960	

Emotion Detection Tutorial	https://medium.com/@thakuravnish2313/emotion-detection-using-facial-landmarks-and-deep-learning-9a7d6d3c7371	

LearnOpenCV Tutorial	https://learnopencv.com/face-morph-using-opencv-cpp-python/	

GitHub Repository https://github.com/a-tabaza/face-morphing

LearnOpenCV Tutorial	https://learnopencv.com/face-morph-using-opencv-cpp-python/	

GitHub Repository	https://github.com/a-tabaza/face-morphing	

Face Alignment Library https://github.com/1adrianb/face-alignment

FaceXFormer Pipeline	https://github.com/karaposu/facexformer-pipeline	

LearnOpenCV Tutorial	https://learnopencv.com/head-pose-estimation-using-opencv-and-dlib/	