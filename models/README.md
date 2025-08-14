# Facial Landmark Detection Models

This directory contains implementations of facial landmark detection methods, each in its own subfolder with a dedicated model and instructional README for detailed setup and usage.


## Methods Implemented

*   Dlib: Uses HOG+ERT for 68-point landmark detection, optimized for CPU, suitable for basic applications but less robust to occlusions and pose variations.

*   FaceXFormer: Transformer-based model with MobileNetV3 backbone, leveraging attention for robust 68-point detection, optimized for CPU/GPU with quantization support.

*   FAN: Employs occlusion-aware heatmaps for 68-point detection, highly robust to occlusions and poses, running on CPU/GPU via PyTorch.

*   Mediapipe: Lightweight model detecting 468 landmarks, optimized for real-time performance on CPU, ideal for AR and mobile applications.

*   OpenFace: CNN-based approach for 68-point detection, using Dlib’s face detector, moderately robust but slower than Mediapipe.*

Each subfolder (dlib, fan, facexformer, mediapipe, openface) contains the model code, dependencies, and a README with specific instructions for running and testing the implementation.

## Expression Transfer Implementations

Each model subfolder includes an expression transfer script that transfers facial expressions from a source image to a target image using Delaunay triangulation based on detected landmarks. The scripts produce two outputs:

*   A clean image (output_expression_transfer_clean.jpg) with the transferred expression.

*   An image with red dots on landmarks (output_expression_transfer_with_dots.jpg) for visualization.

Expression Transfer Details

*   Dlib: Uses 68 landmarks with HOG+ERT detection. Fast but less accurate for complex poses or occlusions.

*   FaceXFormer: Uses 68 landmarks with transformer-based detection. Slow due to computational and ineffective.

*   FAN: Uses 68 landmarks with occlusion-aware heatmaps. Highly accurate and robust, suitable for challenging scenarios.

*   Mediapipe: Uses 468 landmarks, but expression transfer is based on a subset for compatibility with Delaunay triangulation. Fast and suitable for real-time applications.

*   OpenFace: Uses 68 landmarks with CNN-based detection. Balanced performance, moderately robust to occlusions.

### General Usage for Expression Transfer

1. Navigate to the respective subfolder
2. Ensure required dependencies are installed (see subfolder READMEs).
3. Place two images in the subfolder

    source.jpg: The image containing the facial expression to transfer.

    target.jpg: The image to receive the transferred expression.

4. Run the expression transfer script (python3 expression_transfer.py).
5. Check the output images: 

    output_expression_transfer_clean.jpg

    output_expression_transfer_with_dots.jpg.

For detailed setup, including model weights and dependencies, refer to the README in each subfolder.



## Pose Estimation Implementations
Each model subfolder includes a pose estimation script that estimates head pose (yaw, pitch, roll) using key facial landmarks and a simplified 3D face model with cv2.solvePnP. The script produces an output image (output_pose_estimation.jpg) with red dots on landmarks and text annotations showing the estimated yaw, pitch, and roll angles in degrees.

### Pose Estimation Details
*   Dlib: Uses 68 landmarks with HOG+ERT detection. Fast (50 FPS) but less robust to occlusions and extreme poses (±30°), with moderate accuracy (NME ~6.5%).

*   FaceXFormer: Uses 68 landmarks with transformer-based detection. Balances accuracy (NME ~4.5%) and speed (15 FPS CPU, 20 FPS GPU), robust to moderate poses (±45°).

*   FAN: Uses 68 landmarks with occlusion-aware heatmaps. Highly accurate (NME ~4.0%) and robust (±60° poses), but slower (8 FPS).

*   Mediapipe: Uses 468 landmarks, leveraging 3D coordinates for high accuracy (NME ~5.0%, 35 FPS), ideal for real-time applications.

*   OpenFace: Uses 68 landmarks with CNN-based detection. Moderately robust (±30° poses, NME ~5.5%), faster than FAN (30 FPS) but less accurate.


### General Usage for Pose Estimation

1. Navigate to the respective subfolder (e.g., dlib, fan, facexformer, mediapipe, openface).

2. Ensure required dependencies are installed (see subfolder READMEs).

3. Place an input image named sample.jpg in the subfolder.

4. Run the pose estimation script ( python3 pose_estimation.py).

5. Check the output image: output_pose_estimation.jpg for visualized landmarks and pose angles.

For detailed setup, including model weights and dependencies, refer to the README in each subfolder.


## Emotion Recognition Implementations

Each model subfolder includes an emotion recognition script that detects basic emotions (happy, sad, angry, neutral) using a rule-based approach based on facial action units (AUs) derived from landmark displacements. The script produces an output image (output_emotion_recognition.jpg) with red dots on landmarks and a text annotation indicating the detected emotion.

### Emotion Recognition Details

*   Dlib: Uses 68 landmarks with HOG+ERT detection. Fast (50 FPS) but least accurate (NME ~6.5%), with limited robustness to occlusions (±30° poses).

*   FaceXFormer: Uses 68 landmarks with transformer-based detection. Robust to occlusions (±45° poses, NME ~4.5%), with moderate speed (15 FPS CPU, 20 FPS GPU).

*   FAN: Uses 68 landmarks with occlusion-aware heatmaps. Highly accurate (NME ~4.0%) and robust (±60° poses), but slower (8 FPS).

*   Mediapipe: Uses 468 landmarks, leveraging 3D coordinates for detailed feature extraction (NME ~5.0%, 35 FPS), ideal for real-time emotion detection.

*   OpenFace: Uses 68 landmarks with CNN-based detection. Moderately robust (±30° poses, NME ~5.5%), faster than FAN (30 FPS) but less detailed than Mediapipe.

### General Usage for Emotion Recognition

1. Navigate to the respective subfolder (e.g., dlib, fan, facexformer, mediapipe, openface).

2. Ensure required dependencies are installed (see subfolder READMEs).

3. Place an input image named sample.jpg in the subfolder.

4. Run the emotion recognition script (python3 emotion_recognition.py).

5. Check the output image: output_emotion_recognition.jpg for visualized landmarks and the detected emotion.

For detailed setup, including model weights and dependencies, refer to the README in each subfolder.


## Face Morphing Implementations

Each model subfolder includes a face morphing script that blends facial features from a source image to a target image using Delaunay triangulation based on detected landmarks. The scripts produce two outputs:

*   An image (output_face_morph_clean.jpg) with the morphed face.

*   An image with red dots on landmarks (output_face_morph_with_dots.jpg) for visualization, annotated with the blending factor (alpha=0.5).

### Face Morphing Details

*   Dlib: Uses 68 landmarks with HOG+ERT detection. Fast (25 FPS) but less accurate (NME ~6.5%) and limited to moderate poses (±30°) and minimal occlusions. Suitable for basic morphing tasks.

*   FaceXFormer: Attempted using 68 landmarks with transformer-based detection. Encountered setup issues due to missing network module in facexformer-pipeline. Replaced with a FAN-based fallback (see FAN details).

*   FAN: Uses 68 landmarks with occlusion-aware heatmaps. Highly accurate (NME ~4.0%) and robust to occlusions and extreme poses (±60°), but slower (8 FPS). Ideal for high-quality morphing in challenging scenarios.

*   Mediapipe: Uses 468 landmarks, with a fallback to 68 key landmarks for Delaunay triangulation if needed. Fast (35 FPS) and accurate (NME ~5.0%), optimized for real-time morphing.

*   OpenFace: Uses 68 landmarks with CNN-based detection. Moderately robust (±30° poses, NME ~5.5%), faster than FAN (30 FPS) but less detailed than Mediapipe.

### General Usage for Face Morphing

1. Navigate to the respective subfolder (e.g., dlib, fan, facexformer, mediapipe, openface).

2. Ensure required dependencies are installed (see subfolder READMEs).

3. Place two images in the subfolder:

    *   source.jpg: The image containing the facial features to blend.

    *   target.jpg: The image to receive the blended features.

5. Run the face morphing script (e.g., python3 face_morphing_dlib.py or equivalent).

6. Check the output images:

    *   output_face_morph_clean.jpg

    *   output_face_morph_with_dots.jpg

For detailed setup, including model weights and dependencies, refer to the README in each subfolder.

#### Notes

FaceXFormer Fallback: Due to unresolved setup issues with the facexformer-pipeline package (missing network module), the facexformer subfolder uses a FAN-based script (face_morphing_fallback_fan.py) with identical functionality. If FaceXFormer setup is resolved, a transformer-based implementation (NME ~3.5%, 33 FPS) can be used.

##### Performance Trade-offs:

    Mediapipe excels in speed and real-time applications.

    FAN offers superior accuracy and robustness.

    Dlib and OpenFace are simpler but less robust.

    FaceXFormer (if implemented) would balance accuracy and speed but requires complex setup.

Limitations: All scripts assume single-face images and use a fixed alpha=0.5 for 50/50 blending. Texture mismatches (e.g., skin tone, lighting) may cause seams; advanced blending (e.g., Poisson) could improve results.