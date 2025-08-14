import cv2
import numpy as np
from facexformer_pipeline import FacexformerPipeline

def compute_features(points_2d: list) -> dict:
    """
    Compute facial features for emotion recognition based on landmarks.
    Returns a dictionary of features (distances, ratios, angles).
    """
    if len(points_2d) < 68:
        return {"mouth_width": 0, "mouth_openness": 0, "eye_openness": 0, "brow_angle": 0}

    # Key landmarks (FaceXFormer 68-point indices)
    left_mouth = points_2d[48]    # Left mouth corner (landmark 48)
    right_mouth = points_2d[54]   # Right mouth corner (landmark 54)
    left_eye_outer = points_2d[36]   # Left eye outer corner (landmark 36)
    left_eye_inner = points_2d[39]   # Left eye inner (landmark 39)
    right_eye_outer = points_2d[45]  # Right eye outer corner (landmark 45)
    right_eye_inner = points_2d[42]  # Right eye inner (landmark 42)
    left_brow_inner = points_2d[21]  # Left eyebrow inner (landmark 21)
    right_brow_inner = points_2d[22] # Right eyebrow inner (landmark 22)
    upper_lip = points_2d[51]     # Upper lip center (landmark 51)
    lower_lip = points_2d[57]     # Lower lip center (landmark 57)

    # Normalize distances by face width (eye-to-eye distance)
    face_width = np.sqrt((right_eye_outer[0] - left_eye_outer[0])**2 + 
                         (right_eye_outer[1] - left_eye_outer[1])**2)
    if face_width == 0:
        face_width = 1  # Prevent division by zero

    # Features
    mouth_width = np.sqrt((right_mouth[0] - left_mouth[0])**2 + 
                          (right_mouth[1] - left_mouth[1])**2) / face_width
    mouth_openness = np.sqrt((upper_lip[0] - lower_lip[0])**2 + 
                             (upper_lip[1] - lower_lip[1])**2) / face_width
    left_eye_openness = np.sqrt((left_eye_outer[0] - left_eye_inner[0])**2 + 
                                (left_eye_outer[1] - left_eye_inner[1])**2) / face_width
    right_eye_openness = np.sqrt((right_eye_outer[0] - right_eye_inner[0])**2 + 
                                 (right_eye_outer[1] - right_eye_inner[1])**2) / face_width
    eye_openness = (left_eye_openness + right_eye_openness) / 2
    left_brow_angle = np.arctan2(left_brow_inner[1] - left_eye_outer[1], 
                                 left_brow_inner[0] - left_eye_outer[0]) * 180 / np.pi
    right_brow_angle = np.arctan2(right_brow_inner[1] - right_eye_outer[1], 
                                  right_brow_inner[0] - right_eye_outer[0]) * 180 / np.pi
    brow_angle = (left_brow_angle + right_brow_angle) / 2

    return {
        "mouth_width": mouth_width,
        "mouth_openness": mouth_openness,
        "eye_openness": eye_openness,
        "brow_angle": brow_angle
    }

def recognize_emotion(features: dict) -> str:
    """
    Recognize emotion based on facial features using rule-based logic.
    Returns the detected emotion (happy, sad, angry, neutral).
    """
    mouth_width = features["mouth_width"]
    mouth_openness = features["mouth_openness"]
    eye_openness = features["eye_openness"]
    brow_angle = features["brow_angle"]

    # Thresholds (empirical)
    happy_mouth_width = 0.5
    happy_eye_openness = 0.2
    sad_mouth_openness = 0.3
    sad_brow_angle = 10.0
    angry_brow_angle = -10.0
    angry_eye_openness = 0.15

    if mouth_width > happy_mouth_width and eye_openness < happy_eye_openness:
        return "Happy"
    if mouth_openness > sad_mouth_openness and brow_angle > sad_brow_angle:
        return "Sad"
    if brow_angle < angry_brow_angle and eye_openness < angry_eye_openness:
        return "Angry"
    return "Neutral"

# Initialize the pipeline with landmark detection task
pipeline = FacexformerPipeline(debug=True, tasks=['landmark'])

# Load the input image
img = cv2.imread('sample.jpg')
if img is None:
    print("Error: Image not found")
    exit(1)

# Run the model to detect landmarks
results = pipeline.run_model(img)

# Extract the landmarks from the results (assuming single face for simplicity)
landmarks = results.get('landmarks', [])

if not landmarks:
    print("Emotion recognition failed: No landmarks detected")
    exit(1)

# Compute facial features and recognize emotion
features = compute_features(landmarks)
emotion = recognize_emotion(features)

# Draw red dots for landmarks
for x, y in landmarks:
    cv2.circle(img, (int(x), int(y)), 2, (0, 0, 255), -1)  # Red dots with radius 2

# Add emotion annotation
cv2.putText(img, f"Emotion: {emotion}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

# Save the output image
output_path = 'output_with_emotion.jpg'
cv2.imwrite(output_path, img)
print(f"Output saved to {output_path}")
print(f"Detected Emotion: {emotion}")