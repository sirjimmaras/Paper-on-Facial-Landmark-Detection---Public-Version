import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Tuple

class FaceData:
    def __init__(self, points=None, points_3d=None):
        self.points = points or ()  # 2D points (x, y)
        self.points_3d = points_3d or ()  # 3D points (x, y, z)

class MediapipeBackend:
    def __init__(self):
        self.device = "cpu"
        print(f"Using device: {self.device}")
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )

    def detect(self, img: Image.Image) -> Tuple[FaceData]:
        img_width, img_height = img.size
        img_rgb = np.array(img.convert("RGB"))
        results = self.face_mesh.process(img_rgb)
        if not results.multi_face_landmarks:
            print("No face detected")
            return tuple()
        
        faces = []
        for face_landmarks in results.multi_face_landmarks:
            points_2d = []
            points_3d = []
            for lm in face_landmarks.landmark:
                x, y = int(lm.x * img_width), int(lm.y * img_height)
                z = lm.z * img_width  # Scale z to image width for consistency
                points_2d.append((x, y))
                points_3d.append((x, y, z))
            faces.append(FaceData(tuple(points_2d), tuple(points_3d)))
        print(f"Detected {len(faces)} face(s)")
        return tuple(faces)

def compute_features(points_2d: list) -> dict:
    """
    Compute facial features for emotion recognition based on landmarks.
    Returns a dictionary of features (distances, ratios, angles).
    """
    # Key landmarks (Mediapipe indices)
    left_mouth = points_2d[61]    # Left mouth corner
    right_mouth = points_2d[291]  # Right mouth corner
    left_eye_outer = points_2d[33]   # Left eye outer corner
    left_eye_inner = points_2d[133]   # Left eye inner
    right_eye_outer = points_2d[263]  # Right eye outer corner
    right_eye_inner = points_2d[362]   # Right eye inner
    left_brow_inner = points_2d[70]    # Left eyebrow inner
    right_brow_inner = points_2d[300]  # Right eyebrow inner
    upper_lip = points_2d[0]      # Upper lip center
    lower_lip = points_2d[17]     # Lower lip center

    # Normalize distances by face width (eye-to-eye distance)
    face_width = np.sqrt((right_eye_outer[0] - left_eye_outer[0])**2 + 
                        (right_eye_outer[1] - left_eye_outer[1])**2)
    if face_width == 0:
        face_width = 1  # Prevent division by zero

    # Features
    # 1. Mouth width (AU12: smile)
    mouth_width = np.sqrt((right_mouth[0] - left_mouth[0])**2 + 
                         (right_mouth[1] - left_mouth[1])**2) / face_width
    
    # 2. Mouth openness (AU25: mouth open)
    mouth_openness = np.sqrt((upper_lip[0] - lower_lip[0])**2 + 
                            (upper_lip[1] - lower_lip[1])**2) / face_width
    
    # 3. Eye openness (AU6: squinting, AU7: narrowing)
    left_eye_openness = np.sqrt((left_eye_outer[0] - left_eye_inner[0])**2 + 
                               (left_eye_outer[1] - left_eye_inner[1])**2) / face_width
    right_eye_openness = np.sqrt((right_eye_outer[0] - right_eye_inner[0])**2 + 
                                (right_eye_outer[1] - right_eye_inner[1])**2) / face_width
    eye_openness = (left_eye_openness + right_eye_openness) / 2
    
    # 4. Brow angle (AU1: inner brow raise, AU4: brow lower)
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
    happy_mouth_width = 0.5  # Wide mouth for smile
    happy_eye_openness = 0.2  # Squinted eyes
    sad_mouth_openness = 0.3  # Slightly open mouth
    sad_brow_angle = 10.0     # Raised inner brows
    angry_brow_angle = -10.0  # Lowered brows
    angry_eye_openness = 0.15 # Narrowed eyes

    # Happy: Wide mouth, squinted eyes
    if mouth_width > happy_mouth_width and eye_openness < happy_eye_openness:
        return "Happy"
    
    # Sad: Slightly open mouth, raised inner brows
    if mouth_openness > sad_mouth_openness and brow_angle > sad_brow_angle:
        return "Sad"
    
    # Angry: Lowered brows, narrowed eyes
    if brow_angle < angry_brow_angle and eye_openness < angry_eye_openness:
        return "Angry"
    
    # Neutral: Default if no strong AU patterns
    return "Neutral"

def emotion_recognition(img_path: str, output_path: str):
    backend = MediapipeBackend()
    
    try:
        img = Image.open(img_path).convert("RGB")
    except FileNotFoundError as e:
        print(f"Error: Image not found - {e}")
        return
    except Exception as e:
        print(f"Error loading image: {e}")
        return
    
    faces = backend.detect(img)
    
    if not faces:
        print("Emotion recognition failed: No face detected")
        return
    
    points_2d = faces[0].points
    
    # Compute facial features
    features = compute_features(points_2d)
    
    # Recognize emotion
    emotion = recognize_emotion(features)
    
    # Draw landmarks and emotion annotation
    img_np = np.array(img)
    img_with_annotations = Image.fromarray(img_np.copy())
    draw = ImageDraw.Draw(img_with_annotations)
    
    # Draw red dots for landmarks
    for x, y in points_2d:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    
    # Add emotion annotation (text)
    try:
        font = ImageFont.truetype("arial.ttf", 20)  # Use default font if available
    except:
        font = ImageFont.load_default()  # Fallback to default PIL font
    draw.text((10, 10), f"Emotion: {emotion}", fill="black", font=font)
    
    try:
        img_with_annotations.save(output_path)
        print(f"Output saved to {output_path}")
        print(f"Detected Emotion: {emotion}")
    except Exception as e:
        print(f"Error saving output image: {e}")

if __name__ == "__main__":
    img_path = "sample.jpg"
    output_path = "output_emotion_recognition.jpg"
    emotion_recognition(img_path, output_path)