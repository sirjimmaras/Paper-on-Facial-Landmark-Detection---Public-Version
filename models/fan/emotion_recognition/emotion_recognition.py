import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Tuple
from face_alignment import FaceAlignment, LandmarksType

class FaceData:
    def __init__(self, points=None):
        self.points = points or ()

class FANBackend:
    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        try:
            self.fa = FaceAlignment(LandmarksType.TWO_D, device=self.device)
        except Exception as e:
            print(f"Error initializing FAN: {e}")
            raise

    def detect(self, img: Image.Image) -> Tuple[FaceData]:
        try:
            landmarks = self.fa.get_landmarks_from_image(np.array(img))
            if landmarks is None:
                print("No faces detected")
                return tuple()
            faces = []
            for points in landmarks:
                points_tuple = tuple((int(x), int(y)) for x, y in points)
                faces.append(FaceData(points_tuple))
            print(f"Detected {len(faces)} face(s)")
            return tuple(faces)
        except Exception as e:
            print(f"Error in face detection: {e}")
            return tuple()

def compute_features(points_2d: list) -> dict:
    """
    Compute facial features for emotion recognition based on landmarks.
    Returns a dictionary of features (distances, ratios, angles).
    """
    # Key landmarks (FAN 68-point indices)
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
    backend = FANBackend()
    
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