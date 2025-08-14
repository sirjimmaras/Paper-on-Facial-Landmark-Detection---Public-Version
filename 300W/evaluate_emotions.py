import os
import numpy as np
from PIL import Image
import dlib
import time
import shutil
from typing import Tuple, Dict, List

# Helper class to represent a rectangle bounding box
class Rectangle:
    def __init__(self, left, top, right, bottom):
        # Initialize rectangle coordinates
        self.left, self.top, self.right, self.bottom = left, top, right, bottom
    
    @property
    def width(self): 
        # Width of the rectangle
        return self.right - self.left
    
    @property
    def height(self): 
        # Height of the rectangle
        return self.bottom - self.top

# Class to hold face landmark points
class FaceData:
    def __init__(self, points=None):
        # Store 2D points as a tuple; default empty tuple if None
        self.points = points or ()

# Backend class using Dlib library for face detection and landmark prediction
class DlibBackend:
    def __init__(self):
        self.device = "cpu"  # Dlib runs on CPU by default
        print(f"Dlib using device: {self.device}")
        # Path to the dlib 68-point shape predictor model
        model_path = os.path.expanduser("~/2024/Facial_Landmark_Detection_Paper/models/dlib/shape_predictor_68_face_landmarks.dat")
        # Check if model file exists
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
        try:
            # Initialize dlib frontal face detector
            self.face_detector = dlib.get_frontal_face_detector()
            # Initialize landmark predictor with the model file
            self.landmark_predictor = dlib.shape_predictor(model_path)
        except Exception as e:
            print(f"Error initializing Dlib: {e}")
            raise

    def detect(self, img: Image.Image, bbox: List[int] = None) -> Tuple[FaceData]:
        # Convert PIL Image to numpy array for dlib processing
        img_np = np.array(img)
        try:
            # Use given bounding box if valid; else run face detector
            if bbox and all(isinstance(x, (int, float)) for x in bbox) and bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                # Create dlib rectangle from bounding box
                rect = dlib.rectangle(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
                rects = [rect]  # Use provided bbox as single detection
            else:
                # Detect faces using dlib face detector
                rects = self.face_detector(img_np, 1)
            if not rects:
                # No faces detected, return empty tuple
                return tuple()
            faces = []
            # For each detected face rectangle, predict landmarks
            for rect in rects:
                landmarks = self.landmark_predictor(img_np, rect)
                # Extract (x,y) coordinates for 68 landmarks as int tuples
                points = tuple((int(landmarks.part(i).x), int(landmarks.part(i).y)) for i in range(68))
                faces.append(FaceData(points))
            # Return tuple of FaceData objects
            return tuple(faces)
        except Exception as e:
            print(f"Dlib detection error: {e}")
            return tuple()

# Backend class using OpenFace approach (here same dlib models as placeholder)
class OpenFaceBackend:
    def __init__(self):
        self.device = "cpu"  # OpenFace CPU usage
        print(f"OpenFace using device: {self.device}")
        model_path = os.path.expanduser("~/2024/Facial_Landmark_Detection_Paper/models/dlib/shape_predictor_68_face_landmarks.dat")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
        try:
            # Initialize dlib detector and predictor (same as DlibBackend)
            self.face_detector = dlib.get_frontal_face_detector()
            self.landmark_predictor = dlib.shape_predictor(model_path)
        except Exception as e:
            print(f"Error initializing OpenFace: {e}")
            raise

    def detect(self, img: Image.Image, bbox: List[int] = None) -> Tuple[FaceData]:
        img_np = np.array(img)
        try:
            # Use provided bbox if valid, otherwise detect faces
            if bbox and all(isinstance(x, (int, float)) for x in bbox) and bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                rect = dlib.rectangle(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
                rects = [rect]
            else:
                rects = self.face_detector(img_np, 1)
            if not rects:
                return tuple()
            faces = []
            for rect in rects:
                landmarks = self.landmark_predictor(img_np, rect)
                points = tuple((int(landmarks.part(i).x), int(landmarks.part(i).y)) for i in range(68))
                faces.append(FaceData(points))
            return tuple(faces)
        except Exception as e:
            print(f"OpenFace detection error: {e}")
            return tuple()

# Compute facial features from 68 2D landmark points
def compute_features(points_2d: list) -> dict:
    # Key facial landmarks for features
    left_mouth, right_mouth = points_2d[48], points_2d[54]
    left_eye_outer, left_eye_inner = points_2d[36], points_2d[39]
    right_eye_outer, right_eye_inner = points_2d[45], points_2d[42]
    left_brow_inner, right_brow_inner = points_2d[21], points_2d[22]
    upper_lip, lower_lip = points_2d[51], points_2d[57]

    # Face width approximated by distance between eyes
    face_width = np.linalg.norm(np.array(right_eye_outer) - np.array(left_eye_outer))
    face_width = max(face_width, 1.0)  # Avoid zero division

    # Mouth width normalized by face width
    mouth_width = np.linalg.norm(np.array(right_mouth) - np.array(left_mouth)) / face_width
    # Mouth openness normalized by face width
    mouth_openness = np.linalg.norm(np.array(upper_lip) - np.array(lower_lip)) / face_width

    # Calculate eye openness as vertical/horizontal ratio for left eye
    left_eye_top, left_eye_bottom = points_2d[37], points_2d[41]
    left_eye_openness = np.linalg.norm(np.array(left_eye_top) - np.array(left_eye_bottom)) / np.linalg.norm(np.array(left_eye_outer) - np.array(left_eye_inner))
    # Same for right eye
    right_eye_top, right_eye_bottom = points_2d[44], points_2d[46]
    right_eye_openness = np.linalg.norm(np.array(right_eye_top) - np.array(right_eye_bottom)) / np.linalg.norm(np.array(right_eye_outer) - np.array(right_eye_inner))
    # Average eye openness
    eye_openness = (left_eye_openness + right_eye_openness) / 2

    # Helper function to calculate angle between two points in degrees
    def angle_between_points(p1, p2):
        delta = np.array(p2) - np.array(p1)
        return np.degrees(np.arctan2(delta[1], delta[0]))

    # Calculate brow angle relative to eyes
    left_brow_angle = angle_between_points(left_eye_outer, left_brow_inner)
    right_brow_angle = angle_between_points(right_eye_outer, right_brow_inner)
    brow_angle = (left_brow_angle + right_brow_angle) / 2

    # Return computed features in a dictionary
    return {
        "mouth_width": mouth_width,
        "mouth_openness": mouth_openness,
        "eye_openness": eye_openness,
        "brow_angle": brow_angle
    }

# Recognize emotion based on facial features using thresholding rules
def recognize_emotion(features: dict, debug=False) -> str:
    mouth_width = features["mouth_width"]
    mouth_openness = features["mouth_openness"]
    eye_openness = features["eye_openness"]
    brow_angle = features["brow_angle"]

    # Thresholds tuned to differentiate emotions
    thresholds = {
        "happy_mouth_width": 0.50,     # decrease to make it more pronounced
        "happy_eye_openness": 0.20,    # increase to make it more pronounced
        "sad_mouth_openness": 0.10,    # decrease to make it more pronounced
        "sad_brow_angle": -5.0,        # decrease to make it more pronounced
        "angry_brow_angle": -70.0,     # increase to make it more pronounced
        "angry_eye_openness": 0.25     # increase to make it more pronounced
    }

    # Optional debug print of feature values
    # if debug:
    #     print(f"Features: mouth_width={mouth_width:.3f}, mouth_openness={mouth_openness:.3f}, "
    #           f"eye_openness={eye_openness:.3f}, brow_angle={brow_angle:.2f}")

    # Rule-based emotion classification
    if mouth_width > thresholds["happy_mouth_width"] and eye_openness < thresholds["happy_eye_openness"]:
        return "Happy"
    elif mouth_openness > thresholds["sad_mouth_openness"] and brow_angle > thresholds["sad_brow_angle"]:
        return "Sad"
    elif brow_angle < thresholds["angry_brow_angle"] and eye_openness < thresholds["angry_eye_openness"]:
        return "Angry"
    return "Neutral"

# Process single image through all backends and return detected emotions
def process_image(img_path: str, bbox: List[int], backends: Dict[str, object], debug=False) -> Dict[str, str]:
    # Load image and convert to RGB
    img = Image.open(img_path).convert("RGB")
    emotions = {}
    # Iterate through each backend
    for name, backend in backends.items():
        start_time = time.time()
        faces = backend.detect(img, bbox)
        elapsed = time.time() - start_time
        # Timeout detection for long processing
        if elapsed > 5:
            emotions[name] = "Timeout"
        elif faces:
            # Compute features on first detected face
            features = compute_features(faces[0].points)
            # Recognize emotion from features
            emotions[name] = recognize_emotion(features, debug)
        else:
            # No face detected case
            emotions[name] = "No Face"
    return emotions

# Main evaluation function to process images and save results
def evaluate_emotions(test_list_path: str, output_file: str, disagreement_file: str = None):
    # Initialize backends to run
    backends = {
        "Dlib": DlibBackend(),
        "OpenFace": OpenFaceBackend()
    }
    results_dir = os.path.dirname(output_file)
    os.makedirs(results_dir, exist_ok=True)
    # Create subdirectories for emotions to organize images
    for emotion in ["happy", "sad", "angry", "neutral"]:
        os.makedirs(os.path.join(results_dir, emotion), exist_ok=True)

    results = []
    # Dictionary to keep count of detected emotions per backend
    emotion_counts = {"Happy": 0, "Sad": 0, "Angry": 0, "Neutral": 0, "No Face": 0, "Timeout": 0}
    total_images = 0

    # Verify test list file exists before processing
    if not os.path.exists(test_list_path):
        print(f"Error: Test list file not found at {test_list_path}")
        return

    # Read test list file lines (image paths and bounding boxes)
    with open(test_list_path, 'r') as f:
        lines = f.readlines()
        print(f"Processing {len(lines)} images from {test_list_path}")

    # Loop over each image line in test list
    for i, line in enumerate(lines):
        # Debug enabled for first 5 images if uncommented in recognize_emotion
        debug = i < 5
        try:
            img_path, pts_path, x1, y1, x2, y2 = line.strip().split()
            bbox = [int(x1), int(y1), int(x2), int(y2)]
            total_images += 1
            # Process image with backends to get emotion predictions
            emotions = process_image(img_path, bbox, backends, debug)
            dlib_emotion, openface_emotion = emotions["Dlib"], emotions["OpenFace"]
            # Append results for output writing
            results.append((os.path.basename(img_path), dlib_emotion, openface_emotion))
            # Count emotions for statistics
            for emotion in emotions.values():
                emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

            # If both backends agree and face detected, copy image to respective emotion folder
            if dlib_emotion == openface_emotion and dlib_emotion not in ["No Face", "Timeout"]:
                emotion_folder = os.path.join(results_dir, dlib_emotion.lower())
                shutil.copy2(img_path, os.path.join(emotion_folder, os.path.basename(img_path)))
        except Exception as e:
            print(f"Error processing line {i+1}: {e}")
            continue

    # Write all emotion recognition results to output file
    try:
        with open(output_file, 'w') as f:
            f.write("Image\tDlib\tOpenFace\n")
            for img_name, dlib_emotion, openface_emotion in results:
                f.write(f"{img_name}\t{dlib_emotion}\t{openface_emotion}\n")
        print(f"Results written to {output_file}")
    except Exception as e:
        print(f"Error writing to {output_file}: {e}")

    # Optionally write disagreements where backends differ (excluding no face or timeout)
    if disagreement_file and os.path.exists(output_file):
        disagreements = [r for r in results if len(set(r[1:])) > 1 and "No Face" not in r[1:] and "Timeout" not in r[1:]]
        if disagreements:
            try:
                with open(disagreement_file, 'w') as f:
                    f.write("Image\tDlib\tOpenFace\n")
                    for img_name, dlib_emotion, openface_emotion in disagreements:
                        f.write(f"{img_name}\t{dlib_emotion}\t{openface_emotion}\n")
                print(f"Disagreements written to {disagreement_file}")
            except Exception as e:
                print(f"Error writing to {disagreement_file}: {e}")

    # Print statistics for detected emotions
    total_detections = total_images  # Number of images processed
    print("\nEmotion Recognition Statistics:")
    # Counts are doubled since two backends contribute per image, so divide by 2
    for emotion, count in emotion_counts.items():
        newcount = count / 2
        percentage = (newcount / total_detections) * 100 if total_detections > 0 else 0
        print(f"{emotion}: {newcount} ({percentage:.2f}%)")

    # Print disagreements to console
    disagreements = [r for r in results if len(set(r[1:])) > 1 and "No Face" not in r[1:] and "Timeout" not in r[1:]]
    if disagreements:
        print("\nDisagreements (where methods differ and all detected a face):")
        for img_name, dlib_emotion, openface_emotion in disagreements:
            print(f"{img_name}: Dlib={dlib_emotion}, OpenFace={openface_emotion}")

# Main execution starts here
if __name__ == "__main__":
    # Define paths to test dataset lists
    test_lists = {
        "Common": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_common.lst",
        "Challenging": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_challenging.lst",
        "Full": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_full.lst"
    }
    # Base output directory for emotion recognition results
    output_base = os.path.expanduser("~/2024/Facial_Landmark_Detection_Paper/300W/results/emotion_results")

    # Iterate over each dataset subset and evaluate emotions
    for subset, list_path in test_lists.items():
        output_file = os.path.join(os.path.expanduser(output_base), f"{subset}_emotion_comparison.txt")
        # Write disagreement files for subsets except Full
        disagreement_file = os.path.join(os.path.expanduser(output_base), f"{subset}_disagreements.txt") if subset != "Full" else None
        print(f"\nProcessing {subset} subset...")
        evaluate_emotions(os.path.expanduser(list_path), output_file, disagreement_file)
