# Import necessary libraries
import mediapipe as mp
import numpy as np
from PIL import Image
from typing import Tuple

# Data class to hold facial landmarks
class FaceData:
    def __init__(self, points=None):
        self.points = points or ()  # Default to empty tuple if no points provided

# Abstract backend class
class Backend:
    def detect(self, img): pass  # Must be implemented by subclasses

# Backend implementation using MediaPipe for facial landmark detection
class MediapipeBackend(Backend):
    def __init__(self):
        self.device = "cpu"  # MediaPipe only runs on CPU
        print(f"Using device: {self.device}")
        
        # Initialize MediaPipe face mesh module
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,           # Process static images
            max_num_faces=5,                  # Detect up to 5 faces
            refine_landmarks=True,            # Refine landmarks around eyes and lips
            min_detection_confidence=0.5      # Confidence threshold for detection
        )

    # Detect facial landmarks in the given image
    def detect(self, img: Image) -> Tuple[FaceData]:
        img_width, img_height = img.size
        img_rgb = np.array(img.convert("RGB"))  # Convert to RGB for MediaPipe
        results = self.face_mesh.process(img_rgb)  # Process the image
        
        if not results.multi_face_landmarks:
            print("No faces detected")
            return tuple()  # Return empty tuple if no faces found
        
        faces = []
        for face_landmarks in results.multi_face_landmarks:
            points = []
            for lm in face_landmarks.landmark:
                x, y = int(lm.x * img_width), int(lm.y * img_height)  # Scale normalized coordinates
                points.append((x, y))
            faces.append(FaceData(tuple(points)))  # Store points in FaceData
        
        print(f"Detected {len(faces)} faces")
        return tuple(faces)
