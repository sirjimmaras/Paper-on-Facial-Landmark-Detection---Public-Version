# Import necessary libraries
import dlib
import numpy as np
from PIL import Image, ImageDraw
import os
from typing import Tuple

# Simple rectangle class to store bounding box coordinates
class Rectangle:
    def __init__(self, left, top, right, bottom):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom

    # Property to calculate width of the rectangle
    @property
    def width(self): return self.right - self.left

    # Property to calculate height of the rectangle
    @property
    def height(self): return self.bottom - self.top

# Container for detected face data: bounding box and landmarks
class FaceData:
    def __init__(self, rect=None, points=None):
        self.rect = rect
        self.points = points or ()  # Default to empty tuple if no points provided

# Abstract backend class
class Backend:
    def detect(self, img): pass  # Interface method for detection

# Concrete backend implementation using dlib
class OpenFaceBackend(Backend):
    def __init__(self):
        self.device = "cpu"  # Set computation device
        print(f"Using device: {self.device}")
        try:
            # Load face detector
            self.face_detector = dlib.get_frontal_face_detector()
            # Load landmark predictor (68 facial landmarks)
            self.landmark_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
            # Load CNN-based face detector for alignment (not used in detect here)
            self.alignment = dlib.cnn_face_detection_model_v1("mmod_human_face_detector.dat")
        except Exception as e:
            print(f"Error initializing OpenFace components: {e}")
            raise

    # Detect faces and facial landmarks in the given image
    def detect(self, img: Image) -> Tuple[FaceData]:
        img_width, img_height = img.size
        try:
            # Convert image to numpy array and grayscale
            img_np = np.array(img)
            gray = np.array(img.convert('L'))

            # Detect faces in the grayscale image
            rects = self.face_detector(gray, 1)
            print(f"Detected {len(rects)} faces")
        except Exception as e:
            print(f"Error in face detection: {e}")
            return tuple()

        faces = []
        for rect in rects:
            # Convert dlib rectangle to custom Rectangle class
            dlib_rect = Rectangle(rect.left(), rect.top(), rect.right(), rect.bottom())

            # Predict 68 facial landmarks for the detected face
            landmarks = self.landmark_predictor(img_np, rect)

            # Extract landmark coordinates into a list of (x, y) tuples
            points = [(int(landmarks.part(i).x), int(landmarks.part(i).y)) for i in range(68)]

            # Create FaceData object and add it to results
            faces.append(FaceData(dlib_rect, tuple(points)))

        return tuple(faces)
