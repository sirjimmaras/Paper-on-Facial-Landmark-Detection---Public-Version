import dlib
import numpy as np
from PIL import Image, ImageDraw
import os
from typing import Tuple

# Class to represent a rectangular bounding box
class Rectangle:
    def __init__(self, left, top, right, bottom):
        # Initialize rectangle coordinates
        self.left, self.top, self.right, self.bottom = left, top, right, bottom
    
    @property
    def width(self):
        # Calculate width of rectangle
        return self.right - self.left
    
    @property
    def height(self):
        # Calculate height of rectangle
        return self.bottom - self.top

# Class to store detected face information: bounding rectangle and landmark points
class FaceData:
    def __init__(self, rect=None, points=None):
        # rect: Rectangle instance representing face bounding box
        # points: tuple of (x, y) landmark coordinates
        self.rect = rect
        self.points = points or ()

# Abstract base class for face detection backends
class Backend:
    def detect(self, img):
        # Method to be overridden for detecting faces in an image
        pass

# Dlib-based face detection and landmark prediction backend
class DlibBackend(Backend):
    def __init__(self):
        # Use CPU since dlib runs on CPU by default
        self.device = "cpu"
        print(f"Using device: {self.device}")
        try:
            # Initialize dlib's frontal face detector
            self.face_detector = dlib.get_frontal_face_detector()
            # Load pre-trained 68-point shape predictor model file
            self.landmark_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        except Exception as e:
            # Print error if initialization fails and re-raise
            print(f"Error initializing Dlib components: {e}")
            raise

    def detect(self, img: Image) -> Tuple[FaceData]:
        # Get image dimensions for bounding box clamping
        img_width, img_height = img.size
        try:
            # Convert PIL image to numpy array for dlib processing
            img_np = np.array(img)
            # Detect face bounding boxes
            rects = self.face_detector(img_np)
            print(f"Detected {len(rects)} faces")
        except Exception as e:
            # Handle detection errors gracefully
            print(f"Error in face detection: {e}")
            return tuple()
        
        # Prepare list to store FaceData results; initialize with empty FaceData objects
        faces = [FaceData()] * len(rects)
        
        # Iterate over each detected face rectangle
        for face_idx, rect in enumerate(rects):
            # Convert dlib rectangle to custom Rectangle class
            dlib_rect = Rectangle(rect.left(), rect.top(), rect.right(), rect.bottom())
            # Calculate dilation (25%) to extend bounding box around face
            width_dilation, height_dilation = dlib_rect.width * 0.25, dlib_rect.height * 0.25
            # Adjust rectangle boundaries with dilation, clamped to image borders
            dlib_rect.left = max(0, int(dlib_rect.left - width_dilation))
            dlib_rect.top = max(0, int(dlib_rect.top - height_dilation))
            dlib_rect.right = min(img_width, int(dlib_rect.right + width_dilation))
            dlib_rect.bottom = min(img_height, int(dlib_rect.bottom + height_dilation))
            # Predict facial landmarks for the face rectangle
            landmarks = self.landmark_predictor(img_np, rect)
            # Extract (x, y) tuples for all 68 landmark points
            points = [(int(landmarks.part(i).x), int(landmarks.part(i).y)) for i in range(68)]
            # Store the rectangle and landmarks in FaceData for this face
            faces[face_idx] = FaceData(dlib_rect, tuple(points))
        
        # Return all detected faces as a tuple
        return tuple(faces)

# Main block to run detection when script executed directly
if __name__ == "__main__":
    # Initialize the DlibBackend for face detection and landmark prediction
    try:
        backend = DlibBackend()
    except Exception as e:
        print(f"Error initializing backend: {e}")
        exit(1)
    
    # Define path to input image (expected in models/dlib folder)
    img_path = "sample.jpg"
    try:
        # Load and convert image to RGB format
        img = Image.open(img_path).convert("RGB")
    except FileNotFoundError:
        # Handle missing image file error
        print(f"Error: {img_path} not found. Place a face image named 'sample.jpg' in models/dlib/.")
        exit(1)
    except Exception as e:
        # Handle any other errors loading image
        print(f"Error loading image: {e}")
        exit(1)
    
    # Run face detection and landmark prediction on the image
    try:
        faces = backend.detect(img)
    except Exception as e:
        print(f"Error during detection: {e}")
        exit(1)
    
    # Draw detected landmarks as red circles on the image
    draw = ImageDraw.Draw(img)
    for face in faces:
        for x, y in face.points:
            draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    
    # Output path for saving the annotated image
    output_path = "output.jpg"
    try:
        # Save the image with drawn landmarks
        img.save(output_path)
    except Exception as e:
        print(f"Error saving output image: {e}")
        exit(1)
    
    # Print number of landmarks detected for each face
    for i, face in enumerate(faces):
        print(f"Face {i+1}: {len(face.points)} landmarks")
    print(f"Output saved to {output_path}")
