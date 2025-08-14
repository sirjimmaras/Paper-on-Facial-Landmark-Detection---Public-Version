import torch
from face_alignment import FaceAlignment, LandmarksType
from PIL import Image, ImageDraw

class FANBackend:
    def __init__(self, device=None):
        # Use CUDA if available, otherwise CPU
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        self.fa = FaceAlignment(LandmarksType.TWO_D, device=self.device)

    def detect(self, img: Image.Image):
        # Get landmarks as a list of numpy arrays (one per face)
        landmarks = self.fa.get_landmarks_from_image(np.array(img))
        if landmarks is None:
            print("No faces detected")
            return tuple()
        faces = []
        for points in landmarks:
            # Convert landmarks to tuple of (x, y)
            points_tuple = tuple((int(x), int(y)) for x, y in points)
            faces.append(points_tuple)
        return tuple(faces)

if __name__ == "__main__":
    import numpy as np

    # Initialize FAN backend
    backend = FANBackend()

    # Load image
    img_path = "sample.jpg"
    try:
        img = Image.open(img_path).convert("RGB")
    except FileNotFoundError:
        print(f"Error: {img_path} not found. Place a face image named 'sample.jpg' in the working directory.")
        exit(1)

    # Detect landmarks
    faces = backend.detect(img)

    # Visualize landmarks
    draw = ImageDraw.Draw(img)
    for points in faces:
        for x, y in points:
            draw.ellipse((x-2, y-2, x+2, y+2), fill="red")

    output_path = "output.jpg"
    try:
        img.save(output_path)
    except Exception as e:
        print(f"Error saving output image: {e}")
        exit(1)

    # Print results
    for i, points in enumerate(faces):
        print(f"Face {i+1}: {len(points)} landmarks")
    print(f"Output saved to {output_path}")