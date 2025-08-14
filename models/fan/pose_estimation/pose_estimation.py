import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Tuple
import cv2
from face_alignment import FaceAlignment, LandmarksType

class FaceData:
    def __init__(self, points=None):
        self.points = points or ()

class FANBackend:
    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        self.fa = FaceAlignment(LandmarksType.TWO_D, device=self.device)

    def detect(self, img: Image.Image) -> Tuple[FaceData]:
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

def estimate_pose(points_2d: list) -> Tuple[float, float, float]:
    """
    Estimate head pose (yaw, pitch, roll) using 2D landmarks.
    Returns (yaw, pitch, roll) in degrees.
    """
    # Key landmarks (indices from FAN 68-point model)
    nose_tip = points_2d[30]       # Nose tip (landmark 30)
    chin = points_2d[8]            # Chin (landmark 8)
    left_eye = points_2d[36]       # Left eye outer corner (landmark 36)
    right_eye = points_2d[45]      # Right eye outer corner (landmark 45)
    left_mouth = points_2d[48]     # Left mouth corner (landmark 48)
    right_mouth = points_2d[54]    # Right mouth corner (landmark 54)

    # Simplified 3D face model (reference points for frontal face, in arbitrary units)
    model_points = np.array([
        [0.0, 0.0, 0.0],           # Nose tip
        [0.0, -330.0, -65.0],      # Chin
        [-225.0, 170.0, -135.0],   # Left eye outer
        [225.0, 170.0, -135.0],    # Right eye outer
        [-150.0, -150.0, -125.0],  # Left mouth corner
        [150.0, -150.0, -125.0]    # Right mouth corner
    ], dtype=np.float32)

    # Image points (2D projections)
    image_points = np.array([
        [nose_tip[0], nose_tip[1]],
        [chin[0], chin[1]],
        [left_eye[0], left_eye[1]],
        [right_eye[0], right_eye[1]],
        [left_mouth[0], left_mouth[1]],
        [right_mouth[0], right_mouth[1]]
    ], dtype=np.float32)

    # Camera parameters (approximation)
    img_width = 640  # Default width, adjust based on image
    focal_length = img_width  # Simplified focal length (approximated as image width)
    camera_matrix = np.array([
        [focal_length, 0, img_width / 2],
        [0, focal_length, img_width / 2],
        [0, 0, 1]
    ], dtype=np.float32)

    # Solve PnP to get rotation and translation
    dist_coeffs = np.zeros((4, 1))  # Assume no lens distortion
    success, rvec, tvec = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs)

    if not success:
        print("Pose estimation failed")
        return 0.0, 0.0, 0.0

    # Convert rotation vector to rotation matrix
    rmat, _ = cv2.Rodrigues(rvec)
    
    # Extract yaw, pitch, roll from rotation matrix
    yaw = np.arctan2(rmat[2, 0], rmat[2, 2]) * 180 / np.pi
    pitch = np.arctan2(-rmat[2, 1], np.sqrt(rmat[2, 0]**2 + rmat[2, 2]**2)) * 180 / np.pi
    roll = np.arctan2(rmat[1, 0], rmat[0, 0]) * 180 / np.pi

    return yaw, pitch, roll

def pose_estimation(img_path: str, output_path: str):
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
        print("Pose estimation failed: No face detected")
        return
    
    points_2d = faces[0].points
    
    # Estimate pose
    yaw, pitch, roll = estimate_pose(points_2d)
    
    # Draw landmarks and pose annotations
    img_np = np.array(img)
    img_with_annotations = Image.fromarray(img_np.copy())
    draw = ImageDraw.Draw(img_with_annotations)
    
    # Draw red dots for landmarks
    for x, y in points_2d:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    
    # Add pose annotations (text)
    try:
        font = ImageFont.truetype("arial.ttf", 20)  # Use default font if available
    except:
        font = ImageFont.load_default()  # Fallback to default PIL font
    draw.text((10, 10), f"Yaw: {yaw:.2f}°", fill="black", font=font)
    draw.text((10, 40), f"Pitch: {pitch:.2f}°", fill="black", font=font)
    draw.text((10, 70), f"Roll: {roll:.2f}°", fill="black", font=font)
    
    try:
        img_with_annotations.save(output_path)
        print(f"Output saved to {output_path}")
        print(f"Estimated Pose - Yaw: {yaw:.2f}°, Pitch: {pitch:.2f}°, Roll: {roll:.2f}°")
    except Exception as e:
        print(f"Error saving output image: {e}")

if __name__ == "__main__":
    img_path = "sample.jpg"
    output_path = "output_pose_estimation.jpg"
    pose_estimation(img_path, output_path)