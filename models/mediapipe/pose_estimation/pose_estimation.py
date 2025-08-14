import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Tuple
import cv2

class FaceData:
    def __init__(self, points=None, points_3d=None):
        self.points = points or ()  # 2D points (x, y)
        self.points_3d = points_3d or ()  # 3D points (x, y, z)

class MediapipeBackend:
    def __init__(self):
        self.device = "cpu"
        print(f"Using device: {self.device}")
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(static_image_mode=True,
                                                    max_num_faces=1,
                                                    refine_landmarks=True,
                                                    min_detection_confidence=0.5)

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

def estimate_pose(points_3d: list) -> Tuple[float, float, float]:
    """
    Estimate head pose (yaw, pitch, roll) using 3D landmarks.
    Returns (yaw, pitch, roll) in degrees.
    """
    # Key landmarks (indices from Mediapipe FaceMesh)
    nose_tip = points_3d[1]  # Nose tip
    chin = points_3d[152]    # Chin
    left_eye = points_3d[33] # Left eye outer corner
    right_eye = points_3d[263] # Right eye outer corner
    left_mouth = points_3d[61] # Left mouth corner
    right_mouth = points_3d[291] # Right mouth corner

    # Simplified 3D face model (reference points for frontal face)
    model_points = np.array([
        [0.0, 0.0, 0.0],        # Nose tip
        [0.0, -330.0, -65.0],   # Chin
        [-225.0, 170.0, -135.0], # Left eye outer
        [225.0, 170.0, -135.0],  # Right eye outer
        [-150.0, -150.0, -125.0], # Left mouth corner
        [150.0, -150.0, -125.0]  # Right mouth corner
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
    focal_length = 1.0  # Simplified focal length (normalized)
    camera_matrix = np.array([
        [focal_length, 0, 0],
        [0, focal_length, 0],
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
        print("Pose estimation failed: No face detected")
        return
    
    points_2d = faces[0].points
    points_3d = faces[0].points_3d
    
    # Estimate pose
    yaw, pitch, roll = estimate_pose(points_3d)
    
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