import cv2
import numpy as np
from facexformer_pipeline import FacexformerPipeline
from typing import List, Tuple


def estimate_pose(points_2d: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    """
    Estimate head pose (yaw, pitch, roll) using 2D landmarks.
    Returns (yaw, pitch, roll) in degrees.
    """
    # Key landmarks (indices from FaceXFormer 68-point model)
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
    """
    Estimate head pose from an image and annotate with yaw, pitch, roll.
    Saves output image with landmarks and pose annotations.
    """
    # Initialize pipeline
    pipeline = FacexformerPipeline(debug=True, tasks=['landmark'])

    # Load image
    img = cv2.imread(img_path)
    if img is None:
        print("Error: Image not found")
        return

    # Detect landmarks
    results = pipeline.run_model(img)
    landmarks = results.get('landmarks', [])
    
    if not landmarks:
        print("Pose estimation failed: No landmarks detected")
        return

    if len(landmarks) != 68:
        print("Error: Incomplete landmark detection")
        return

    # Estimate pose
    yaw, pitch, roll = estimate_pose(landmarks)

    # Draw landmarks and pose annotations
    img_with_annotations = img.copy()
    for x, y in landmarks:
        cv2.circle(img_with_annotations, (int(x), int(y)), 2, (0, 0, 255), -1)  # Red dots

    # Add pose annotations
    cv2.putText(img_with_annotations, f"Yaw: {yaw:.2f} deg", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(img_with_annotations, f"Pitch: {pitch:.2f} deg", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(img_with_annotations, f"Roll: {roll:.2f} deg", (10, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    # Save output
    try:
        cv2.imwrite(output_path, img_with_annotations)
        print(f"Output saved to {output_path}")
        print(f"Estimated Pose - Yaw: {yaw:.2f}°, Pitch: {pitch:.2f}°, Roll: {roll:.2f}°")
    except Exception as e:
        print(f"Error saving output image: {e}")

if __name__ == "__main__":
    img_path = "sample.jpg"
    output_path = "output_pose_estimation.jpg"
    pose_estimation(img_path, output_path)