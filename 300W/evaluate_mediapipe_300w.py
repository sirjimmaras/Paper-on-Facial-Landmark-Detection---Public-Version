import os
import numpy as np
from PIL import Image, ImageDraw
import cv2
import mediapipe as mp
import matplotlib.pyplot as plt
import time
from typing import List, Tuple
from scipy.spatial import distance

class MediapipeBackend:
    def __init__(self):
        # Initialize MediaPipe Face Mesh solution
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,       # Process images statically (no video tracking)
            max_num_faces=1,              # Detect max 1 face per image
            refine_landmarks=False,       # Don't refine landmarks (no iris landmarks)
            min_detection_confidence=0.5, # Minimum confidence for face detection
            min_tracking_confidence=0.5   # Minimum confidence for landmark tracking (unused in static mode)
        )
        # Indices for 68-point subset of the 468 face mesh landmarks,
        # roughly corresponding to classical 68 facial landmarks
        self.landmark_subset = [
            234, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,  # Jawline
            70, 63, 105, 66, 107,  # Right eyebrow
            336, 296, 334, 293, 300,  # Left eyebrow
            33, 7, 163, 144, 145, 153,  # Left eye
            263, 249, 390, 373, 374, 380,  # Right eye
            1, 2, 98, 327, 346, 347, 348, 4, 5,  # Nose
            61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375  # Mouth
        ]

    def detect(self, img: Image.Image, bbox: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        # Convert PIL image to numpy RGB array for MediaPipe processing
        img_np = np.array(img.convert("RGB"))
        # Optionally expand bbox (here scale=1.0 means no expansion)
        bbox = expand_bbox(bbox, img_np.shape, scale=1.0)  # bbox: [x1, y1, x2, y2]
        x1, y1, x2, y2 = bbox

        # Validate bbox coordinates and crop the image accordingly
        if x1 < x2 and y1 < y2 and x1 >= 0 and y1 >= 0 and x2 <= img_np.shape[1] and y2 <= img_np.shape[0]:
            img_cropped = img_np[y1:y2, x1:x2]
            w, h = x2 - x1, y2 - y1  # width and height of the cropped region
        else:
            # If bbox invalid, use whole image
            img_cropped = img_np
            w, h = img_np.shape[1], img_np.shape[0]
            x1, y1 = 0, 0

        # Optional contrast adjustment to enhance image features for detection
        img_cropped = cv2.convertScaleAbs(img_cropped, alpha=1.2, beta=20)
        # Run MediaPipe face mesh landmark detection
        results = self.face_mesh.process(img_cropped)
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            # Convert normalized landmark coordinates to pixel coordinates in the original image
            all_points = np.array([[lm.x * w + x1, lm.y * h + y1] for lm in landmarks])
            # Extract the 68 landmark subset indices for evaluation and NME computation
            subset_points = all_points[self.landmark_subset]
            return all_points, subset_points
        
        # If no face detected, return zeros arrays for full and subset landmarks
        print(f"No face detected in cropped image with bbox {bbox}")
        return np.zeros((468, 2)), np.zeros((68, 2))

def read_pts_file(pts_path: str, img_shape: Tuple[int, int]) -> np.ndarray:
    # Reads a .pts file with landmark ground truth points
    points = []
    try:
        with open(pts_path, 'r') as f:
            lines = f.readlines()
        # Skip header (3 lines) and footer (last line)
        for line in lines[3:-1]:
            parts = line.strip().split()
            if len(parts) >= 2:
                x, y = map(float, parts[:2])
                # Scale normalized ground truth points to image pixel coordinates
                points.append([x * img_shape[1], y * img_shape[0]])  # width = img_shape[1], height = img_shape[0]
            else:
                print(f"Warning: Skipping invalid line in {pts_path}: {line.strip()}")
        return np.array(points)
    except Exception as e:
        print(f"Error reading {pts_path}: {e}")
        return np.zeros((68, 2))
    
def expand_bbox(bbox: List[int], img_shape: Tuple[int, int], scale: float = 1.2) -> List[int]:
    # Expand bbox by a scale factor around the center while clipping to image bounds
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    dw, dh = int(w * (scale - 1) / 2), int(h * (scale - 1) / 2)  # Amount to expand on each side
    # Ensure expanded bbox stays within image boundaries
    x1, y1 = max(0, x1 - dw), max(0, y1 - dh)
    x2, y2 = min(img_shape[1], x2 + dw), min(img_shape[0], y2 + dh)
    return [x1, y1, x2, y2]

def read_pts_file(pts_path: str) -> np.ndarray:
    # Alternative read_pts_file that assumes coordinates are already in pixel units
    points = []
    try:
        with open(pts_path, 'r') as f:
            lines = f.readlines()
        for line in lines[3:-1]:  # Skip header and footer lines
            parts = line.strip().split()
            if len(parts) >= 2:
                x, y = map(float, parts[:2])
                points.append([x, y])
            else:
                print(f"Warning: Skipping invalid line in {pts_path}: {line.strip()}")
        return np.array(points)
    except Exception as e:
        print(f"Error reading {pts_path}: {e}")
        return np.zeros((68, 2))

def compute_nme(pred: np.ndarray, gt: np.ndarray) -> float:
    # Calculate normalized mean error (NME) between predicted and ground truth landmarks
    inter_ocular_dist = distance.euclidean(gt[36], gt[45])  # Distance between left and right eye corners
    if inter_ocular_dist == 0:
        return float('nan')  # Avoid division by zero
    errors = np.mean(np.sqrt(np.sum((pred - gt) ** 2, axis=1)))  # Mean Euclidean distance error per landmark
    return (errors / inter_ocular_dist) * 100  # Normalize error by inter-ocular distance and convert to percentage

def plot_ced(nmes: List[float], model_name: str, subset: str, output_dir: str):
    # Plot Cumulative Error Distribution (CED) curve for NME values
    nmes = np.array(nmes)
    thresholds = np.linspace(0, 10, 100)  # Thresholds from 0% to 10% NME
    ced = [100 * np.mean(nmes <= t) for t in thresholds]  # Percentage of samples below each threshold
    plt.plot(thresholds, ced, label=model_name)
    plt.xlabel("NME (%)")
    plt.ylabel("Percentage of Images (%)")
    plt.title(f"CED Curve - {subset} Subset")
    plt.legend()
    plt.grid()
    # Save figure to output directory
    plt.savefig(os.path.join(output_dir, f"ced_{subset}_{model_name}.png"))
    plt.close()

def evaluate_mediapipe_full(test_list_path: str, output_dir: str):
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    model_name = "MediapipeFull"
    backend = MediapipeBackend()  # Initialize Mediapipe backend
    nmes = []                    # List to store normalized mean errors
    total_times = []             # List to store inference times for FPS calculation
    total_images = 0             # Total images processed
    successful_images = 0        # Count of images with successful landmark detection

    # Read test list file which contains image and annotation paths plus bounding boxes
    with open(test_list_path, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        # Parse line entries
        img_path, pts_path, x1, y1, x2, y2 = line.strip().split()
        bbox = [int(x1), int(y1), int(x2), int(y2)]
        total_images += 1
        try:
            # Load image and ground truth landmarks
            img = Image.open(img_path).convert("RGB")
            gt_landmarks = read_pts_file(pts_path)
            
            # Measure landmark detection time
            start_time = time.time()
            all_landmarks, pred_landmarks = backend.detect(img, bbox)
            end_time = time.time()
            detection_time = end_time - start_time
            total_times.append(detection_time)
            
            # Check for valid full 468 landmarks output
            if all_landmarks.shape != (468, 2):
                print(f"Skipping {img_path}: Expected 468 landmarks, got {all_landmarks.shape}")
                continue
            # Check if landmarks are all zeros, indicating detection failure
            if np.all(all_landmarks == 0):
                print(f"Skipping {img_path}: All landmarks zeroed")
                continue
            # Check if 68-point subset is correctly extracted
            if pred_landmarks.shape != (68, 2):
                print(f"Skipping {img_path}: Expected 68 landmarks for NME, got {pred_landmarks.shape}")
                continue
            successful_images += 1
            
            # Compute normalized mean error for this image
            nme = compute_nme(pred_landmarks, gt_landmarks)
            nmes.append(nme if not np.isnan(nme) else float('inf'))
            
            # Save all 468 landmarks to a .pts file for further analysis or visualization
            landmark_file = os.path.join(output_dir, f"{model_name}_{os.path.basename(img_path)}.pts")
            with open(landmark_file, 'w') as f:
                f.write("version: 1\n")
                f.write(f"n_points: 468\n")
                f.write("{\n")
                for x, y in all_landmarks:
                    f.write(f"{x:.2f} {y:.2f}\n")
                f.write("}\n")
            
            # Visualize landmarks: draw all 468 landmarks in red, ground truth 68 in green
            draw = ImageDraw.Draw(img)
            for x, y in all_landmarks:
                draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
            for x, y in gt_landmarks:
                draw.ellipse((x-2, y-2, x+2, y+2), fill="green")
            # Save debug image with drawn landmarks
            img.save(os.path.join(output_dir, f"{model_name}_{os.path.basename(img_path)}_debug.png"))
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    # Filter out invalid NME values and compute average NME and FPS
    nmes = [n for n in nmes if not np.isnan(n) and n != float('inf')]
    avg_nme = np.mean(nmes) if nmes else 0.0
    avg_fps = total_images / sum(total_times) if total_times else 0.0
    print(f"\n{model_name} - Average NME: {avg_nme:.2f}% (Success rate: {successful_images}/{total_images} = {(successful_images/total_images)*100:.1f}% - Average FPS: {avg_fps:.1f}")
    # Plot and save CED curve if any valid NME values
    if nmes:
        plot_ced(nmes, model_name, os.path.basename(test_list_path).replace('.lst', ''), output_dir)
    return avg_nme, avg_fps

if __name__ == "__main__":
    # Dictionary of test subsets with their corresponding .lst file paths
    test_lists = {
        "Common": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_common.lst",
        "Challenging": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_challenging.lst",
        "Full": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_full.lst"
    }
    # Base directory to save results and visualizations
    output_base = os.path.expanduser("~/2024/Facial_Landmark_Detection_Paper/300W/results/mediapipe_results")
    
    # Evaluate each test subset and save outputs
    for subset, list_path in test_lists.items():
        output_dir = os.path.join(output_base, subset)
        evaluate_mediapipe_full(os.path.expanduser(list_path), output_dir)
