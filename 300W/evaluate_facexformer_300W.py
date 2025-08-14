import os
import numpy as np
from PIL import Image, ImageDraw
import cv2
import matplotlib.pyplot as plt
from scipy.spatial import distance
from typing import List, Tuple
import time

# Attempt to import FaceXFormer pipeline; handle if not installed
try:
    from facexformer_pipeline import FacexformerPipeline
except ImportError:
    print("FaceXFormer not installed. Skipping FaceXFormer evaluation.")
    FacexformerPipeline = None

# Backend class to handle FaceXFormer facial landmark detection
class FaceXFormerBackend:
    def __init__(self):
        # Initialize pipeline if available, else None
        if 'FacexformerPipeline' in globals() and FacexformerPipeline is not None:
            self.pipeline = FacexformerPipeline(debug=True, tasks=['landmark'])
        else:
            self.pipeline = None
            print("FaceXFormer pipeline not available. Using zeroed landmarks.")
    
    def detect(self, img: Image.Image, bbox: List[int]) -> np.ndarray:
        # Validate pipeline and bounding box input
        if not self.pipeline or not bbox or len(bbox) != 4 or any(not isinstance(x, (int, float)) for x in bbox):
            print(f"Invalid backend or bbox: {bbox}")
            return np.zeros((68, 2))  # Return zero landmarks if invalid
        
        # Convert PIL Image to OpenCV BGR format
        img_np = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        x1, y1, x2, y2 = bbox
        
        # Validate bbox coordinates and crop image accordingly
        if x1 < x2 and y1 < y2 and x1 >= 0 and y1 >= 0 and x2 <= img_np.shape[1] and y2 <= img_np.shape[0]:
            img_cropped = img_np[y1:y2, x1:x2]
        else:
            # Use full image if bbox invalid; reset bbox to full image dimensions
            img_cropped = img_np
            x1, y1 = 0, 0
            x2, y2 = img_np.shape[1], img_np.shape[0]
        
        # Optional preprocessing: adjust contrast and brightness to improve detection
        img_cropped = cv2.convertScaleAbs(img_cropped, alpha=1.2, beta=20)
        
        # Run FaceXFormer landmark detection on cropped image
        results = self.pipeline.run_model(img_cropped)
        
        # Handle cases where detection fails or returns no landmarks
        if results is None:
            print(f"run_model returned None for image with bbox {bbox}")
            return np.zeros((68, 2))
        if 'landmarks' not in results or results['landmarks'] is None:
            print(f"No landmarks in results for image with bbox {bbox}")
            return np.zeros((68, 2))
        
        landmarks = np.array(results['landmarks'])
        if landmarks.size == 0:
            print(f"Empty landmarks array for image with bbox {bbox}")
            return np.zeros((68, 2))
        
        h, w = img_cropped.shape[:2]
        # Check if landmarks are normalized coordinates [0,1], scale to pixel space and shift by crop offset
        if landmarks.shape[1] == 2 and np.all(landmarks >= 0) and np.all(landmarks <= 1):
            landmarks = landmarks * [w, h] + [x1, y1]
        elif landmarks.shape[1] == 2:  # Assume pixel coords, shift by crop offset
            landmarks = landmarks + [x1, y1]
        else:
            print(f"Unexpected landmark shape {landmarks.shape} for image with bbox {bbox}")
            return np.zeros((68, 2))
        
        # Return first 68 landmarks if available; pad with zeros if fewer points
        if landmarks.shape[0] >= 68:
            return landmarks[:68]
        elif landmarks.shape[0] < 68:
            padding = np.zeros((68 - landmarks.shape[0], 2))
            return np.vstack((landmarks, padding))
        return np.zeros((68, 2))

# Read ground truth landmark points from .pts file
def read_pts_file(pts_path: str) -> np.ndarray:
    points = []
    try:
        with open(pts_path, 'r') as f:
            lines = f.readlines()
        # Skip header lines and footer, parse coordinate lines
        for line in lines[3:-1]:
            parts = line.strip().split()
            if len(parts) >= 2:  # Require at least two numbers (x,y)
                x, y = map(float, parts[:2])
                points.append([x, y])
            else:
                print(f"Warning: Skipping invalid line in {pts_path}: {line.strip()}")
        return np.array(points)
    except Exception as e:
        print(f"Error reading {pts_path}: {e}")
        return np.zeros((68, 2))  # Return zeros if reading fails

# Compute Normalized Mean Error (NME) between predicted and ground truth landmarks
def compute_nme(pred: np.ndarray, gt: np.ndarray) -> float:
    # Use inter-ocular distance (distance between eyes) for normalization
    inter_ocular_dist = distance.euclidean(gt[36], gt[45])
    if inter_ocular_dist == 0:
        return float('nan')  # Avoid division by zero
    # Mean Euclidean distance error across all landmarks
    errors = np.mean(np.sqrt(np.sum((pred - gt) ** 2, axis=1)))
    return (errors / inter_ocular_dist) * 100  # Return NME as percentage

# Plot Cumulative Error Distribution (CED) curve for NME values
def plot_ced(nmes: List[float], model_name: str, subset: str, output_dir: str):
    nmes = np.array(nmes)
    thresholds = np.linspace(0, 10, 100)  # Threshold range for CED plot
    ced = [100 * np.mean(nmes <= t) for t in thresholds]  # Percentage below threshold
    plt.plot(thresholds, ced, label=model_name)
    plt.xlabel("NME (%)")
    plt.ylabel("Percentage of Images (%)")
    plt.title(f"CED Curve - {subset} Subset")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(output_dir, f"ced_{subset}_{model_name}.png"))
    plt.close()

# Evaluate FaceXFormer on dataset listed in test_list_path, save results to output_dir
def evaluate_facexformer(test_list_path: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    model_name = "FaceXFormer"
    backend = FaceXFormerBackend()
    nmes = []  # List to hold normalized mean errors per image
    total_times = []  # List to hold detection times for FPS calculation
    total_images = 0
    successful_images = 0

    # Read test list file with image and annotation info
    with open(test_list_path, 'r') as f:
        lines = f.readlines()
    
    # Process each image in test list
    for line in lines:
        img_path, pts_path, x1, y1, x2, y2 = line.strip().split()
        bbox = [int(x1), int(y1), int(x2), int(y2)]
        total_images += 1
        try:
            img = Image.open(img_path).convert("RGB")  # Load image
            gt_landmarks = read_pts_file(pts_path)    # Load ground truth landmarks
            
            # Time the detection process
            start_time = time.time()
            pred_landmarks = backend.detect(img, bbox)
            end_time = time.time()
            detection_time = end_time - start_time
            total_times.append(detection_time)
            
            # Skip images with invalid landmark shapes or all-zero predictions
            if pred_landmarks.shape != (68, 2):
                print(f"Skipping {img_path}: Expected 68 landmarks, got {pred_landmarks.shape}")
                continue
            if np.all(pred_landmarks == 0):
                print(f"Skipping {img_path}: All landmarks zeroed")
                continue
            
            # Compute normalized mean error for this image
            nme = compute_nme(pred_landmarks, gt_landmarks)
            nmes.append(nme if not np.isnan(nme) else float('inf'))
            successful_images += 1
            
            # Optional: Draw predicted landmarks in red and ground truth in green
            draw = ImageDraw.Draw(img)
            for x, y in pred_landmarks:
                draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
            for x, y in gt_landmarks:
                draw.ellipse((x-2, y-2, x+2, y+2), fill="green")
            # Save debug image with landmarks overlay
            img.save(os.path.join(output_dir, f"{model_name}_{os.path.basename(img_path)}_debug.png"))
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    # Filter out invalid NME values before computing average
    nmes = [n for n in nmes if not np.isnan(n) and n != float('inf')]
    avg_nme = np.mean(nmes) if nmes else 0.0
    # Calculate average frames per second (FPS) from detection times
    avg_fps = total_images / sum(total_times) if total_times else 0.0
    print(f"\n{model_name} - Average NME: {avg_nme:.2f}% (Success rate: {successful_images}/{total_images} = {(successful_images/total_images)*100:.1f}%) - Average FPS: {avg_fps:.1f}")
    
    # Plot and save CED curve if NME data exists
    if nmes:
        plot_ced(nmes, model_name, os.path.basename(test_list_path).replace('.lst', ''), output_dir)
    return avg_nme, avg_fps

# Entry point for script execution
if __name__ == "__main__":
    # Paths to different subsets of the 300W dataset test lists
    test_lists = {
        "Common": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_common.lst",
        "Challenging": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_challenging.lst",
        "Full": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_full.lst"
    }
    # Base directory for output results
    output_base = os.path.expanduser("~/2024/Facial_Landmark_Detection_Paper/300W/results/facexformer_results")
    
    # Evaluate each subset and save results
    for subset, list_path in test_lists.items():
        output_dir = os.path.join(output_base, subset)
        evaluate_facexformer(os.path.expanduser(list_path), output_dir)
