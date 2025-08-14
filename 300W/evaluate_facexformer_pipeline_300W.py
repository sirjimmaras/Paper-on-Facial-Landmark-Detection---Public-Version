import os
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from scipy.spatial import distance
import time
from typing import List

# Import FaceXFormer pipeline once at module load
from facexformer_pipeline import FacexformerPipeline

# Initialize the FaceXFormer pipeline with landmark detection task and no debug info
pipeline = FacexformerPipeline(debug=False, tasks=['landmark'])

def read_pts_file(pts_path: str) -> np.ndarray:
    # Read ground truth landmarks from .pts file (skip header/footer lines)
    try:
        with open(pts_path, 'r') as f:
            lines = f.readlines()[3:-1]  # Skip first 3 header lines and last footer line
        # Parse each line's first two floats as x,y coordinates
        points = [list(map(float, line.strip().split()[:2])) for line in lines if line.strip()]
        return np.array(points)
    except Exception as e:
        print(f"Error reading PTS file {pts_path}: {e}")
        return np.zeros((68, 2))  # Return zeros if reading fails

def compute_nme(pred: np.ndarray, gt: np.ndarray) -> float:
    # Calculate normalized mean error (NME) between predicted and ground truth landmarks
    inter_ocular = distance.euclidean(gt[36], gt[45])  # Distance between eyes
    if inter_ocular == 0:
        return float('nan')  # Avoid division by zero
    # Mean Euclidean distance normalized by inter-ocular distance, expressed as percentage
    return np.mean(np.linalg.norm(pred - gt, axis=1)) / inter_ocular * 100

def plot_ced(nmes: List[float], model_name: str, subset: str, output_dir: str):
    # Plot Cumulative Error Distribution (CED) curve for NME values
    thresholds = np.linspace(0, 10, 100)  # Threshold range from 0% to 10% NME
    ced = [100 * np.mean(np.array(nmes) <= t) for t in thresholds]  # Percentage below each threshold
    plt.plot(thresholds, ced, label=model_name)
    plt.xlabel("NME (%)")
    plt.ylabel("Percentage of Images (%)")
    plt.title(f"CED Curve - {subset} Subset")
    plt.grid()
    plt.legend()
    plt.savefig(os.path.join(output_dir, f"ced_{subset}_{model_name}.png"))  # Save plot to output directory
    plt.close()

def evaluate_facexformer(test_list_path: str, output_dir: str):
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    model_name = "FaceXFormer"
    nmes = []          # List to collect NME scores per image
    total_times = 0    # Sum of inference times for FPS calculation
    total_images = 0   # Total images processed
    success = 0        # Successful detections count

    # Read test list file lines
    with open(test_list_path, 'r') as f:
        lines = f.readlines()

    # Process each image and its annotation
    for line in lines:
        try:
            # Extract image path, pts path and ignore extra fields
            img_path, pts_path, *_ = line.strip().split()
            img = Image.open(img_path).convert("RGB")  # Load image as RGB PIL Image
            img_np = np.array(img)                     # Convert to numpy array for pipeline
            gt = read_pts_file(pts_path)               # Read ground truth landmarks

            # Run landmark detection and time it
            start = time.time()
            result = pipeline.run_model(img_np)
            elapsed = time.time() - start
            total_times += elapsed
            total_images += 1

            pred = result.get('landmarks')
            # Validate predicted landmarks: must be list or array with at least 68 points
            if not isinstance(pred, (list, np.ndarray)) or len(pred) < 68:
                print(f"Skipping {img_path}: invalid prediction.")
                continue

            pred = np.array(pred[:68], dtype=np.float32)

            # Confirm predicted landmarks shape is Nx2
            if pred.ndim != 2 or pred.shape[1] != 2:
                print(f"Invalid shape for predicted landmarks from {img_path}: {pred.shape}")
                continue

            # If landmarks are normalized [0,1], scale to image size
            if pred.max() <= 1.0:
                pred *= np.array([img.width, img.height], dtype=np.float32)

            # Compute NME for predicted vs ground truth landmarks
            nme = compute_nme(pred, gt)
            if not np.isnan(nme) and not np.isinf(nme):
                nmes.append(nme)
                success += 1

                # Draw predicted landmarks in red and ground truth in green
                draw = ImageDraw.Draw(img)
                for (x, y) in pred:
                    draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
                for (x, y) in gt:
                    draw.ellipse((x-2, y-2, x+2, y+2), fill="green")
                # Save debug image with landmarks overlay
                img.save(os.path.join(output_dir, f"{model_name}_{os.path.basename(img_path)}_debug.jpg"))
            else:
                print(f"Bad NME for {img_path}")
        except Exception as e:
            print(f"Error with {line.strip()}: {e}")

    # Compute average NME and FPS (frames per second)
    avg_nme = np.mean(nmes) if nmes else 0.0
    avg_fps = total_images / total_times if total_times > 0 else 0.0
    print(f"\n{model_name} - Avg NME: {avg_nme:.2f}%, Success: {success}/{total_images}, FPS: {avg_fps:.2f}")

    # Plot CED curve if NME data exists
    if nmes:
        plot_ced(nmes, model_name, os.path.basename(test_list_path).replace(".lst", ""), output_dir)

    return avg_nme, avg_fps

if __name__ == "__main__":
    # Define paths to 300W dataset test subsets
    test_lists = {
        "Common": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_common.lst",
        "Challenging": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_challenging.lst",
        "Full": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_full.lst"
    }

    # Base output directory for results
    output_base = os.path.expanduser("~/2024/Facial_Landmark_Detection_Paper/300W/results/facexformer_clean_results")
    # Evaluate FaceXFormer on each test subset
    for subset, list_path in test_lists.items():
        evaluate_facexformer(os.path.expanduser(list_path), os.path.join(output_base, subset))
