import os
import numpy as np
from PIL import Image, ImageDraw
import cv2
import dlib
import face_alignment
import mediapipe as mp
import matplotlib.pyplot as plt
from scipy.spatial import distance
from typing import List, Tuple
import time

# Import FaceXFormer pipeline if installed, else set to None and warn
try:
    from facexformer_pipeline import FacexformerPipeline
except ImportError:
    print("FaceXFormer not installed. Skipping FaceXFormer evaluation.")
    FacexformerPipeline = None

# Backend using dlib's HOG face detector and 68-point landmark predictor
class DlibBackend:
    def __init__(self):
        # Initialize face detector and landmark predictor models
        self.detector = dlib.get_frontal_face_detector()
        # Expand user path for model location, adjust accordingly
        self.predictor = dlib.shape_predictor(os.path.expanduser("~/2024/Facial_Landmark_Detection_Paper/models/dlib/shape_predictor_68_face_landmarks.dat"))
    
    def detect(self, img: Image.Image, bbox: List[int]) -> np.ndarray:
        # Convert PIL image to RGB numpy array
        img_np = np.array(img.convert("RGB"))
        # Convert to grayscale for dlib detection
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        # Create dlib rectangle from given bounding box
        dlib_rect = dlib.rectangle(bbox[0], bbox[1], bbox[2], bbox[3])
        # Predict landmarks inside the bounding box region
        landmarks = self.predictor(gray, dlib_rect)
        # Extract (x,y) coordinates of all 68 landmarks
        return np.array([[landmarks.part(i).x, landmarks.part(i).y] for i in range(68)])

# Backend using Face Alignment Network (FAN)
class FANBackend:
    def __init__(self):
        # Use GPU if available, otherwise CPU
        self.fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cuda" if dlib.cuda.get_num_devices() > 0 else "cpu")
    
    def detect(self, img: Image.Image, bbox: List[int]) -> np.ndarray:
        # Convert image to numpy RGB array
        img_np = np.array(img.convert("RGB"))
        # Get landmarks, providing detected face bounding box explicitly
        landmarks = self.fa.get_landmarks(img_np, detected_faces=[bbox])
        # If landmarks detected, return first face's landmarks
        if landmarks and len(landmarks) > 0:
            return np.array(landmarks[0][:68])
        # Otherwise, return zeros indicating no detection
        return np.zeros((68, 2))

# Backend using MediaPipe Face Mesh
class MediapipeBackend:
    def __init__(self):
        # Initialize MediaPipe FaceMesh with specified parameters
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,  # Adjust detection confidence as needed
            min_tracking_confidence=0.5
        )
        # Subset of landmarks to map 68 points similar to other models
        self.landmark_subset = [0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67]

    def detect(self, img: Image.Image, bbox: List[int]) -> np.ndarray:
        # Convert image to RGB numpy array
        img_np = np.array(img.convert("RGB"))
        # Extract bounding box coordinates
        x1, y1, x2, y2 = bbox
        # Crop image using bounding box if valid
        if x1 < x2 and y1 < y2:
            img_cropped = img_np[y1:y2, x1:x2]
        else:
            # If bbox invalid, process entire image
            img_cropped = img_np

        # Run MediaPipe face mesh detection on cropped image
        results = self.face_mesh.process(img_cropped)
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            # Convert normalized landmarks to pixel coordinates relative to original image
            points = np.array([[lm.x * (x2 - x1) + x1, lm.y * (y2 - y1) + y1] for lm in landmarks])
            subset_points = points[self.landmark_subset]
            # Pad with zeros if less than 68 points to maintain consistent shape
            if len(subset_points) < 68:
                padding = np.zeros((68 - len(subset_points), 2))
                return np.vstack((subset_points, padding))
            # Return first 68 points
            return subset_points[:68]
        # If no face detected, return zero array
        print(f"No face detected in image with bbox {bbox}")
        return np.zeros((68, 2))

# Backend for FaceXFormer model pipeline
class FaceXFormerBackend:
    def __init__(self):
        # Initialize pipeline if module available
        if 'FacexformerPipeline' in globals() and FacexformerPipeline is not None:
            self.pipeline = FacexformerPipeline(debug=True, tasks=['landmark'])
        else:
            self.pipeline = None
            print("FaceXFormer pipeline not available. Using zeroed landmarks.")
    
    def detect(self, img: Image.Image, bbox: List[int]) -> np.ndarray:
        # Return zeros if pipeline unavailable
        if not self.pipeline:
            return np.zeros((68, 2))
        # Convert PIL image to BGR for FaceXFormer input
        img_np = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        x1, y1, x2, y2 = bbox
        # Crop image using bounding box if valid
        img_cropped = img_np[y1:y2, x1:x2] if x1 < x2 and y1 < y2 else img_np
        # Run pipeline inference
        results = self.pipeline.run_model(img_cropped)
        # Check if landmarks returned
        if 'landmarks' in results and results['landmarks'] is not None:
            landmarks = np.array(results['landmarks'])
            h, w = img_cropped.shape[:2]
            # If landmarks normalized [0,1], scale to pixel coordinates + offset
            if landmarks.shape[1] == 2 and np.all(landmarks >= 0) and np.all(landmarks <= 1):
                landmarks = landmarks * [w, h] + [x1, y1]
            # Ensure at least 68 points with padding if necessary
            if landmarks.shape[1] == 2:
                if landmarks.shape[0] >= 68:
                    return landmarks[:68]
                elif landmarks.shape[0] < 68:
                    padding = np.zeros((68 - landmarks.shape[0], 2))
                    return np.vstack((landmarks, padding))
        # Return zeros if no valid landmarks
        return np.zeros((68, 2))

# Embedded Rectangle class used for bounding boxes
class Rectangle:
    def __init__(self, left, top, right, bottom):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom
    
    @property
    def width(self): return self.right - self.left
    
    @property
    def height(self): return self.bottom - self.top

# FaceData class to hold bounding box and landmarks
class FaceData:
    def __init__(self, rect=None, points=None):
        self.rect = rect
        self.points = points or ()

# OpenFace backend using dlib with optional CNN face detector
class OpenFace:
    def __init__(self):
        self.device = "cpu"
        print(f"Using device: {self.device}")
        try:
            # Initialize HOG face detector and landmark predictor
            self.face_detector = dlib.get_frontal_face_detector()
            self.landmark_predictor = dlib.shape_predictor("/home/dimitrios/2024/Facial_Landmark_Detection_Paper/models/openface/shape_predictor_68_face_landmarks.dat")
            try:
                # Attempt to initialize CNN face detector for improved accuracy
                self.cnn_face_detector = dlib.cnn_face_detection_model_v1("/home/dimitrios/2024/Facial_Landmark_Detection_Paper/models/openface/mmod_human_face_detector.dat")
                print("MMOD CNN detector initialized.")
            except Exception as e:
                # Fallback to HOG detector if CNN model not found
                self.cnn_face_detector = None
                print(f"MMOD detector not found: {e}. Using HOG detector instead.")
        except Exception as e:
            print(f"Error initializing OpenFace components: {e}")
            raise

    def detect(self, img: Image.Image, bbox: List[int]) -> np.ndarray:
        # Get image dimensions
        img_width, img_height = img.size
        try:
            img_np = np.array(img)
            gray = np.array(img.convert('L'))  # Convert to grayscale for detection
            
            # Use provided bounding box if valid
            if bbox and all(isinstance(x, (int, float)) for x in bbox) and bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                rect = dlib.rectangle(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
                rects = [rect]
                #print(f"Using provided bbox: {bbox}")
            else:
                # Otherwise run face detector
                rects = self.face_detector(gray, 1)
                print(f"Detected {len(rects)} faces with HOG detector")
                # If no faces detected and CNN detector available, try CNN detector
                if self.cnn_face_detector and not rects:
                    rects = [d.rect for d in self.cnn_face_detector(gray, 1)]
                    print(f"Detected {len(rects)} faces with CNN detector")
            if not rects:
                # No faces found, return zeros
                return np.zeros((68, 2))
            
            rect = rects[0]
            # Predict landmarks within detected bounding box
            landmarks = self.landmark_predictor(img_np, rect)
            points = np.array([[landmarks.part(i).x, landmarks.part(i).y] for i in range(68)])
            return points
        except Exception as e:
            print(f"Error in face detection: {e}")
            return np.zeros((68, 2))

# Function to read .pts landmark file format (used in 300W dataset)
def read_pts_file(pts_path: str) -> np.ndarray:
    points = []
    try:
        with open(pts_path, 'r') as f:
            lines = f.readlines()
        # Landmark data starts after 3 header lines and ends before last line
        for line in lines[3:-1]:  
            parts = line.strip().split()
            if len(parts) >= 2:  # Ensure line has x and y
                x, y = map(float, parts[:2])
                points.append([x, y])
            else:
                print(f"Warning: Skipping invalid line in {pts_path}: {line.strip()}")
        return np.array(points)
    except Exception as e:
        print(f"Error reading {pts_path}: {e}")
        # Return zero array on failure
        return np.zeros((68, 2))

# Compute normalized mean error (NME) between predicted and ground truth landmarks
def compute_nme(pred: np.ndarray, gt: np.ndarray) -> float:
    # Use inter-ocular distance (distance between eye corners) for normalization
    inter_ocular_dist = distance.euclidean(gt[36], gt[45])
    if inter_ocular_dist == 0:
        return float('nan')  # Avoid division by zero
    # Calculate average Euclidean distance between predicted and ground truth points
    errors = np.mean(np.sqrt(np.sum((pred - gt) ** 2, axis=1)))
    # Normalize error by inter-ocular distance and convert to percentage
    return (errors / inter_ocular_dist) * 100

# Plot Cumulative Error Distribution (CED) curve for NME errors
def plot_ced(nmes: List[float], model_name: str, subset: str, output_dir: str):
    nmes = np.array(nmes)
    thresholds = np.linspace(0, 10, 100)  # Error thresholds from 0% to 10%
    ced = [100 * np.mean(nmes <= t) for t in thresholds]  # Percentage of images below threshold
    plt.plot(thresholds, ced, label=model_name)
    plt.xlabel("NME (%)")
    plt.ylabel("Percentage of Images (%)")
    plt.title(f"CED Curve - {subset} Subset")
    plt.legend()
    plt.grid()
    # Save plot to output directory with model and subset info
    plt.savefig(os.path.join(output_dir, f"ced_{subset}_{model_name}.png"))
    plt.close()

# Evaluate a given model backend on the 300W dataset subset
def evaluate_300w(model_name: str, model_backend, test_list_path: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists
    nmes = []  # Store NME errors for each image
    total_times = []  # Store detection times for FPS calculation
    total_images = 0
    successful_images = 0
    with open(test_list_path, 'r') as f:
        lines = f.readlines()
    
    # Process each image and its landmarks
    for line in lines:
        img_path, pts_path, x1, y1, x2, y2 = line.strip().split()
        bbox = [int(x1), int(y1), int(x2), int(y2)]
        total_images += 1
        try:
            img = Image.open(img_path).convert("RGB")
            gt_landmarks = read_pts_file(pts_path)
            
            # Measure detection time for benchmarking
            start_time = time.time()
            pred_landmarks = model_backend.detect(img, bbox)
            end_time = time.time()
            detection_time = end_time - start_time
            total_times.append(detection_time)
            
            # Validate predicted landmarks shape
            if pred_landmarks.shape != (68, 2):
                print(f"Skipping {img_path}: Expected 68 landmarks, got {pred_landmarks.shape}")
                continue
            # Skip images where prediction is all zeros
            if np.all(pred_landmarks == 0):
                print(f"Skipping {img_path}: All landmarks zeroed")
                continue
            # Compute NME error for the image
            nme = compute_nme(pred_landmarks, gt_landmarks)
            nmes.append(nme if not np.isnan(nme) else float('inf'))
            successful_images += 1
            
            # Draw predicted landmarks on the image
            draw = ImageDraw.Draw(img)
            for x, y in pred_landmarks:
                draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
            # Save annotated image in output directory
            img.save(os.path.join(output_dir, f"{model_name}_{os.path.basename(img_path)}"))
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    # Filter out invalid NMEs before computing average
    nmes = [n for n in nmes if not np.isnan(n) and n != float('inf')]
    avg_nme = np.mean(nmes) if nmes else 0.0
    # Calculate average FPS as total images divided by total detection time
    avg_fps = total_images / sum(total_times) if total_times else 0.0
    print(f"\n{model_name} - Average NME: {avg_nme:.2f}% (Success rate: {successful_images}/{total_images} = {(successful_images/total_images)*100:.1f}%) - Average FPS: {avg_fps:.1f}")
    # Plot CED curve for the evaluated model
    if nmes:
        plot_ced(nmes, model_name, os.path.basename(test_list_path).replace('.lst', ''), output_dir)
    return avg_nme, avg_fps

# Main entry point for evaluation script
if __name__ == "__main__":
    # Define test dataset list files for 300W subsets
    test_lists = {
        "Common": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_common.lst",
        "Challenging": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_challenging.lst",
        "Full": "~/2024/Facial_Landmark_Detection_Paper/300W/lists/300W_test_full.lst"
    }
    # Define base output directory for results
    output_base = os.path.expanduser("~/2024/Facial_Landmark_Detection_Paper/300W/results/results")
    # Instantiate model backends to evaluate
    models = {
        "Dlib": DlibBackend(),
        "FAN": FANBackend(),
        #"Mediapipe": MediapipeBackend(),
        #"FaceXFormer": FaceXFormerBackend(),
        "OpenFace": OpenFace()
    }
    
    # Dictionary to hold evaluation results for all subsets and models
    results = {subset: {} for subset in test_lists}
    # Iterate through subsets and models for evaluation
    for subset, list_path in test_lists.items():
        for model_name, backend in models.items():
            output_dir = os.path.join(output_base, subset, model_name)
            # Run evaluation and store results
            nme, fps = evaluate_300w(model_name, backend, os.path.expanduser(list_path), output_dir)
            results[subset][model_name] = {"nme": nme, "fps": fps}
    
    # Print a summary of all evaluation results
    print("\nEvaluation Summary:")
    for subset in test_lists:
        print(f"\n{subset} Subset:")
        for model_name, metrics in results[subset].items():
            print(f"{model_name}: NME {metrics['nme']:.2f}%, FPS {metrics['fps']:.1f}")
