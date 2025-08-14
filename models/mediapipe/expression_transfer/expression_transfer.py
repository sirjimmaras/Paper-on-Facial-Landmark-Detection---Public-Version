import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw
from typing import Tuple
import cv2
from scipy.spatial import Delaunay

# Container class for face landmarks points
class FaceData:
    def __init__(self, points=None):
        self.points = points or ()  # Store points as tuple or empty tuple if None

# MediaPipe backend for detecting face landmarks
class MediapipeBackend:
    def __init__(self):
        self.device = "cpu"  # MediaPipe runs on CPU by default
        print(f"Using device: {self.device}")
        self.mp_face_mesh = mp.solutions.face_mesh
        # Initialize face mesh model for static images with one face max
        self.face_mesh = self.mp_face_mesh.FaceMesh(static_image_mode=True,
                                                    max_num_faces=1,
                                                    refine_landmarks=True,
                                                    min_detection_confidence=0.5)

    # Detect face landmarks in a PIL image, return tuple of FaceData
    def detect(self, img: Image) -> Tuple[FaceData]:
        img_width, img_height = img.size
        img_rgb = np.array(img.convert("RGB"))  # Convert PIL image to RGB numpy array
        results = self.face_mesh.process(img_rgb)  # Run MediaPipe face mesh

        if not results.multi_face_landmarks:  # No face detected
            print("No face detected")
            return tuple()
        
        faces = []
        for face_landmarks in results.multi_face_landmarks:
            points = []
            # Extract 2D landmarks and scale to image size
            for lm in face_landmarks.landmark:
                x, y = int(lm.x * img_width), int(lm.y * img_height)
                points.append((x, y))
            faces.append(FaceData(tuple(points)))  # Store as FaceData instance
        print(f"Detected {len(faces)} face(s)")
        return tuple(faces)

# Warp a triangular region from img_src to img_dst using corresponding triangles
def warp_triangle(img_src, img_dst, tri_src, tri_dst):
    # Get bounding rectangles for source and destination triangles
    r1 = cv2.boundingRect(np.float32([tri_src]))
    r2 = cv2.boundingRect(np.float32([tri_dst]))
    
    # Offset triangle points relative to bounding rectangles
    tri1_cropped = [(p[0] - r1[0], p[1] - r1[1]) for p in tri_src]
    tri2_cropped = [(p[0] - r2[0], p[1] - r2[1]) for p in tri_dst]
    
    # Crop the source image patch for the triangle
    img1_cropped = img_src[r1[1]:r1[1]+r1[3], r1[0]:r1[0]+r1[2]]
    if img1_cropped.size == 0:  # If empty region, skip warping
        return img_dst
    
    # Calculate affine transform from source to destination triangle
    warp_mat = cv2.getAffineTransform(np.float32(tri1_cropped), np.float32(tri2_cropped))
    # Apply affine warp on cropped source triangle to destination size
    img2_cropped = cv2.warpAffine(img1_cropped, warp_mat, (r2[2], r2[3]), None,
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    # Create a mask for the destination triangle region
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.int32(tri2_cropped), (1, 1, 1), 16, 0)
    
    # Blend the warped triangle patch into the destination image using the mask
    img_dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = \
        img_dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] * (1 - mask) + img2_cropped * mask
    return img_dst

# Perform expression transfer from source image to target image
def expression_transfer(source_img_path: str, target_img_path: str, output_path_with_dots: str, output_path_clean: str):
    backend = MediapipeBackend()
    
    # Load source and target images, convert to RGB
    try:
        source_img = Image.open(source_img_path).convert("RGB")
        target_img = Image.open(target_img_path).convert("RGB")
    except FileNotFoundError as e:
        print(f"Error: Image not found - {e}")
        return
    except Exception as e:
        print(f"Error loading image: {e}")
        return
    
    # Detect face landmarks in both images
    source_faces = backend.detect(source_img)
    target_faces = backend.detect(target_img)
    
    # Check that both faces are detected
    if not source_faces or not target_faces:
        print("Expression transfer failed: No face detected in one or both images")
        return
    
    # Convert detected landmarks to NumPy arrays for processing
    source_points = np.array(source_faces[0].points, dtype=np.float32)
    target_points = np.array(target_faces[0].points, dtype=np.float32)
    
    # Convert images to NumPy arrays for warping
    source_img_np = np.array(source_img)
    target_img_np = np.array(target_img)
    
    # Compute Delaunay triangulation for source face landmarks
    tri = Delaunay(source_points)
    
    # Warp each triangle from source face to corresponding triangle on target face
    for simplex in tri.simplices:
        tri_src = source_points[simplex]
        tri_dst = target_points[simplex]
        target_img_np = warp_triangle(source_img_np, target_img_np, tri_src, tri_dst)
    
    # Create PIL image for clean output (no dots)
    clean_img = Image.fromarray(target_img_np)
    
    # Create PIL image for output with landmark dots
    img_with_dots = Image.fromarray(target_img_np.copy())
    draw = ImageDraw.Draw(img_with_dots)
    # Draw red dots on each landmark position
    for x, y in target_points:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    
    # Save both images and report success or errors
    try:
        clean_img.save(output_path_clean)
        img_with_dots.save(output_path_with_dots)
        print(f"Clean output saved to {output_path_clean}")
        print(f"Output with dots saved to {output_path_with_dots}")
    except Exception as e:
        print(f"Error saving output images: {e}")

# Script entry point
if __name__ == "__main__":
    source_img_path = "source.jpg"
    target_img_path = "target.jpg"
    output_path_with_dots = "output_expression_transfer_with_dots.jpg"
    output_path_clean = "output_expression_transfer_clean.jpg"
    expression_transfer(source_img_path, target_img_path, output_path_with_dots, output_path_clean)
