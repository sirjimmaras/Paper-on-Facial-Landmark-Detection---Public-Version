import torch
import numpy as np
from PIL import Image, ImageDraw
from typing import Tuple
import cv2
from scipy.spatial import Delaunay
from face_alignment import FaceAlignment, LandmarksType

# Container class for storing detected face landmarks
class FaceData:
    def __init__(self, points=None):
        self.points = points or ()  # Store points as tuple or empty tuple if None

# Backend using Face Alignment Network (FAN) for landmark detection
class FANBackend:
    def __init__(self, device=None):
        # Select device: use provided device or auto-detect CUDA if available
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        # Initialize face alignment with 2D landmarks on selected device
        self.fa = FaceAlignment(LandmarksType.TWO_D, device=self.device)

    # Detect face landmarks in a PIL image and return tuple of FaceData
    def detect(self, img: Image.Image) -> Tuple[FaceData]:
        # Get landmarks from image as numpy array
        landmarks = self.fa.get_landmarks_from_image(np.array(img))
        if landmarks is None:  # No faces detected
            print("No faces detected")
            return tuple()
        faces = []
        # Convert landmarks to integer tuples and wrap in FaceData
        for points in landmarks:
            points_tuple = tuple((int(x), int(y)) for x, y in points)
            faces.append(FaceData(points_tuple))
        print(f"Detected {len(faces)} face(s)")
        return tuple(faces)

# Warp a triangular region from source image to destination image using corresponding triangles
def warp_triangle(img_src, img_dst, tri_src, tri_dst):
    # Calculate bounding rectangles for source and destination triangles
    r1 = cv2.boundingRect(np.float32([tri_src]))
    r2 = cv2.boundingRect(np.float32([tri_dst]))
    
    # Offset triangle points relative to bounding rectangles
    tri1_cropped = [(p[0] - r1[0], p[1] - r1[1]) for p in tri_src]
    tri2_cropped = [(p[0] - r2[0], p[1] - r2[1]) for p in tri_dst]
    
    # Crop the source image patch corresponding to source triangle bounding box
    img1_cropped = img_src[r1[1]:r1[1]+r1[3], r1[0]:r1[0]+r1[2]]
    if img1_cropped.size == 0:  # If no pixels cropped, skip warping
        return img_dst
    
    # Calculate affine transform matrix from source to destination cropped triangles
    warp_mat = cv2.getAffineTransform(np.float32(tri1_cropped), np.float32(tri2_cropped))
    # Warp the cropped source triangle patch to the destination triangle size and shape
    img2_cropped = cv2.warpAffine(img1_cropped, warp_mat, (r2[2], r2[3]), None,
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    # Create a mask for the destination triangle region
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(tri2_cropped), (1.0, 1.0, 1.0), 16, 0)
    
    # Extract the corresponding slice from destination image for blending
    dst_slice = img_dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]]
    # Check shape compatibility between mask and destination slice
    if dst_slice.shape[:2] != mask.shape[:2]:
        print(f"Dimension mismatch: dst_slice {dst_slice.shape}, mask {mask.shape}")
        return img_dst
    
    # Blend warped triangle into destination image using the mask
    img_dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = \
        dst_slice * (1.0 - mask) + img2_cropped * mask
    return img_dst

# Perform expression transfer between source and target images
def expression_transfer(source_img_path: str, target_img_path: str, output_path_with_dots: str, output_path_clean: str):
    backend = FANBackend()  # Initialize FAN backend
    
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
    
    # Detect faces and landmarks in both images
    source_faces = backend.detect(source_img)
    target_faces = backend.detect(target_img)
    
    # Ensure faces were detected in both images
    if not source_faces or not target_faces:
        print("Expression transfer failed: No face detected in one or both images")
        return
    
    # Convert landmarks to numpy float32 arrays for processing
    source_points = np.array(source_faces[0].points, dtype=np.float32)
    target_points = np.array(target_faces[0].points, dtype=np.float32)
    
    # Convert PIL images to numpy float32 arrays for warping
    source_img_np = np.array(source_img, dtype=np.float32)
    target_img_np = np.array(target_img, dtype=np.float32)
    
    # Perform Delaunay triangulation on source face landmarks
    tri = Delaunay(source_points)
    
    # Warp each triangle from source to target image
    for simplex in tri.simplices:
        tri_src = source_points[simplex]
        tri_dst = target_points[simplex]
        target_img_np = warp_triangle(source_img_np, target_img_np, tri_src, tri_dst)
    
    # Create PIL Image from resulting numpy array for clean output
    clean_img = Image.fromarray(target_img_np.astype(np.uint8))
    
    # Create image with landmark dots for visualization
    img_with_dots = Image.fromarray(target_img_np.copy().astype(np.uint8))
    draw = ImageDraw.Draw(img_with_dots)
    # Draw red dots on each landmark coordinate
    for x, y in target_points:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    
    # Save output images and print status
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
