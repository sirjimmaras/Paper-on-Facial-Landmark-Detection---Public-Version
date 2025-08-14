import face_alignment
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
import torch
from typing import Tuple
from scipy.spatial import Delaunay

# Class to hold facial landmark points (2D coordinates)
class FaceData:
    def __init__(self, points=None):
        self.points = points or ()  # 2D points (x, y)

# Backend wrapper for Face Alignment Network (FAN) using face_alignment library
class FANBackend:
    def __init__(self):
        # Select device: prefer CUDA if available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        try:
            # Initialize FAN with 2D landmarks and SFD face detector for robustness
            self.fa = face_alignment.FaceAlignment(
                face_alignment.LandmarksType.TWO_D,
                device=self.device,
                face_detector='sfd'  # More robust face detector
            )
        except Exception as e:
            print(f"Error initializing FAN components: {e}")
            raise

    # Detect landmarks from a PIL image, return tuple of FaceData objects
    def detect(self, img: Image.Image) -> Tuple[FaceData]:
        img_np = np.array(img.convert("RGB"))  # Convert PIL image to RGB numpy array
        try:
            landmarks = self.fa.get_landmarks(img_np)  # Detect landmarks
            print(f"Detected {len(landmarks) if landmarks else 0} face(s)")
        except Exception as e:
            print(f"Error in face detection: {e}")
            return tuple()
        
        if landmarks is None or len(landmarks) == 0:
            return tuple()
        
        faces = []
        # Convert each set of landmarks to integer tuples and wrap in FaceData
        for lm in landmarks:
            points = [(int(x), int(y)) for x, y in lm]
            faces.append(FaceData(tuple(points)))
        
        return tuple(faces)

# Get Delaunay triangles indices for given points array
def get_delaunay_triangles(points: np.ndarray) -> np.ndarray:
    tri = Delaunay(points)
    return tri.simplices

# Warp corresponding triangles from img1 and img2 with blending parameter alpha
def warp_triangle(img1: np.ndarray, img2: np.ndarray, tri1: np.ndarray, tri2: np.ndarray, alpha: float) -> Tuple[np.ndarray, tuple, np.ndarray]:
    r1 = cv2.boundingRect(tri1)  # Bounding rect of triangle in img1
    r2 = cv2.boundingRect(tri2)  # Bounding rect of triangle in img2
    
    # Offset triangle coordinates relative to their bounding rectangles
    tri1_offset = np.array([[p[0] - r1[0], p[1] - r1[1]] for p in tri1], dtype=np.float32)
    tri2_offset = np.array([[p[0] - r2[0], p[1] - r2[1]] for p in tri2], dtype=np.float32)
    
    # Interpolate triangle positions based on alpha blending
    tri_morph = (1 - alpha) * tri1_offset + alpha * tri2_offset
    
    # Create mask for the warped triangle region in destination
    mask = np.zeros((r1[3], r1[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(tri_morph), (1.0, 1.0, 1.0))
    
    # Crop corresponding patches from both source and target images
    t1_rect = img1[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]].astype(np.float32)
    t2_rect = img2[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]].astype(np.float32)
    
    size = (r1[2], r1[3])  # Size of bounding rect
    
    # Compute affine transformation matrices for warping triangles to morphed shape
    warp_mat1 = cv2.getAffineTransform(tri1_offset, tri_morph)
    warp_mat2 = cv2.getAffineTransform(tri2_offset, tri_morph)
    
    # Warp source and target triangles to morphed shape
    warped1 = cv2.warpAffine(t1_rect, warp_mat1, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    warped2 = cv2.warpAffine(t2_rect, warp_mat2, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    # Blend warped triangles using alpha parameter
    blended = (1 - alpha) * warped1 + alpha * warped2
    blended = np.clip(blended, 0, 255).astype(np.uint8)  # Clip to valid pixel range
    
    return blended, r1, mask

# Main face morphing function that blends source and target faces with alpha
def face_morphing(source_path: str, target_path: str, output_path_with_dots: str, output_path_clean: str, alpha: float = 0.5):
    backend = FANBackend()
    
    # Load source and target images with error handling
    try:
        source_img = Image.open(source_path).convert("RGB")
        target_img = Image.open(target_path).convert("RGB")
    except FileNotFoundError as e:
        print(f"Error: Image not found - {e}")
        return
    except Exception as e:
        print(f"Error loading image: {e}")
        return
    
    print(f"Source image size: {source_img.size}, Target image size: {target_img.size}")
    # Resize target to source size if needed
    if source_img.size != target_img.size:
        target_img = target_img.resize(source_img.size, Image.Resampling.LANCZOS)
        print(f"Resized target image to: {target_img.size}")
    
    # Detect facial landmarks on both images
    source_faces = backend.detect(source_img)
    target_faces = backend.detect(target_img)
    
    if not source_faces or not target_faces:
        print("Face morphing failed: No face detected in one or both images")
        return
    
    source_points = np.array(source_faces[0].points, dtype=np.float32)
    target_points = np.array(target_faces[0].points, dtype=np.float32)
    
    print(f"Source landmarks: {len(source_points)}, Target landmarks: {len(target_points)}")
    
    # Expect exactly 68 landmarks for both faces
    if len(source_points) != 68 or len(target_points) != 68:
        print("Error: Incomplete landmark detection")
        return
    
    # Compute intermediate morph points by linear interpolation of landmarks
    morph_points = (1 - alpha) * source_points + alpha * target_points
    # Clamp morph points to image boundaries
    morph_points = np.clip(morph_points, [0, 0], [source_img.size[0] - 1, source_img.size[1] - 1])
    
    # Get Delaunay triangulation on morph points for consistent triangle indexing
    triangles = get_delaunay_triangles(morph_points)
    
    # Convert images to float32 numpy arrays for processing
    source_np = np.array(source_img).astype(np.float32)
    target_np = np.array(target_img).astype(np.float32)
    output_np = source_np.copy()
    
    # Warp and blend each triangle region
    for tri in triangles:
        tri_source = source_points[tri]
        tri_target = target_points[tri]
        tri_morph = morph_points[tri]
        
        warped_triangle, rect, mask = warp_triangle(source_np, target_np, tri_source, tri_target, alpha)
        
        x, y, w, h = rect
        # Blend warped triangle into output image
        output_np[y:y+h, x:x+w] = output_np[y:y+h, x:x+w] * (1 - mask) + warped_triangle * mask
    
    # Clip output to valid pixel range and convert to uint8
    output_np = np.clip(output_np, 0, 255).astype(np.uint8)
    
    # Save clean morphed image
    output_clean_img = Image.fromarray(output_np)
    try:
        output_clean_img.save(output_path_clean)
        print(f"Clean output saved to {output_path_clean}")
    except Exception as e:
        print(f"Error saving clean output image: {e}")
    
    # Save morphed image with landmark dots and annotation text
    output_with_dots_img = Image.fromarray(output_np)
    draw = ImageDraw.Draw(output_with_dots_img)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    draw.text((10, 10), f"Morph (alpha={alpha})", fill="black", font=font)
    
    # Draw red circles at morph landmark positions
    for x, y in morph_points:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    
    try:
        output_with_dots_img.save(output_path_with_dots)
        print(f"Output with dots saved to {output_path_with_dots}")
    except Exception as e:
        print(f"Error saving output image with dots: {e}")

# Script entry point
if __name__ == "__main__":
    source_path = "source.jpg"
    target_path = "target.jpg"
    output_path_with_dots = "output_face_morph_with_dots.jpg"
    output_path_clean = "output_face_morph_clean.jpg"
    face_morphing(source_path, target_path, output_path_with_dots, output_path_clean)
