import face_alignment
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
import torch
from typing import Tuple
from scipy.spatial import Delaunay

# Class to store facial landmark points for a detected face
class FaceData:
    def __init__(self, points=None):
        # points is a tuple of (x, y) tuples representing landmark coordinates
        self.points = points or ()

# Backend class wrapping the face_alignment library for landmark detection
class FANBackend:
    def __init__(self):
        # Select device: GPU if available else CPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        try:
            # Initialize face_alignment detector with 2D landmarks and SFD face detector
            self.fa = face_alignment.FaceAlignment(
                face_alignment.LandmarksType.TWO_D,
                device=self.device,
                face_detector='sfd'
            )
        except Exception as e:
            print(f"Error initializing FAN components: {e}")
            raise

    def detect(self, img: Image.Image) -> Tuple[FaceData]:
        # Convert PIL image to RGB numpy array for face_alignment
        img_np = np.array(img.convert("RGB"))
        try:
            # Get landmarks for all faces detected in the image
            landmarks = self.fa.get_landmarks(img_np)
            print(f"Detected {len(landmarks) if landmarks else 0} face(s)")
        except Exception as e:
            print(f"Error in face detection: {e}")
            return tuple()
        
        # Return empty tuple if no landmarks detected
        if landmarks is None or len(landmarks) == 0:
            return tuple()
        
        faces = []
        # Convert landmarks to integer pixel coordinates and create FaceData instances
        for lm in landmarks:
            points = [(int(x), int(y)) for x, y in lm]
            faces.append(FaceData(tuple(points)))
        
        return tuple(faces)

# Compute Delaunay triangulation from points to get triangle indices
def get_delaunay_triangles(points: np.ndarray) -> np.ndarray:
    tri = Delaunay(points)
    return tri.simplices

# Warp a triangle from img1 and img2 to intermediate shape based on alpha blending
def warp_triangle(img1: np.ndarray, img2: np.ndarray, tri1: np.ndarray, tri2: np.ndarray, alpha: float) -> Tuple[np.ndarray, tuple, np.ndarray]:
    # Compute bounding rectangles around the triangles
    r1 = cv2.boundingRect(tri1)
    r2 = cv2.boundingRect(tri2)
    
    # Offset triangle points relative to bounding rectangles
    tri1_offset = np.array([[p[0] - r1[0], p[1] - r1[1]] for p in tri1], dtype=np.float32)
    tri2_offset = np.array([[p[0] - r2[0], p[1] - r2[1]] for p in tri2], dtype=np.float32)
    
    # Compute intermediate triangle shape by linear interpolation of points
    tri_morph = (1 - alpha) * tri1_offset + alpha * tri2_offset
    
    # Create mask for the intermediate triangle region
    mask = np.zeros((r1[3], r1[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(tri_morph), (1.0, 1.0, 1.0))
    
    # Extract regions of interest (ROI) from input images corresponding to bounding rectangles
    t1_rect = img1[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]].astype(np.float32)
    t2_rect = img2[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]].astype(np.float32)
    
    size = (r1[2], r1[3])  # Width, Height of bounding rectangle
    
    # Compute affine transforms from source and target triangles to the morphed triangle
    warp_mat1 = cv2.getAffineTransform(tri1_offset, tri_morph)
    warp_mat2 = cv2.getAffineTransform(tri2_offset, tri_morph)
    
    # Apply affine warp to both ROIs
    warped1 = cv2.warpAffine(t1_rect, warp_mat1, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    warped2 = cv2.warpAffine(t2_rect, warp_mat2, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    # Blend warped images according to alpha blending factor
    blended = (1 - alpha) * warped1 + alpha * warped2
    # Clip pixel values to valid range and convert to uint8
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    
    # Return blended patch, bounding rectangle, and mask for blending into final image
    return blended, r1, mask

# Main function to morph face expressions between two images
def face_morphing(source_path: str, target_path: str, output_path_with_dots: str, output_path_clean: str, alpha: float = 0.5):
    backend = FANBackend()
    
    try:
        # Load source and target images as RGB PIL Images
        source_img = Image.open(source_path).convert("RGB")
        target_img = Image.open(target_path).convert("RGB")
    except FileNotFoundError as e:
        print(f"Error: Image not found - {e}")
        return
    except Exception as e:
        print(f"Error loading image: {e}")
        return
    
    print(f"Source image size: {source_img.size}, Target image size: {target_img.size}")
    # Resize target image to source image size if they differ
    if source_img.size != target_img.size:
        target_img = target_img.resize(source_img.size, Image.Resampling.LANCZOS)
        print(f"Resized target image to: {target_img.size}")
    
    # Detect facial landmarks in source and target images
    source_faces = backend.detect(source_img)
    target_faces = backend.detect(target_img)
    
    # Check presence of faces and landmarks
    if not source_faces or not target_faces:
        print("Face morphing failed: No face detected in one or both images")
        return
    
    # Convert detected landmarks to numpy arrays for further processing
    source_points = np.array(source_faces[0].points, dtype=np.float32)
    target_points = np.array(target_faces[0].points, dtype=np.float32)
    
    print(f"Source landmarks: {len(source_points)}, Target landmarks: {len(target_points)}")
    
    # Verify complete landmark detection (68 points expected)
    if len(source_points) != 68 or len(target_points) != 68:
        print("Error: Incomplete landmark detection")
        return
    
    # Calculate intermediate (morphed) landmarks by alpha blending
    morph_points = (1 - alpha) * source_points + alpha * target_points
    # Ensure points stay within image boundaries
    morph_points = np.clip(morph_points, [0, 0], [source_img.size[0] - 1, source_img.size[1] - 1])
    
    # Compute Delaunay triangulation on morphed points for mesh triangles
    triangles = get_delaunay_triangles(morph_points)
    
    # Convert images to float32 numpy arrays for processing
    source_np = np.array(source_img).astype(np.float32)
    target_np = np.array(target_img).astype(np.float32)
    output_np = source_np.copy()  # Initialize output as copy of source
    
    # Warp each triangle and blend into output image
    for tri in triangles:
        tri_source = source_points[tri]
        tri_target = target_points[tri]
        tri_morph = morph_points[tri]
        
        # Warp triangles from source and target to intermediate shape
        warped_triangle, rect, mask = warp_triangle(source_np, target_np, tri_source, tri_target, alpha)
        
        x, y, w, h = rect
        # Blend warped triangle patch into output image using the mask
        output_np[y:y+h, x:x+w] = output_np[y:y+h, x:x+w] * (1 - mask) + warped_triangle * mask
    
    # Clip pixel values and convert to uint8 for image saving
    output_np = np.clip(output_np, 0, 255).astype(np.uint8)
    
    # Create PIL Image from output array for clean result
    output_clean_img = Image.fromarray(output_np)
    try:
        output_clean_img.save(output_path_clean)
        print(f"Clean output saved to {output_path_clean}")
    except Exception as e:
        print(f"Error saving clean output image: {e}")
    
    # Create image with landmark dots and annotation for visualization
    output_with_dots_img = Image.fromarray(output_np)
    draw = ImageDraw.Draw(output_with_dots_img)
    try:
        # Attempt to load Arial font, fallback to default if unavailable
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    # Draw annotation text on top-left corner
    draw.text((10, 10), f"Morph (alpha={alpha})", fill="white", font=font)
    
    # Draw red circles at each morphed landmark point
    for x, y in morph_points:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    
    try:
        output_with_dots_img.save(output_path_with_dots)
        print(f"Output with dots saved to {output_path_with_dots}")
    except Exception as e:
        print(f"Error saving output image with dots: {e}")

# Run face morphing process if script is executed directly
if __name__ == "__main__":
    source_path = "source.jpg"
    target_path = "target.jpg"
    output_path_with_dots = "output_face_morph_with_dots.jpg"
    output_path_clean = "output_face_morph_clean.jpg"
    face_morphing(source_path, target_path, output_path_with_dots, output_path_clean)
