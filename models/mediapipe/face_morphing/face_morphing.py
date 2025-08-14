import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from typing import Tuple
from scipy.spatial import Delaunay

# Container for 2D and 3D face landmarks
class FaceData:
    def __init__(self, points=None, points_3d=None):
        self.points = points or ()       # 2D landmarks (x, y)
        self.points_3d = points_3d or () # 3D landmarks (x, y, z)

# MediaPipe-based face landmark detection backend
class MediapipeBackend:
    def __init__(self):
        self.device = "cpu"
        print(f"Using device: {self.device}")
        self.mp_face_mesh = mp.solutions.face_mesh
        # Configure MediaPipe face mesh with static image mode
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.7
        )

    # Detect landmarks from a PIL image and return FaceData objects
    def detect(self, img: Image.Image) -> Tuple[FaceData]:
        img_width, img_height = img.size
        img_rgb = np.array(img.convert("RGB"))  # Convert to RGB NumPy array
        results = self.face_mesh.process(img_rgb)  # Run MediaPipe model
        if not results.multi_face_landmarks:
            print("No face detected")
            return tuple()
        
        faces = []
        for face_landmarks in results.multi_face_landmarks:
            points_2d = []
            points_3d = []
            for lm in face_landmarks.landmark:
                x, y = int(lm.x * img_width), int(lm.y * img_height)
                z = lm.z * img_width
                points_2d.append((x, y))
                points_3d.append((x, y, z))
            faces.append(FaceData(tuple(points_2d), tuple(points_3d)))
        print(f"Detected {len(faces)} face(s) with {len(faces[0].points) if faces else 0} landmarks")
        return tuple(faces)

# Compute Delaunay triangulation on 2D points
def get_delaunay_triangles(points: np.ndarray) -> np.ndarray:
    tri = Delaunay(points)
    return tri.simplices

# Warp a triangle from img1 and img2 to the blended position using affine transforms
def warp_triangle(img1: np.ndarray, img2: np.ndarray, tri1: np.ndarray, tri2: np.ndarray, alpha: float) -> Tuple[np.ndarray, tuple, np.ndarray]:
    r1 = cv2.boundingRect(tri1)
    r2 = cv2.boundingRect(tri2)
    
    tri1_offset = np.array([[p[0] - r1[0], p[1] - r1[1]] for p in tri1], dtype=np.float32)
    tri2_offset = np.array([[p[0] - r2[0], p[1] - r2[1]] for p in tri2], dtype=np.float32)
    
    tri_morph = (1 - alpha) * tri1_offset + alpha * tri2_offset  # Interpolated triangle

    mask = np.zeros((r1[3], r1[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(tri_morph), (1.0, 1.0, 1.0))  # Triangle mask

    # Crop triangle regions from both images
    t1_rect = img1[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]].astype(np.float32)
    t2_rect = img2[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]].astype(np.float32)
    
    size = (r1[2], r1[3])
    warp_mat1 = cv2.getAffineTransform(tri1_offset, tri_morph)
    warp_mat2 = cv2.getAffineTransform(tri2_offset, tri_morph)
    
    warped1 = cv2.warpAffine(t1_rect, warp_mat1, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    warped2 = cv2.warpAffine(t2_rect, warp_mat2, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    blended = (1 - alpha) * warped1 + alpha * warped2  # Interpolate pixel values
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    
    return blended, r1, mask

# Reduce 468-point MediaPipe landmarks to 68 key landmarks for compatibility
def select_key_landmarks(points: list) -> list:
    num_points = len(points)
    print(f"Selecting key landmarks from {num_points} points")
    key_indices = [
        33, 263, 1, 61, 291, 199,
        70, 63, 105, 66, 107,
        300, 293, 334, 296, 336,
        133, 173, 157, 158, 159,
        362, 398, 384, 385, 386,
        4, 195, 197, 6, 168,
        78, 191, 80, 81, 82,
        13, 312, 311, 310, 415,
        130, 215, 214, 213, 412,
        226, 113, 225, 224, 223,
        356, 454, 323, 361, 288,
        397, 365, 379, 378, 400,
        377, 152, 148, 176, 149,
        150, 136, 172, 58, 132,
        93, 234
    ]
    valid_indices = [i for i in key_indices if i < num_points and i < 468]
    if len(valid_indices) != 68:
        print(f"Warning: Only {len(valid_indices)} valid key landmarks selected")
    return [points[i] for i in valid_indices]

# Main morphing function
def face_morphing(source_path: str, target_path: str, output_path_with_dots: str, output_path_clean: str, alpha: float = 0.5):
    backend = MediapipeBackend()
    
    # Load source and target images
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
    if source_img.size != target_img.size:
        # Resize target to match source
        target_img = target_img.resize(source_img.size, Image.Resampling.LANCZOS)
        print(f"Resized target image to: {target_img.size}")
    
    # Detect landmarks
    source_faces = backend.detect(source_img)
    target_faces = backend.detect(target_img)
    
    if not source_faces or not target_faces:
        print("Face morphing failed: No face detected in one or both images")
        return
    
    source_points = source_faces[0].points
    target_points = target_faces[0].points
    
    print(f"Source landmarks: {len(source_points)}, Target landmarks: {len(target_points)}")

    # Use only 68 landmarks if full 468 are not available
    if len(source_points) not in [468, 478] or len(target_points) not in [468, 478]:
        print("Falling back to 68 key landmarks")
        source_points = select_key_landmarks(source_points)
        target_points = select_key_landmarks(target_points)
        if len(source_points) < 68 or len(target_points) < 68:
            print("Error: Incomplete key landmark detection")
            return
    else:
        source_points = source_points[:468]
        target_points = target_points[:468]
    
    source_points = np.array(source_points, dtype=np.float32)
    target_points = np.array(target_points, dtype=np.float32)
    
    # Compute interpolated landmark positions
    morph_points = (1 - alpha) * source_points + alpha * target_points
    morph_points = np.clip(morph_points, [0, 0], [source_img.size[0] - 1, source_img.size[1] - 1])
    
    # Generate triangulation
    triangles = get_delaunay_triangles(morph_points)
    
    # Convert images to NumPy for pixel manipulation
    source_np = np.array(source_img).astype(np.float32)
    target_np = np.array(target_img).astype(np.float32)
    output_np = source_np.copy()
    
    # Warp and blend each triangle
    for tri in triangles:
        tri_source = source_points[tri]
        tri_target = target_points[tri]
        tri_morph = morph_points[tri]
        
        warped_triangle, rect, mask = warp_triangle(source_np, target_np, tri_source, tri_target, alpha)
        
        x, y, w, h = rect
        output_np[y:y+h, x:x+w] = output_np[y:y+h, x:x+w] * (1 - mask) + warped_triangle * mask
    
    output_np = np.clip(output_np, 0, 255).astype(np.uint8)
    
    # Save clean morphed image
    output_clean_img = Image.fromarray(output_np)
    try:
        output_clean_img.save(output_path_clean)
        print(f"Clean output saved to {output_path_clean}")
    except Exception as e:
        print(f"Error saving clean output image: {e}")
    
    # Save debug version with landmark dots and label
    output_with_dots_img = Image.fromarray(output_np)
    draw = ImageDraw.Draw(output_with_dots_img)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    draw.text((10, 10), f"Morph (alpha={alpha})", fill="black", font=font)
    
    for x, y in morph_points:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    
    try:
        output_with_dots_img.save(output_path_with_dots)
        print(f"Output with dots saved to {output_path_with_dots}")
    except Exception as e:
        print(f"Error saving output image with dots: {e}")

# Entry point
if __name__ == "__main__":
    source_path = "source.jpg"
    target_path = "target.jpg"
    output_path_with_dots = "output_face_morph_with_dots.jpg"
    output_path_clean = "output_face_morph_clean.jpg"
    face_morphing(source_path, target_path, output_path_with_dots, output_path_clean)
