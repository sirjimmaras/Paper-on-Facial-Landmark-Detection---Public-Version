# Import necessary libraries
import dlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from typing import Tuple
from scipy.spatial import Delaunay

# Rectangle class to store bounding box coordinates
class Rectangle:
    def __init__(self, left, top, right, bottom):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom

    @property
    def width(self): return self.right - self.left  # Rectangle width

    @property
    def height(self): return self.bottom - self.top  # Rectangle height

# FaceData holds face bounding box and list of landmarks
class FaceData:
    def __init__(self, rect=None, points=None):
        self.rect = rect
        self.points = points or ()  # Default to empty tuple if no landmarks

# Backend class using dlib for face detection and landmark extraction
class OpenFaceBackend:
    def __init__(self):
        self.device = "cpu"
        print(f"Using device: {self.device}")
        try:
            self.face_detector = dlib.get_frontal_face_detector()
            self.landmark_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        except Exception as e:
            print(f"Error initializing OpenFace components: {e}")
            raise

    # Detect face and extract 68 landmarks
    def detect(self, img: Image) -> Tuple[FaceData]:
        img_width, img_height = img.size
        try:
            img_np = np.array(img)
            gray = np.array(img.convert('L'))  # Convert to grayscale
            rects = self.face_detector(gray, 1)  # Detect face rectangles
            print(f"Detected {len(rects)} face(s)")
        except Exception as e:
            print(f"Error in face detection: {e}")
            return tuple()

        faces = []
        for rect in rects:
            dlib_rect = Rectangle(rect.left(), rect.top(), rect.right(), rect.bottom())
            landmarks = self.landmark_predictor(img_np, rect)
            points = [(int(landmarks.part(i).x), int(landmarks.part(i).y)) for i in range(68)]
            faces.append(FaceData(dlib_rect, tuple(points)))

        return tuple(faces)

# Generate Delaunay triangulation from a set of points
def get_delaunay_triangles(points: np.ndarray) -> np.ndarray:
    tri = Delaunay(points)
    return tri.simplices  # Return indices of triangle vertices

# Warp and blend corresponding triangles from source and target
def warp_triangle(img1: np.ndarray, img2: np.ndarray, tri1: np.ndarray, tri2: np.ndarray, alpha: float) -> Tuple[np.ndarray, tuple, np.ndarray]:
    r1 = cv2.boundingRect(tri1)
    r2 = cv2.boundingRect(tri2)

    # Convert triangle coordinates to local offset within bounding boxes
    tri1_offset = np.array([[p[0] - r1[0], p[1] - r1[1]] for p in tri1], dtype=np.float32)
    tri2_offset = np.array([[p[0] - r2[0], p[1] - r2[1]] for p in tri2], dtype=np.float32)

    # Interpolated triangle
    tri_morph = (1 - alpha) * tri1_offset + alpha * tri2_offset

    # Create triangle mask
    mask = np.zeros((r1[3], r1[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(tri_morph), (1.0, 1.0, 1.0))

    # Crop triangle regions from source and target
    t1_rect = img1[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]].astype(np.float32)
    t2_rect = img2[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]].astype(np.float32)

    size = (r1[2], r1[3])  # Width, height of the destination triangle
    warp_mat1 = cv2.getAffineTransform(tri1_offset, tri_morph)
    warp_mat2 = cv2.getAffineTransform(tri2_offset, tri_morph)

    # Apply affine transformation to both source and target triangles
    warped1 = cv2.warpAffine(t1_rect, warp_mat1, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    warped2 = cv2.warpAffine(t2_rect, warp_mat2, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Blend the two warped triangles
    blended = (1 - alpha) * warped1 + alpha * warped2
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    return blended, r1, mask

# Perform face morphing between two images
def face_morphing(source_path: str, target_path: str, output_path_with_dots: str, output_path_clean: str, alpha: float = 0.5):
    backend = OpenFaceBackend()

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
        target_img = target_img.resize(source_img.size, Image.Resampling.LANCZOS)
        print(f"Resized target image to: {target_img.size}")

    # Detect landmarks
    source_faces = backend.detect(source_img)
    target_faces = backend.detect(target_img)

    if not source_faces or not target_faces:
        print("Face morphing failed: No face detected in one or both images")
        return

    source_points = np.array(source_faces[0].points, dtype=np.float32)
    target_points = np.array(target_faces[0].points, dtype=np.float32)

    print(f"Source landmarks: {len(source_points)}, Target landmarks: {len(target_points)}")

    if len(source_points) != 68 or len(target_points) != 68:
        print("Error: Incomplete landmark detection")
        return

    # Interpolate points between source and target
    morph_points = (1 - alpha) * source_points + alpha * target_points
    morph_points = np.clip(morph_points, [0, 0], [source_img.size[0] - 1, source_img.size[1] - 1])

    # Get triangulation
    triangles = get_delaunay_triangles(morph_points)

    source_np = np.array(source_img).astype(np.float32)
    target_np = np.array(target_img).astype(np.float32)
    output_np = source_np.copy()

    # Warp and blend all triangles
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

    # Save morphed image with annotation and landmark dots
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
