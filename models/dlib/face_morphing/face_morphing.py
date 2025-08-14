import dlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from typing import Tuple
from scipy.spatial import Delaunay

# Rectangle class represents a bounding box with left, top, right, bottom coordinates
class Rectangle:
    def __init__(self, left, top, right, bottom):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom
    
    @property
    def width(self):
        # Width of rectangle = right - left
        return self.right - self.left
    
    @property
    def height(self):
        # Height of rectangle = bottom - top
        return self.bottom - self.top

# FaceData holds detected face bounding rectangle and facial landmark points
class FaceData:
    def __init__(self, rect=None, points=None):
        self.rect = rect  # Rectangle object for face bounding box
        self.points = points or ()  # Tuple of landmark points (x, y)

# Backend class for face detection and landmark extraction using dlib
class DlibBackend:
    def __init__(self):
        self.device = "cpu"  # Dlib runs on CPU
        print(f"Using device: {self.device}")
        try:
            # Initialize dlib's frontal face detector
            self.face_detector = dlib.get_frontal_face_detector()
            # Load dlib's pretrained 68-point landmark predictor model
            self.landmark_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        except Exception as e:
            # Print error and re-raise on failure to load components
            print(f"Error initializing Dlib components: {e}")
            raise

    def detect(self, img: Image.Image) -> Tuple[FaceData]:
        # Convert input PIL image to numpy array in RGB format
        img_np = np.array(img.convert("RGB"))
        # Convert RGB image to grayscale as dlib face detector works on grayscale
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        try:
            # Detect faces with upsampling=1 for better detection of smaller faces
            rects = self.face_detector(gray, 1)
            print(f"Detected {len(rects)} face(s)")
        except Exception as e:
            # Handle detection errors gracefully
            print(f"Error in face detection: {e}")
            return tuple()
        
        faces = []
        # For each detected face rectangle
        for rect in rects:
            # Create Rectangle object from dlib rectangle coordinates
            dlib_rect = Rectangle(rect.left(), rect.top(), rect.right(), rect.bottom())
            # Predict facial landmarks for the detected face
            landmarks = self.landmark_predictor(img_np, rect)
            # Extract landmark points as a list of (x, y) tuples
            points = [(int(landmarks.part(i).x), int(landmarks.part(i).y)) for i in range(68)]
            # Append FaceData object with rectangle and landmark points
            faces.append(FaceData(dlib_rect, tuple(points)))
        
        # Return detected faces as a tuple
        return tuple(faces)

# Function to compute Delaunay triangulation on the given points
def get_delaunay_triangles(points: np.ndarray) -> np.ndarray:
    tri = Delaunay(points)  # Compute triangulation
    return tri.simplices  # Return indices of triangle vertices

# Function to warp and blend a triangle region from two images according to alpha blending
def warp_triangle(img1: np.ndarray, img2: np.ndarray, tri1: np.ndarray, tri2: np.ndarray, alpha: float) -> Tuple[np.ndarray, tuple, np.ndarray]:
    # Compute bounding rectangles for triangles in both images
    r1 = cv2.boundingRect(tri1)
    r2 = cv2.boundingRect(tri2)
    
    # Offset triangle coordinates to local bounding rectangle coordinates
    tri1_offset = np.array([[p[0] - r1[0], p[1] - r1[1]] for p in tri1], dtype=np.float32)
    tri2_offset = np.array([[p[0] - r2[0], p[1] - r2[1]] for p in tri2], dtype=np.float32)
    
    # Compute intermediate triangle points by alpha blending the offsets
    tri_morph = (1 - alpha) * tri1_offset + alpha * tri2_offset
    
    # Create mask for the morphed triangle area (3-channel float mask)
    mask = np.zeros((r1[3], r1[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(tri_morph), (1.0, 1.0, 1.0))
    
    # Extract rectangular patches from both source images corresponding to bounding rectangles
    t1_rect = img1[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]].astype(np.float32)
    t2_rect = img2[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]].astype(np.float32)
    
    size = (r1[2], r1[3])  # Size of bounding rectangle
    
    # Compute affine transform matrices from triangle coordinates to morphed triangle
    warp_mat1 = cv2.getAffineTransform(tri1_offset, tri_morph)
    warp_mat2 = cv2.getAffineTransform(tri2_offset, tri_morph)
    
    # Warp the rectangular patches from both images to morphed triangle shape
    warped1 = cv2.warpAffine(t1_rect, warp_mat1, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    warped2 = cv2.warpAffine(t2_rect, warp_mat2, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    # Blend the warped patches according to alpha blending parameter
    blended = (1 - alpha) * warped1 + alpha * warped2
    # Clip values to valid pixel range and convert to uint8
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    
    # Return blended patch, bounding rectangle, and mask for composition
    return blended, r1, mask

# Main function to morph two faces based on facial landmarks and Delaunay triangulation
def face_morphing(source_path: str, target_path: str, output_path_with_dots: str, output_path_clean: str, alpha: float = 0.5):
    backend = DlibBackend()  # Initialize face detection backend
    
    try:
        # Load source and target images and convert to RGB
        source_img = Image.open(source_path).convert("RGB")
        target_img = Image.open(target_path).convert("RGB")
    except FileNotFoundError as e:
        print(f"Error: Image not found - {e}")
        return
    except Exception as e:
        print(f"Error loading image: {e}")
        return
    
    # Print sizes of source and target images
    print(f"Source image size: {source_img.size}, Target image size: {target_img.size}")
    # Resize target image to match source size if needed, using high-quality resampling
    if source_img.size != target_img.size:
        target_img = target_img.resize(source_img.size, Image.Resampling.LANCZOS)
        print(f"Resized target image to: {target_img.size}")
    
    # Detect faces and landmarks in source and target images
    source_faces = backend.detect(source_img)
    target_faces = backend.detect(target_img)
    
    # Check if faces detected in both images
    if not source_faces or not target_faces:
        print("Face morphing failed: No face detected in one or both images")
        return
    
    # Extract landmark points for first detected face in each image as float32 numpy arrays
    source_points = np.array(source_faces[0].points, dtype=np.float32)
    target_points = np.array(target_faces[0].points, dtype=np.float32)
    
    print(f"Source landmarks: {len(source_points)}, Target landmarks: {len(target_points)}")
    
    # Check if landmark detection is complete (68 points)
    if len(source_points) != 68 or len(target_points) != 68:
        print("Error: Incomplete landmark detection")
        return
    
    # Compute intermediate morph points by linear interpolation according to alpha
    morph_points = (1 - alpha) * source_points + alpha * target_points
    # Clamp morph points to be inside the image boundaries
    morph_points = np.clip(morph_points, [0, 0], [source_img.size[0] - 1, source_img.size[1] - 1])
    
    # Compute Delaunay triangles for morph points
    triangles = get_delaunay_triangles(morph_points)
    
    # Convert source and target images to numpy float arrays for processing
    source_np = np.array(source_img).astype(np.float32)
    target_np = np.array(target_img).astype(np.float32)
    # Initialize output image with source image as base
    output_np = source_np.copy()
    
    # Iterate over each triangle to warp and blend from source and target images
    for tri in triangles:
        tri_source = source_points[tri]  # Triangle points in source
        tri_target = target_points[tri]  # Triangle points in target
        tri_morph = morph_points[tri]    # Triangle points in morphed shape
        
        # Warp triangle regions and blend according to alpha
        warped_triangle, rect, mask = warp_triangle(source_np, target_np, tri_source, tri_target, alpha)
        
        x, y, w, h = rect  # Bounding rectangle coordinates and size
        # Blend the warped triangle into the output image using the mask
        output_np[y:y+h, x:x+w] = output_np[y:y+h, x:x+w] * (1 - mask) + warped_triangle * mask
    
    # Clip output to valid pixel range and convert to uint8
    output_np = np.clip(output_np, 0, 255).astype(np.uint8)
    
    # Save clean morphed image without annotations
    output_clean_img = Image.fromarray(output_np)
    try:
        output_clean_img.save(output_path_clean)
        print(f"Clean output saved to {output_path_clean}")
    except Exception as e:
        print(f"Error saving clean output image: {e}")
    
    # Prepare output image with landmark dots and annotation text
    output_with_dots_img = Image.fromarray(output_np)
    draw = ImageDraw.Draw(output_with_dots_img)
    try:
        # Try to load Arial font, fallback to default if unavailable
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    # Draw annotation text showing alpha value
    draw.text((10, 10), f"Morph (alpha={alpha})", fill="black", font=font)
    
    # Draw red dots on all morph points
    for x, y in morph_points:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    
    # Save annotated output image
    try:
        output_with_dots_img.save(output_path_with_dots)
        print(f"Output with dots saved to {output_path_with_dots}")
    except Exception as e:
        print(f"Error saving output image with dots: {e}")

# Run face morphing if script is executed directly
if __name__ == "__main__":
    source_path = "source.jpg"
    target_path = "target.jpg"
    output_path_with_dots = "output_face_morph_with_dots.jpg"
    output_path_clean = "output_face_morph_clean.jpg"
    face_morphing(source_path, target_path, output_path_with_dots, output_path_clean)
