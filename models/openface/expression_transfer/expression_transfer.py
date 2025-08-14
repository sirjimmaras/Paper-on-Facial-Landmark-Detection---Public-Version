# Import required libraries
import dlib
import numpy as np
from PIL import Image, ImageDraw
from typing import Tuple
import cv2
from scipy.spatial import Delaunay

# Rectangle class to represent bounding box
class Rectangle:
    def __init__(self, left, top, right, bottom):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom

    @property
    def width(self): return self.right - self.left  # Width of the rectangle

    @property
    def height(self): return self.bottom - self.top  # Height of the rectangle

# Container class for face bounding box and landmarks
class FaceData:
    def __init__(self, rect=None, points=None):
        self.rect = rect
        self.points = points or ()  # Default to empty tuple

# Backend using dlib for face detection and landmark prediction
class OpenFaceBackend:
    def __init__(self):
        self.device = "cpu"
        print(f"Using device: {self.device}")
        try:
            self.face_detector = dlib.get_frontal_face_detector()
            self.landmark_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
            self.alignment = dlib.cnn_face_detection_model_v1("mmod_human_face_detector.dat")
        except Exception as e:
            print(f"Error initializing OpenFace components: {e}")
            raise

    # Detect faces and extract landmarks
    def detect(self, img: Image) -> Tuple[FaceData]:
        img_width, img_height = img.size
        try:
            img_np = np.array(img)
            gray = np.array(img.convert('L'))
            rects = self.face_detector(gray, 1)  # Detect face rectangles
            print(f"Detected {len(rects)} faces")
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

# Warp triangle from source to destination using affine transform
def warp_triangle(img_src, img_dst, tri_src, tri_dst):
    r1 = cv2.boundingRect(np.float32([tri_src]))
    r2 = cv2.boundingRect(np.float32([tri_dst]))

    # Offset triangle points by bounding box origin
    tri1_cropped = [(p[0] - r1[0], p[1] - r1[1]) for p in tri_src]
    tri2_cropped = [(p[0] - r2[0], p[1] - r2[1]) for p in tri_dst]

    # Crop source triangle area from source image
    img1_cropped = img_src[r1[1]:r1[1]+r1[3], r1[0]:r1[0]+r1[2]]
    if img1_cropped.size == 0:
        return img_dst  # Skip if empty

    # Compute affine transform and apply it to source triangle
    warp_mat = cv2.getAffineTransform(np.float32(tri1_cropped), np.float32(tri2_cropped))
    img2_cropped = cv2.warpAffine(img1_cropped, warp_mat, (r2[2], r2[3]), None,
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Create mask for blending
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(tri2_cropped), (1.0, 1.0, 1.0), 16, 0)

    # Blend the warped triangle with the destination image
    dst_slice = img_dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]]
    if dst_slice.shape[:2] != mask.shape[:2]:
        print(f"Dimension mismatch: dst_slice {dst_slice.shape}, mask {mask.shape}")
        return img_dst

    img_dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = \
        dst_slice * (1.0 - mask) + img2_cropped * mask

    return img_dst

# Perform expression transfer from source to target image
def expression_transfer(source_img_path: str, target_img_path: str, output_path_with_dots: str, output_path_clean: str):
    backend = OpenFaceBackend()

    try:
        # Load source and target images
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

    if not source_faces or not target_faces:
        print("Expression transfer failed: No face detected in one or both images")
        return

    source_points = np.array(source_faces[0].points, dtype=np.float32)
    target_points = np.array(target_faces[0].points, dtype=np.float32)

    source_img_np = np.array(source_img, dtype=np.float32)
    target_img_np = np.array(target_img, dtype=np.float32)

    # Create Delaunay triangulation on source landmarks
    tri = Delaunay(source_points)

    # Warp each triangle from source to target
    for simplex in tri.simplices:
        tri_src = source_points[simplex]
        tri_dst = target_points[simplex]
        target_img_np = warp_triangle(source_img_np, target_img_np, tri_src, tri_dst)

    # Create final images for output
    clean_img = Image.fromarray(target_img_np.astype(np.uint8))

    img_with_dots = Image.fromarray(target_img_np.copy().astype(np.uint8))
    draw = ImageDraw.Draw(img_with_dots)
    for x, y in target_points:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")  # Draw landmarks as red dots

    try:
        # Save both clean and annotated images
        clean_img.save(output_path_clean)
        img_with_dots.save(output_path_with_dots)
        print(f"Clean output saved to {output_path_clean}")
        print(f"Output with dots saved to {output_path_with_dots}")
    except Exception as e:
        print(f"Error saving output images: {e}")

# Main execution for testing the expression transfer function
if __name__ == "__main__":
    source_img_path = "source.jpg"
    target_img_path = "target.jpg"
    output_path_with_dots = "output_expression_transfer_with_dots.jpg"
    output_path_clean = "output_expression_transfer_clean.jpg"
    expression_transfer(source_img_path, target_img_path, output_path_with_dots, output_path_clean)
