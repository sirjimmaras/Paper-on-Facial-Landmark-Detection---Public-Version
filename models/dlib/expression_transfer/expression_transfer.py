import dlib
import numpy as np
from PIL import Image, ImageDraw
from typing import Tuple
import cv2
from scipy.spatial import Delaunay

# Rectangle class to hold bounding box coordinates for detected faces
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

# FaceData holds a detected face rectangle and its landmarks points
class FaceData:
    def __init__(self, rect=None, points=None):
        self.rect = rect  # Rectangle object bounding the face
        self.points = points or ()  # Tuple of landmark (x, y) points

# DlibBackend class for face detection and landmark prediction using dlib
class DlibBackend:
    def __init__(self):
        self.device = "cpu"  # Dlib runs on CPU by default
        print(f"Using device: {self.device}")
        try:
            # Initialize dlib frontal face detector
            self.face_detector = dlib.get_frontal_face_detector()
            # Load pretrained 68 landmark predictor model
            self.landmark_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        except Exception as e:
            print(f"Error initializing Dlib components: {e}")
            raise

    def detect(self, img: Image) -> Tuple[FaceData]:
        img_width, img_height = img.size  # Get image dimensions
        try:
            img_np = np.array(img)  # Convert PIL Image to numpy array
            rects = self.face_detector(img_np)  # Detect faces
            print(f"Detected {len(rects)} faces")
        except Exception as e:
            print(f"Error in face detection: {e}")
            return tuple()
        
        # Initialize list of FaceData objects with length of detected faces
        faces = [FaceData()] * len(rects)
        
        for face_idx, rect in enumerate(rects):
            # Create Rectangle object from detected dlib rectangle
            dlib_rect = Rectangle(rect.left(), rect.top(), rect.right(), rect.bottom())
            # Dilate rectangle by 25% width and height to enlarge face region
            width_dilation, height_dilation = dlib_rect.width * 0.25, dlib_rect.height * 0.25
            # Clamp rectangle coordinates within image bounds after dilation
            dlib_rect.left = max(0, int(dlib_rect.left - width_dilation))
            dlib_rect.top = max(0, int(dlib_rect.top - height_dilation))
            dlib_rect.right = min(img_width, int(dlib_rect.right + width_dilation))
            dlib_rect.bottom = min(img_height, int(dlib_rect.bottom + height_dilation))
            # Predict facial landmarks inside original rectangle (not dilated)
            landmarks = self.landmark_predictor(img_np, rect)
            # Extract 68 landmark points as (x, y) tuples
            points = [(int(landmarks.part(i).x), int(landmarks.part(i).y)) for i in range(68)]
            # Replace placeholder FaceData with actual detected data
            faces[face_idx] = FaceData(dlib_rect, tuple(points))
        
        # Return tuple of detected FaceData objects
        return tuple(faces)

# Function to warp a triangle from source image to destination image
def warp_triangle(img_src, img_dst, tri_src, tri_dst):
    # Compute bounding rectangles for source and destination triangles
    r1 = cv2.boundingRect(np.float32([tri_src]))
    r2 = cv2.boundingRect(np.float32([tri_dst]))
    
    # Offset triangle points relative to their bounding rectangles
    tri1_cropped = [(p[0] - r1[0], p[1] - r1[1]) for p in tri_src]
    tri2_cropped = [(p[0] - r2[0], p[1] - r2[1]) for p in tri_dst]
    
    # Crop source image patch corresponding to source triangle's bounding rect
    img1_cropped = img_src[r1[1]:r1[1]+r1[3], r1[0]:r1[0]+r1[2]]
    if img1_cropped.size == 0:
        # If source crop is empty (e.g., invalid rect), return destination image unchanged
        return img_dst
    
    # Calculate affine transform matrix to map source triangle to destination triangle
    warp_mat = cv2.getAffineTransform(np.float32(tri1_cropped), np.float32(tri2_cropped)) 
    
    # Warp the cropped source patch to fit into destination triangle bounding rect
    img2_cropped = cv2.warpAffine(img1_cropped, warp_mat, (r2[2], r2[3]), None,
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    # Create mask for the destination triangle area (3-channel)
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.int32(tri2_cropped), (1, 1, 1), 16, 0)
    
    # Blend the warped patch into the destination image using the mask
    img_dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = \
        img_dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] * (1 - mask) + img2_cropped * mask
    
    return img_dst

# Main function to transfer facial expression from source to target image
def expression_transfer(source_img_path: str, target_img_path: str, output_path_with_dots: str, output_path_clean: str):
    backend = DlibBackend()  # Initialize dlib backend
    
    try:
        # Load source and target images as RGB PIL Images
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
    
    # Check that faces were detected in both images
    if not source_faces or not target_faces:
        print("Expression transfer failed: No face detected in one or both images")
        return
    
    # Extract landmark points as numpy float32 arrays
    source_points = np.array(source_faces[0].points, dtype=np.float32)
    target_points = np.array(target_faces[0].points, dtype=np.float32)
    
    # Convert images to numpy arrays for OpenCV processing
    source_img_np = np.array(source_img)
    target_img_np = np.array(target_img)
    
    # Compute Delaunay triangulation for the source points
    tri = Delaunay(source_points)
    
    # For each triangle in the triangulation
    for simplex in tri.simplices:
        # Extract vertices of triangle in source and corresponding target points
        tri_src = source_points[simplex]
        tri_dst = target_points[simplex]
        # Warp each triangle from source to target image, modifying target image in-place
        target_img_np = warp_triangle(source_img_np, target_img_np, tri_src, tri_dst)
    
    # Create clean output image (without dots) from morphed target image array
    clean_img = Image.fromarray(target_img_np)
    
    # Create a copy of the morphed image to draw landmark dots on
    img_with_dots = Image.fromarray(target_img_np.copy())
    draw = ImageDraw.Draw(img_with_dots)
    
    # Draw red dots at each landmark point on the image
    for x, y in target_points:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    
    try:
        # Save the clean and annotated output images to disk
        clean_img.save(output_path_clean)
        img_with_dots.save(output_path_with_dots)
        print(f"Clean output saved to {output_path_clean}")
        print(f"Output with dots saved to {output_path_with_dots}")
    except Exception as e:
        print(f"Error saving output images: {e}")

# Run expression transfer if script executed directly
if __name__ == "__main__":
    source_img_path = "source.jpg"
    target_img_path = "target.jpg"
    output_path_with_dots = "output_expression_transfer_with_dots.jpg"
    output_path_clean = "output_expression_transfer_clean.jpg"
    expression_transfer(source_img_path, target_img_path, output_path_with_dots, output_path_clean)
