import cv2
import numpy as np
from scipy.spatial import Delaunay
from facexformer_pipeline import FacexformerPipeline
from typing import Tuple

def get_delaunay_triangles(points: np.ndarray) -> np.ndarray:
    """
    Compute Delaunay triangulation for a set of points.
    Returns triangle indices.
    """
    tri = Delaunay(points)
    return tri.simplices

def warp_triangle(img1: np.ndarray, img2: np.ndarray, tri1: np.ndarray, tri2: np.ndarray, alpha: float) -> Tuple[np.ndarray, tuple, np.ndarray]:
    """
    Warp and blend a triangle from source and target images using alpha blending.
    Returns warped triangle, bounding rectangle, and mask.
    """
    r1 = cv2.boundingRect(np.float32(tri1))
    r2 = cv2.boundingRect(np.float32(tri2))
    
    tri1_offset = np.array([[p[0] - r1[0], p[1] - r1[1]] for p in tri1], dtype=np.float32)
    tri2_offset = np.array([[p[0] - r2[0], p[1] - r2[1]] for p in tri2], dtype=np.float32)
    
    tri_morph = (1 - alpha) * tri1_offset + alpha * tri2_offset
    
    mask = np.zeros((r1[3], r1[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(tri_morph), (1.0, 1.0, 1.0))
    
    t1_rect = img1[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]].astype(np.float32)
    t2_rect = img2[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]].astype(np.float32)
    
    size = (r1[2], r1[3])
    warp_mat1 = cv2.getAffineTransform(tri1_offset, tri_morph)
    warp_mat2 = cv2.getAffineTransform(tri2_offset, tri_morph)
    
    warped1 = cv2.warpAffine(t1_rect, warp_mat1, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    warped2 = cv2.warpAffine(t2_rect, warp_mat2, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    blended = (1 - alpha) * warped1 + alpha * warped2
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    
    return blended, r1, mask

def face_morphing(source_path: str, target_path: str, output_path_with_dots: str, output_path_clean: str, alpha: float = 0.5):
    """
    Morph faces between source and target images using landmarks and alpha blending.
    Saves clean morphed image and one with landmarks and alpha annotation.
    """
    # Initialize pipeline
    pipeline = FacexformerPipeline(debug=True, tasks=['landmark'])

    # Load images
    source_img = cv2.imread(source_path)
    target_img = cv2.imread(target_path)
    if source_img is None or target_img is None:
        print("Error: One or both images not found")
        return

    # Resize target image to match source image dimensions
    if source_img.shape[:2] != target_img.shape[:2]:
        target_img = cv2.resize(target_img, (source_img.shape[1], source_img.shape[0]), interpolation=cv2.INTER_LANCZOS4)
        print(f"Resized target image to: {target_img.shape}")

    # Detect landmarks
    source_results = pipeline.run_model(source_img)
    target_results = pipeline.run_model(target_img)
    
    source_landmarks = source_results.get('landmarks', [])
    target_landmarks = target_results.get('landmarks', [])
    
    if not source_landmarks or not target_landmarks:
        print("Face morphing failed: No landmarks detected in one or both images")
        return

    # Convert landmarks to numpy arrays
    source_points = np.array(source_landmarks, dtype=np.float32)
    target_points = np.array(target_landmarks, dtype=np.float32)

    if len(source_points) != 68 or len(target_points) != 68:
        print("Error: Incomplete landmark detection")
        return

    # Compute morphed points
    morph_points = (1 - alpha) * source_points + alpha * target_points
    morph_points = np.clip(morph_points, [0, 0], [source_img.shape[1] - 1, source_img.shape[0] - 1])

    # Compute Delaunay triangulation
    triangles = get_delaunay_triangles(morph_points)

    # Convert images to float32 for processing
    source_np = source_img.astype(np.float32)
    target_np = target_img.astype(np.float32)
    output_np = source_np.copy()

    # Warp and blend triangles
    for tri in triangles:
        tri_source = source_points[tri]
        tri_target = target_points[tri]
        tri_morph = morph_points[tri]
        
        warped_triangle, rect, mask = warp_triangle(source_np, target_np, tri_source, tri_target, alpha)
        
        x, y, w, h = rect
        output_np[y:y+h, x:x+w] = output_np[y:y+h, x:x+w] * (1 - mask) + warped_triangle * mask

    # Convert back to uint8
    output_np = np.clip(output_np, 0, 255).astype(np.uint8)

    # Save clean output
    try:
        cv2.imwrite(output_path_clean, output_np)
        print(f"Clean output saved to {output_path_clean}")
    except Exception as e:
        print(f"Error saving clean output image: {e}")

    # Save output with dots and annotation
    output_with_dots_np = output_np.copy()
    for x, y in morph_points:
        cv2.circle(output_with_dots_np, (int(x), int(y)), 2, (0, 0, 255), -1)  # Red dots
    
    cv2.putText(output_with_dots_np, f"Morph (alpha={alpha})", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    try:
        cv2.imwrite(output_path_with_dots, output_with_dots_np)
        print(f"Output with dots saved to {output_path_with_dots}")
    except Exception as e:
        print(f"Error saving output image with dots: {e}")

if __name__ == "__main__":
    source_path = "source.jpg"
    target_path = "target.jpg"
    output_path_with_dots = "output_face_morph_with_dots.jpg"
    output_path_clean = "output_face_morph_clean.jpg"
    face_morphing(source_path, target_path, output_path_with_dots, output_path_clean)