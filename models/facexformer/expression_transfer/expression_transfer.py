import cv2
import numpy as np
from scipy.spatial import Delaunay
from facexformer_pipeline import FacexformerPipeline

def warp_triangle(img_src, img_dst, tri_src, tri_dst):
    """
    Warp a triangle from source image to target image using affine transformation.
    """
    r1 = cv2.boundingRect(np.float32([tri_src]))
    r2 = cv2.boundingRect(np.float32([tri_dst]))
    
    tri1_cropped = [(p[0] - r1[0], p[1] - r1[1]) for p in tri_src]
    tri2_cropped = [(p[0] - r2[0], p[1] - r2[1]) for p in tri_dst]
    
    img1_cropped = img_src[r1[1]:r1[1]+r1[3], r1[0]:r1[0]+r1[2]]
    if img1_cropped.size == 0:
        print("Warning: Empty cropped source image")
        return img_dst
    
    warp_mat = cv2.getAffineTransform(np.float32(tri1_cropped), np.float32(tri2_cropped))
    img2_cropped = cv2.warpAffine(img1_cropped, warp_mat, (r2[2], r2[3]), None,
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(tri2_cropped), (1.0, 1.0, 1.0), 16, 0)
    
    dst_slice = img_dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]]
    if dst_slice.shape[:2] != mask.shape[:2]:
        print(f"Dimension mismatch: dst_slice {dst_slice.shape}, mask {mask.shape}")
        return img_dst
    
    img_dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = \
        dst_slice * (1.0 - mask) + img2_cropped * mask
    return img_dst

def expression_transfer(source_img_path: str, target_img_path: str, output_path_with_dots: str, output_path_clean: str):
    """
    Transfer facial expression from source image to target image using landmarks.
    """
    # Initialize pipeline
    pipeline = FacexformerPipeline(debug=True, tasks=['landmark'])

    # Load images
    source_img = cv2.imread(source_img_path)
    target_img = cv2.imread(target_img_path)
    if source_img is None or target_img is None:
        print("Error: One or both images not found")
        return

    # Detect landmarks
    source_results = pipeline.run_model(source_img)
    target_results = pipeline.run_model(target_img)
    
    source_landmarks = source_results.get('landmarks', [])
    target_landmarks = target_results.get('landmarks', [])
    
    if not source_landmarks or not target_landmarks:
        print("Expression transfer failed: No landmarks detected in one or both images")
        return

    # Convert landmarks to numpy arrays
    source_points = np.array(source_landmarks, dtype=np.float32)
    target_points = np.array(target_landmarks, dtype=np.float32)

    # Ensure images are in float32 for warping
    source_img_np = source_img.astype(np.float32)
    target_img_np = target_img.astype(np.float32)

    # Perform Delaunay triangulation on source points
    tri = Delaunay(source_points)

    # Warp triangles
    for simplex in tri.simplices:
        tri_src = source_points[simplex]
        tri_dst = target_points[simplex]
        target_img_np = warp_triangle(source_img_np, target_img_np, tri_src, tri_dst)

    # Convert back to uint8 for saving
    clean_img = target_img_np.astype(np.uint8)
    img_with_dots = target_img_np.copy().astype(np.uint8)

    # Draw landmarks on the dotted version
    for x, y in target_points:
        cv2.circle(img_with_dots, (int(x), int(y)), 2, (0, 0, 0), -1)  # Red dots

    # Save outputs
    try:
        cv2.imwrite(output_path_clean, clean_img)
        cv2.imwrite(output_path_with_dots, img_with_dots)
        print(f"Clean output saved to {output_path_clean}")
        print(f"Output with dots saved to {output_path_with_dots}")
    except Exception as e:
        print(f"Error saving output images: {e}")

if __name__ == "__main__":
    source_img_path = "source.jpg"
    target_img_path = "target.jpg"
    output_path_with_dots = "output_expression_transfer_with_dots.jpg"
    output_path_clean = "output_expression_transfer_clean.jpg"
    expression_transfer(source_img_path, target_img_path, output_path_with_dots, output_path_clean)