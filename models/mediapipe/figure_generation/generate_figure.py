import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import os

# Initialize Mediapipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)
mp_drawing = mp.solutions.drawing_utils

# Define source image path
source_path = '/home/dimitrios/2024/Facial_Landmark_Detection_Paper/models/mediapipe/figure_generation/test.jpg'

# Verify file exists
if not os.path.exists(source_path):
    print(f"Error: Image not found at {source_path}")
    print("Available files in directory:")
    print(os.listdir(os.path.dirname(source_path)))
    exit(1)

# Load source image
source_img = cv2.imread(source_path)
if source_img is None:
    print(f"Error: Failed to load image at {source_path}")
    exit(1)
source_img_rgb = cv2.cvtColor(source_img, cv2.COLOR_BGR2RGB)

# Detect landmarks
results = face_mesh.process(source_img_rgb)
if not results.multi_face_landmarks:
    print("Error: No face detected in the image.")
    exit(1)

landmarks = results.multi_face_landmarks[0]

# Create cartoon face canvas (same size as source)
h, w = source_img.shape[:2]
avatar = np.zeros((h, w, 3), dtype=np.uint8)
avatar.fill(255)  # White background

# Draw oval head
center = (w // 2, h // 2)
cv2.ellipse(avatar, center, (w // 4, h // 3), 0, 0, 360, (0, 0, 0), 2)

# Map landmarks to cartoon features
# Eyes: Landmarks 33 (left eye), 263 (right eye)
left_eye = landmarks.landmark[33]
right_eye = landmarks.landmark[263]
le_x, le_y = int(left_eye.x * w), int(left_eye.y * h)
re_x, re_y = int(right_eye.x * w), int(right_eye.y * h)
cv2.circle(avatar, (le_x, le_y), 5, (0, 0, 255), -1)  # Left eye (red)
cv2.circle(avatar, (re_x, re_y), 5, (0, 0, 255), -1)  # Right eye (red)

# Mouth: Landmarks 13 (top), 14 (bottom), 78 (left corner), 308 (right corner)
mouth_top = landmarks.landmark[13]
mouth_bottom = landmarks.landmark[14]
mouth_left = landmarks.landmark[78]
mouth_right = landmarks.landmark[308]
mt_x, mt_y = int(mouth_top.x * w), int(mouth_top.y * h)
mb_x, mb_y = int(mouth_bottom.x * w), int(mouth_bottom.y * h)
ml_x, ml_y = int(mouth_left.x * w), int(mouth_left.y * h)
mr_x, mr_y = int(mouth_right.x * w), int(mouth_right.y * h)

# Draw mouth as a quadratic curve
mouth_pts = np.array([[ml_x, ml_y], [(ml_x + mr_x) // 2, (mt_y + mb_y) // 2], [mr_x, mr_y]], np.int32)
cv2.polylines(avatar, [mouth_pts], False, (0, 0, 0), 2)

# Draw landmarks on source image using FACEMESH_CONTOURS
mp_drawing.draw_landmarks(
    image=source_img_rgb,
    landmark_list=landmarks,
    connections=mp_face_mesh.FACEMESH_CONTOURS,
    landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1),
    connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1)
)

# Combine source and avatar side-by-side
combined = np.hstack((source_img_rgb, cv2.cvtColor(avatar, cv2.COLOR_BGR2RGB)))
plt.figure(figsize=(10, 5))
plt.imshow(combined)
plt.axis('off')
plt.title('Facial Expression Transfer')
plt.savefig('figure2_expression_transfer.jpg', dpi=300, bbox_inches='tight')
plt.close()

print(f"Figure generated: figure2_expression_transfer.jpg")