import cv2
from facexformer_pipeline import FacexformerPipeline

# Initialize the FaceXFormer pipeline with landmark detection task
pipeline = FacexformerPipeline(debug=True, tasks=['landmark'])

# Load the input image
img = cv2.imread('sample.jpg')

# Run the model to detect landmarks
results = pipeline.run_model(img)

# Extract the landmarks from the results
landmarks = results['landmarks']

# Draw red dots on the image for each landmark
for x, y in landmarks:
    cv2.circle(img, (int(x), int(y)), 2, (0, 0, 255), -1)  # Red dots with radius 2

# Save the output image with landmarks
cv2.imwrite('output_with_landmarks.jpg', img)