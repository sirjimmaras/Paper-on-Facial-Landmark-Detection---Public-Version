from PIL import Image, ImageDraw
from facexformer import OptimizedFaceXFormerBackend

# Initialize the backend
backend = OptimizedFaceXFormerBackend()

# Load image from facexformer folder
img_path = "sample.jpg"
img = Image.open(img_path).convert("RGB")

# Run detection
faces = backend.detect(img)

# Visualize landmarks
draw = ImageDraw.Draw(img)
for face in faces:
    for x, y in face.points:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
img.save("output.jpg")

# Print results
for i, face in enumerate(faces):
    print(f"Face {i+1}: {len(face.points)} landmarks")