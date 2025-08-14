# Import necessary libraries
from PIL import Image, ImageDraw
from mediapipe_model import MediapipeBackend  # Import MediaPipe-based backend

# Main execution block
if __name__ == "__main__":
    backend = MediapipeBackend()  # Initialize the face detection backend

    img_path = "sample.jpg"
    try:
        img = Image.open(img_path).convert("RGB")  # Load image and convert to RGB
    except FileNotFoundError:
        # Handle case where file is missing
        print(f"Error: {img_path} not found. Place a face image named 'sample.jpg' in the working directory.")
        exit(1)
    except Exception as e:
        # Handle other image loading errors
        print(f"Error loading image: {e}")
        exit(1)

    try:
        faces = backend.detect(img)  # Perform face landmark detection
    except Exception as e:
        print(f"Error during detection: {e}")
        exit(1)

    draw = ImageDraw.Draw(img)
    for face in faces:
        for x, y in face.points:
            # Draw red dots on each landmark
            draw.ellipse((x-2, y-2, x+2, y+2), fill="red")

    output_path = "output_mediapipe.jpg"
    try:
        img.save(output_path)  # Save annotated image
    except Exception as e:
        print(f"Error saving output image: {e}")
        exit(1)

    # Print number of landmarks per face
    for i, face in enumerate(faces):
        print(f"Face {i+1}: {len(face.points)} landmarks")
    print(f"Output saved to {output_path}")
