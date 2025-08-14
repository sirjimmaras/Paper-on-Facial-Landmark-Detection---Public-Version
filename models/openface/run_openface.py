# Import necessary libraries
from PIL import Image, ImageDraw
from openface_model import OpenFaceBackend  # Import the backend class for face detection

# Entry point of the script
if __name__ == "__main__":
    try:
        # Initialize the face detection backend
        backend = OpenFaceBackend()
    except Exception as e:
        # Handle errors during backend initialization
        print(f"Error initializing backend: {e}")
        exit(1)

    img_path = "sample.jpg"  # Path to input image
    try:
        # Load and convert the image to RGB
        img = Image.open(img_path).convert("RGB")
    except FileNotFoundError:
        # Handle missing file
        print(f"Error: {img_path} not found. Place a face image named 'sample.jpg' in the directory.")
        exit(1)
    except Exception as e:
        # Handle other errors while opening the image
        print(f"Error loading image: {e}")
        exit(1)

    try:
        # Detect faces and landmarks in the image
        faces = backend.detect(img)
    except Exception as e:
        # Handle errors during detection
        print(f"Error during detection: {e}")
        exit(1)

    draw = ImageDraw.Draw(img)  # Prepare for drawing on the image
    for face in faces:
        # Draw a small red circle at each landmark point
        for x, y in face.points:
            draw.ellipse((x-2, y-2, x+2, y+2), fill="red")

    output_path = "output_openface.jpg"  # Path to save output image
    try:
        # Save the modified image with landmarks
        img.save(output_path)
    except Exception as e:
        # Handle errors during saving
        print(f"Error saving output image: {e}")
        exit(1)

    # Print the number of landmarks per detected face
    for i, face in enumerate(faces):
        print(f"Face {i+1}: {len(face.points)} landmarks")

    print(f"Output saved to {output_path}")
