# Facial Landmark Detection with an Optimized Transformer
This project implements a facial landmark detector using a lightweight, transformer-based architecture. The model takes an image, detects faces, and for each face, predicts the coordinates of 68 facial landmarks.

The implementation is contained within a single Python script (run.py) and uses dlib for initial face detection and PyTorch for the landmark prediction model. Additionally, an alternative pipeline using OpenCV (facexformer_pipeline.py) is provided for simplified execution and visualization.

## How It Works
The detection process follows a two-stage pipeline:

1. Face Detection: The script first uses dlib's classic frontal face detector to find the bounding box of each face in the input image.

2. Landmark Prediction: For each detected face, the cropped image is passed to the OptimizedFaceXFormer model.

    Backbone: A pre-trained MobileNetV3-Small acts as a feature extractor, providing a lightweight yet powerful foundation.

    Decoder: The core of this model is a custom Transformer-based decoder. It uses a special learnable landmark_token to aggregate information from the image features.

    Prediction: This token is processed through a SimpleTransformer block containing a multi-head self-attention mechanism. The final output of the token is then passed to a linear layer to regress the 136 values corresponding to the (x, y) coordinates for all 68 landmarks.

Finally, the script visualizes the predicted landmarks on the original image and saves the result as output.jpg.

## Key Differences from a Default Approach
This implementation stands out from more conventional methods in several ways:

    Transformer-based Decoder: Instead of using a standard Convolutional Neural Network (CNN) for direct regression or heatmap prediction, this model employs a Transformer architecture. This allows the model to weigh the importance of different regions of the face through its self-attention mechanism to predict the landmark locations.

    Token-based Regression: The use of a single, dedicated landmark_token to represent and predict all 68 landmarks is a modern technique inspired by Vision Transformers (ViT). This differs from traditional models that might use a flattened feature map or spatially-aware convolutions for the final regression task.

    Efficiency and Optimization:

    The choice of MobileNetV3-Small as the backbone prioritizes computational efficiency, making the model suitable for real-time or resource-constrained environments.
    The script includes dynamic quantization (torch.quantization.quantize_dynamic) for CPU execution, further optimizing inference speed by converting model weights to the more efficient qint8 format.

    Alternative Pipeline: The OpenCV-based FacexformerPipeline simplifies usage by integrating face detection and landmark prediction into a single interface, with debug support and straightforward visualization.

## How to Run

1. Dependencies: Make sure you have PyTorch, torchvision, dlib, NumPy, and Pillow installed.

    pip install torch torchvision dlib numpy Pillow

2. Image: Place an image containing a face named sample.jpg in the same directory as the script.

3. Execute: Run the Python script.

    python run.py

4. Output: The script will print the number of faces found and save an output.jpg file with the detected landmarks drawn on it.